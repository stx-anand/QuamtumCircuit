"""Drive the hardware campaign end to end.

Default is a **dry run**: it resolves the backend, freezes the evaluation
subset, transpiles, captures calibration, estimates cost against the ceiling and
writes the plan -- without submitting anything. Submission requires an explicit
`--submit`, because the budget is 600 QPU-seconds per month and spending it is
not reversible.

    python -m qml_colon.hardware.campaign              # dry run, spends nothing
    python -m qml_colon.hardware.campaign --submit     # spends QPU time
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from qml_colon.hardware import cost as cost_module
from qml_colon.hardware.backends import BackendError, resolve_backend
from qml_colon.hardware.execution import run_campaign, save_campaign
from qml_colon.hardware.plan import AnalysisPlan, PlanError
from qml_colon.hardware.subset import (
    EvaluationSubset,
    SubsetError,
    draw_subset,
    validate_subset,
)
from qml_colon.manifest.store import Manifest, default_manifest_path, hash_file, repo_root
from qml_colon.quantum.provenance import ProvenanceError, load_model_for_weights
from qml_colon.quantum.transpile import transpile_both
from qml_colon.training.data import TrainingData

STAGE = "hardware.campaign"
STAGE_VERSION = "1"


def run(
    shots: int = 4096,
    subset_size: int = 100,
    seed: int = 20260816,
    submit: bool = False,
    ceiling_seconds: float = cost_module.DEFAULT_CEILING_SECONDS,
) -> dict:
    root = repo_root()
    analysis_dir = root / "artifacts" / "analysis"
    hardware_dir = root / "artifacts" / "hardware"
    hardware_dir.mkdir(parents=True, exist_ok=True)

    mode = "SUBMIT" if submit else "DRY RUN"
    print(f"=== hardware campaign [{mode}] ===\n")

    # --- model and weights ----------------------------------------------------
    weights_path = root / "artifacts" / "training" / "quantum_weights.npy"
    if not weights_path.is_file():
        raise ExecutionSetupError("no trained weights; run qml_colon.training.pipeline")
    # Submit the circuit these weights were trained under (weights-provenance).
    try:
        weights, model, provenance = load_model_for_weights(weights_path)
    except ProvenanceError as error:
        raise ExecutionSetupError(str(error)) from error
    print(f"config   : readout Z{provenance.config.observable_qubit} "
          f"({'inferred' if provenance.inferred else 'recorded'})")
    print(f"model    : {model.metrics['two_qubit_gates']} two-qubit gates, "
          f"depth {model.metrics['depth']}, {model.num_weights} weights")

    # --- evaluation subset (tasks 10.5, 10.6) ---------------------------------
    data = TrainingData.load()
    keys, labels, groups = _test_arrays(data)
    subset_path = analysis_dir / "evaluation_subset.json"

    if subset_path.is_file():
        subset = EvaluationSubset.load(subset_path)
        print(f"subset   : reusing frozen subset ({subset.size} samples, "
              f"{subset.content_hash()[:12]})")
    else:
        subset = draw_subset(
            keys, labels, groups, size=subset_size, seed=seed,
            split_hash=data.split.content_hash(),
        )
        subset.save(subset_path)
        print(f"subset   : drawn and frozen ({subset.size} samples, "
              f"{subset.content_hash()[:12]})")
    validate_subset(subset, data.split)
    print(f"           class balance {subset.class_balance}, "
          f"{len(set(subset.groups))} prototype groups")

    # --- backend and transpilation (tasks 10.1-10.3) --------------------------
    info = resolve_backend()
    print(f"backend  : {info.name} ({info.processor_family} r{info.processor_revision}, "
          f"{info.num_qubits} qubits, queue {info.pending_jobs})")

    from qml_colon.hardware.backends import _service

    backend = _service().backend(info.name)
    circuits, transpile_metrics = transpile_both(model.circuit, backend)
    transpiled = circuits["conventional"]
    print(f"circuit  : transpiled depth {transpile_metrics['conventional']['depth']}, "
          f"2q {transpile_metrics['conventional']['two_qubit_gates']}")

    # --- cost (tasks 10.11, 10.12) --------------------------------------------
    ledger = cost_module.CostLedger.load(
        hardware_dir / "cost_ledger.json", ceiling_seconds=ceiling_seconds
    )
    estimates, total = cost_module.estimate_campaign(subset.size, shots)
    print(f"\ncost     : ceiling {ledger.ceiling_seconds:.0f}s, "
          f"used {ledger.consumed_seconds:.1f}s, remaining {ledger.remaining_seconds:.1f}s")
    for e in estimates:
        print(f"           {e.arm:<12} level {e.resilience_level}  "
              f"x{e.multiplier:<4.1f}  {e.estimated_seconds:>7.1f}s")
    print(f"           {'TOTAL':<12}                    {total:>7.1f}s  "
          f"({total / ledger.ceiling_seconds:.0%} of ceiling)")

    print("\n           shot-count options for this subset:")
    for row in cost_module.affordable_shots(subset.size, ledger.ceiling_seconds):
        mark = "ok " if row["fits_budget"] else "NO "
        print(f"             {mark}{row['shots']:>6} shots -> {row['estimated_seconds']:>7.1f}s "
              f"({row['fraction_of_ceiling']:.0%})")

    # --- pre-declared analysis plan (task 10.14) ------------------------------
    plan_path = analysis_dir / "analysis_plan.json"
    if plan_path.is_file():
        plan = AnalysisPlan.load(plan_path)
        print(f"\nplan     : already declared at {plan.declared_at}")
    else:
        plan = AnalysisPlan()
        plan.save(plan_path)
        print(f"\nplan     : declared at {plan.declared_at} -> {plan_path}")

    # --- execute or plan ------------------------------------------------------
    features = _features_for(data, subset)
    result = run_campaign(
        backend=backend,
        transpiled=transpiled,
        observable=model.observable,
        features=features,
        weights=weights,
        shots=shots,
        ledger=ledger,
        submit=submit,
        subset_hash=subset.content_hash(),
        weights_hash=hash_file(weights_path),
    )

    print(f"\ncalibration: available={result.calibration.get('available')}")
    if result.calibration.get("mean_two_qubit_error") is not None:
        print(f"             mean two-qubit error "
              f"{result.calibration['mean_two_qubit_error']:.5f}")
    for job in result.jobs:
        print(f"  {job.arm:<12} {job.status:<18} "
              f"{'job ' + job.job_id if job.job_id else ''}")
        if job.error:
            print(f"               {job.error[:150]}")

    campaign_path = save_campaign(result, hardware_dir / "campaign.json")
    ledger.save(hardware_dir / "cost_ledger.json")

    manifest = Manifest(default_manifest_path(root), root=root)
    manifest.record_entry(
        "hardware_campaign",
        {
            "mode": mode,
            "backend": info.name,
            "shots": shots,
            "subset_size": subset.size,
            "subset_hash": subset.content_hash(),
            "estimated_seconds_total": round(total, 2),
            "ceiling_seconds": ledger.ceiling_seconds,
            "consumed_seconds": ledger.consumed_seconds,
            "transpilation": transpile_metrics,
            "jobs": [j.as_row() for j in result.jobs],
            "calibration_available": result.calibration.get("available"),
        },
    )
    manifest.record_artifact(
        "evaluation_subset", subset_path, stage=STAGE, stage_version=STAGE_VERSION, seed=seed
    )
    manifest.record_artifact(
        "analysis_plan", plan_path, stage=STAGE, stage_version=STAGE_VERSION
    )
    manifest.record_artifact(
        "hardware_campaign", campaign_path, stage=STAGE, stage_version=STAGE_VERSION
    )
    manifest.save()

    if not submit:
        print(
            "\nDRY RUN complete. Nothing was submitted and no QPU time was spent.\n"
            "Re-run with --submit to execute both arms."
        )
    return result.as_row()


class ExecutionSetupError(RuntimeError):
    """Raised when the campaign cannot be set up."""


def _test_arrays(data: TrainingData):
    features, labels, groups = data.unsealed("test")
    test_keys = sorted(data.split.images["test"])
    position = {str(k): i for i, k in enumerate(data.keys)}
    order = [position[k] for k in test_keys]
    return (
        np.array(test_keys, dtype=object),
        data.labels[order],
        data.groups[order],
    )


def _features_for(data: TrainingData, subset: EvaluationSubset) -> np.ndarray:
    position = {str(k): i for i, k in enumerate(data.keys)}
    return data.features[[position[k] for k in subset.keys]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument("--subset-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument("--ceiling-seconds", type=float,
                        default=cost_module.DEFAULT_CEILING_SECONDS)
    parser.add_argument(
        "--submit",
        action="store_true",
        help="actually submit to hardware; spends metered QPU time",
    )
    args = parser.parse_args(argv)

    try:
        run(
            shots=args.shots,
            subset_size=args.subset_size,
            seed=args.seed,
            submit=args.submit,
            ceiling_seconds=args.ceiling_seconds,
        )
    except (SubsetError, PlanError, BackendError, ExecutionSetupError) as error:
        print(f"\nFAILED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
