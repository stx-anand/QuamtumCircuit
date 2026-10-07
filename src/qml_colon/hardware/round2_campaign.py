"""Round-2 hardware campaign: the full-coverage readout on real hardware.

Design R11 (openspec/changes/fix-readout-light-cone). Priority under one
account's monthly allowance:

  1. LC25000 round-2 model, resilience 0, the frozen round-1 subset
  2. NCT-CRC round-2 model, resilience 0, a new frozen class-balanced subset
  3. LC25000 round-2 model, resilience 2

Two differences from the round-1 campaign, both deliberate:

* **The ceiling is live.** The round-1 ledger is cumulative across months, so it
  still counts August's 468 s against a 600 s ceiling. Here the ceiling for a
  submission is whatever IBM reports as remaining in the current period, read
  immediately before the run.
* **The weights carry their circuit.** The round-2 readout is on qubit 7 with
  reps chosen by validation screening; the circuit is built from the weights'
  sidecar, never from defaults.

Dry run by default. ``--submit`` spends metered QPU time.

    python -m qml_colon.hardware.round2_campaign --priority            # dry run
    python -m qml_colon.hardware.round2_campaign --priority --submit   # spends QPU
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from qml_colon.hardware import cost as cost_module
from qml_colon.hardware.backends import BackendError, _service, resolve_backend
from qml_colon.hardware.execution import ARMS, run_campaign, save_campaign
from qml_colon.hardware.plan import AnalysisPlan, PlanError
from qml_colon.hardware.subset import EvaluationSubset, SubsetError, draw_subset, validate_subset
from qml_colon.manifest.store import Manifest, default_manifest_path, hash_file, repo_root
from qml_colon.quantum import coverage as coverage_module
from qml_colon.quantum.provenance import ProvenanceError, load_model_for_weights
from qml_colon.quantum.transpile import transpile_both
from qml_colon.training.data import TrainingData

STAGE = "hardware.round2_campaign"
STAGE_VERSION = "1"

SHOTS = 4096
SUBSET_SIZE = 100
SEED = 20260816
#: Keep this much of the live allowance unspent, against estimation error.
SAFETY_SECONDS = 15.0

DATASETS = {
    "lc25000": {"tag": "lc", "features_dir": None, "split_path": None,
                # Round 1's frozen subset: same samples, so rounds compare directly.
                "subset": "artifacts/analysis/evaluation_subset.json"},
    "nct-crc": {"tag": "nct", "features_dir": "artifacts/nct",
                "split_path": "artifacts/nct/split.json",
                "subset": "artifacts/round2/nct/hardware/evaluation_subset.json"},
}
PRIORITY = (("lc25000", "unmitigated"), ("nct-crc", "unmitigated"), ("lc25000", "mitigated"))

def make_plan() -> AnalysisPlan:
    """Built when written, so its declared_at is the writing time."""
    return AnalysisPlan(
    arms=["ideal", "unmitigated", "mitigated"],
    primary_comparison=(
        "round-2 hardware versus round-2 ideal on the frozen subset, set against "
        "round 1's hardware-versus-ideal agreement"
    ),
    hypotheses=[
        "Round 1's readout had 3 of 14 CX gates inside its light cone; round 2's has "
        "all of them. Round-2 hardware agrees with ideal less closely than round 1 did.",
        "Hardware accuracy on the round-2 model is below its ideal accuracy.",
    ],
)


class Round2HardwareError(RuntimeError):
    """Raised when the round-2 campaign cannot be set up."""


def live_remaining_seconds() -> float:
    usage = _service().usage()
    return float(usage["usage_remaining_seconds"])


def hardware_dir(root: Path) -> Path:
    return root / "artifacts" / "round2" / "hardware"


def declare_plan(root: Path) -> AnalysisPlan:
    """Written once, before the first round-2 job (as round 1 required)."""
    path = hardware_dir(root) / "analysis_plan.json"
    if path.is_file():
        return AnalysisPlan.load(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    make_plan().save(path)
    manifest = Manifest(default_manifest_path(root), root=root)
    manifest.record_artifact("r2_hardware_analysis_plan", path, stage=STAGE,
                             stage_version=STAGE_VERSION)
    manifest.save()
    return AnalysisPlan.load(path)


def _subset(dataset: str, data: TrainingData, root: Path) -> tuple[EvaluationSubset, Path]:
    spec = DATASETS[dataset]
    path = root / spec["subset"]
    if path.is_file():
        subset = EvaluationSubset.load(path)
    else:
        # Keys and labels only; no feature of the test split is read here.
        test_keys = sorted(data.split.images["test"])
        position = {str(k): i for i, k in enumerate(data.keys)}
        order = [position[k] for k in test_keys]
        subset = draw_subset(
            np.array(test_keys, dtype=object), data.labels[order], data.groups[order],
            size=SUBSET_SIZE, seed=SEED, split_hash=data.split.content_hash(),
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        subset.save(path)
        manifest = Manifest(default_manifest_path(root), root=root)
        manifest.record_artifact(f"r2_{spec['tag']}_hardware_subset", path, stage=STAGE,
                                 stage_version=STAGE_VERSION, seed=SEED)
        manifest.save()
    validate_subset(subset, data.split)
    return subset, path


def run_arm(dataset: str, arm: str, submit: bool, root: Path | None = None) -> dict:
    root = root or repo_root()
    spec = DATASETS[dataset]
    tag = spec["tag"]
    weights_path = root / "artifacts" / "round2" / tag / "final" / "quantum_weights.npy"
    try:
        weights, model, provenance = load_model_for_weights(weights_path)
    except ProvenanceError as error:
        raise Round2HardwareError(f"{dataset}: {error}") from error
    if provenance.inferred:
        raise Round2HardwareError(f"{dataset}: round-2 weights must carry a recorded config")
    coverage = coverage_module.analyse(provenance.config)

    data = TrainingData.load(
        features_dir=root / spec["features_dir"] if spec["features_dir"] else None,
        split_path=root / spec["split_path"] if spec["split_path"] else None,
    )
    subset, subset_path = _subset(dataset, data, root)
    plan = declare_plan(root)

    info = resolve_backend()
    backend = _service().backend(info.name)
    circuits, transpile_metrics = transpile_both(model.circuit, backend)

    out_dir = hardware_dir(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "cost_ledger.json"
    ledger = cost_module.CostLedger.load(ledger_path)
    remaining = live_remaining_seconds()
    # Spendable now = the live allowance, less a margin; the ledger's own
    # consumption is added back so check() compares the estimate with it.
    ledger.ceiling_seconds = ledger.consumed_seconds + max(0.0, remaining - SAFETY_SECONDS)

    position = {str(k): i for i, k in enumerate(data.keys)}
    features = data.features[[position[k] for k in subset.keys]]
    level = dict(ARMS)[arm]
    result = run_campaign(
        backend=backend, transpiled=circuits["conventional"], observable=model.observable,
        features=features, weights=weights, shots=SHOTS, ledger=ledger, submit=submit,
        subset_hash=subset.content_hash(), weights_hash=hash_file(weights_path),
        arms=((arm, level),),
    )
    campaign_path = save_campaign(result, out_dir / f"campaign_{tag}_{arm}.json")
    if submit:
        ledger.save(ledger_path)

    record = {
        "dataset": dataset, "arm": arm, "mode": "SUBMIT" if submit else "DRY RUN",
        "backend": info.name, "live_remaining_before_seconds": remaining,
        "model_config": provenance.describe()["model_config"],
        "live_two_qubit_gates": len(coverage.live_two_qubit),
        "total_two_qubit_gates": coverage.n_two_qubit,
        "transpilation": transpile_metrics, "subset_hash": subset.content_hash(),
        "plan_declared_at": plan.declared_at,
        "jobs": [j.as_row() for j in result.jobs],
    }
    manifest = Manifest(default_manifest_path(root), root=root)
    manifest.record_entry(f"r2_{tag}_hardware_{arm}", record)
    if submit:
        manifest.record_artifact(f"r2_{tag}_hardware_{arm}", campaign_path, stage=STAGE,
                                 stage_version=STAGE_VERSION,
                                 upstream=["r2_hardware_analysis_plan"])
        manifest.record_artifact("r2_hardware_cost_ledger", ledger_path, stage=STAGE,
                                 stage_version=STAGE_VERSION)
    manifest.save()
    if not submit:
        # A dry run must leave nothing that looks like a result.
        campaign_path.unlink(missing_ok=True)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--priority", action="store_true", help="run R11's order")
    parser.add_argument("--dataset", choices=sorted(DATASETS))
    parser.add_argument("--arm", choices=[a for a, _ in ARMS])
    parser.add_argument("--submit", action="store_true", help="spends metered QPU time")
    args = parser.parse_args(argv)
    order = PRIORITY if args.priority else ((args.dataset, args.arm),)
    if not args.priority and not (args.dataset and args.arm):
        parser.error("give --priority, or both --dataset and --arm")
    try:
        for dataset, arm in order:
            row = run_arm(dataset, arm, args.submit)
            jobs = ", ".join(f"{j['arm']}={j['status']}" for j in row["jobs"])
            print(f"{dataset:<8} {arm:<12} [{row['mode']}] {row['backend']}  "
                  f"live 2q {row['live_two_qubit_gates']}/{row['total_two_qubit_gates']}  "
                  f"remaining {row['live_remaining_before_seconds']:.0f}s  {jobs}")
            print(json.dumps(row["jobs"], indent=1)[:600])
    except (Round2HardwareError, SubsetError, PlanError, BackendError) as error:
        print(f"\nFAILED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
