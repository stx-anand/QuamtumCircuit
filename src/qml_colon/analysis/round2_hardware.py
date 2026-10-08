"""Round-2 hardware versus ideal, set against round 1.

The question this answers (design R1, R11): round 1's readout had 3 of its 14
CX gates inside its light cone, so device noise on the other 11 could not reach
the measured qubit, and hardware reproduced ideal simulation with zero
disagreements. Round 2's readout sees every input, so every gate is live. Does
hardware still reproduce ideal — and how much of round 1's agreement was the
small light cone?

Measures match round 1's analysis: per-arm metrics with group-level intervals
(D7), deviation of each hardware value from ideal, prediction disagreements,
and a paired group bootstrap of accuracy. The pre-declared round-2 plan must
predate the earliest job completion.

Mitigated arms (amended R11) are compared with their unmitigated pair on the same
subset under the mitigation addendum, which must predate the earliest mitigated
completion. Each arm records its device, account, dates and physical qubits,
since the pairs ran on different days.

A same-qubit control -- resilience 0 re-run on the mitigated arm's exact layout --
separates what the qubits cost from what mitigation does. On 2026-10-08 the
transpiler's choice of qubits alone halved the signal. A planned control
(control_<tag>_unmitigated.json, amended R11) is preferred; otherwise an
exploratory one (diagnostic_<tag>_layout_control.json) is used and labelled so.

    python -m qml_colon.analysis.round2_hardware
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from qml_colon.analysis.hardware_analysis import paired_group_test
from qml_colon.analysis.metrics import evaluate, results_table, to_rows
from qml_colon.hardware.plan import AnalysisPlan, PlanError, require_predates
from qml_colon.hardware.round2_campaign import DATASETS, MITIGATION_PLAN, hardware_dir
from qml_colon.hardware.subset import EvaluationSubset
from qml_colon.manifest.store import Manifest, default_manifest_path, repo_root
from qml_colon.quantum import coverage as coverage_module
from qml_colon.quantum.model import build_qnn
from qml_colon.quantum.provenance import load_model_for_weights
from qml_colon.training.data import TrainingData

STAGE = "analysis.round2_hardware"
STAGE_VERSION = "1"
SEED = 20260816
N_BOOT = 2000


class Round2AnalysisError(RuntimeError):
    """Raised when the round-2 hardware results cannot be analysed."""


def signal_retention(ideal: np.ndarray, hardware: np.ndarray) -> float:
    """Least-squares scale of hardware on ideal through the origin: 1 keeps it all.

    Noise pulls expectation values toward zero; this is how much survives.
    """
    return float((hardware @ ideal) / (ideal @ ideal))


def deviation_summary(ideal: np.ndarray, hardware: np.ndarray, threshold: float) -> dict:
    """How hardware departs from ideal: scale, offset, spread, and decisions that flip.

    The fit `hardware = slope * ideal + offset` separates shrinkage toward zero
    (noise) from a shift (e.g. decay toward |0>, which pushes <Z> up). A shift can
    move values across the threshold in one direction only -- `flips_up` against
    `flips_down` shows which.
    """
    deviation = np.abs(hardware - ideal)
    slope, offset = np.polyfit(ideal, hardware, 1)
    above_ideal, above_hw = ideal > threshold, hardware > threshold
    return {
        "signal_retention": signal_retention(ideal, hardware),
        "fit_slope": float(slope),
        "fit_offset": float(offset),
        "mean_abs_deviation": float(deviation.mean()),
        "max_abs_deviation": float(deviation.max()),
        "correlation_with_ideal": float(np.corrcoef(ideal, hardware)[0, 1]),
        "disagreements": int((above_hw != above_ideal).sum()),
        "flips_up": int((above_hw & ~above_ideal).sum()),
        "flips_down": int((above_ideal & ~above_hw).sum()),
    }


def calibrated_accuracy(values: dict[str, np.ndarray], labels: np.ndarray,
                        threshold: float) -> dict[str, float]:
    """Accuracy of each arm at the validation-calibrated threshold (round-2 evaluation)."""
    return {arm: float(((v > threshold) == (labels == 1)).mean()) for arm, v in values.items()}


def mitigation_summary(ideal: np.ndarray, unmitigated: np.ndarray, mitigated: np.ndarray,
                       labels: np.ndarray, groups: np.ndarray, threshold: float,
                       significance: float = 0.05) -> dict:
    """Resilience 2 against resilience 0 on the same samples (the addendum's comparison)."""
    before = float(np.abs(unmitigated - ideal).mean())
    after = float(np.abs(mitigated - ideal).mean())
    diff, low, high, p, n_groups = paired_group_test(
        labels, unmitigated, mitigated, groups, threshold, n_boot=N_BOOT, seed=SEED
    )
    return {
        "mean_abs_deviation_unmitigated": before,
        "mean_abs_deviation_mitigated": after,
        "absolute_reduction": before - after,
        "relative_reduction": (before - after) / before if before else None,
        "accuracy_difference": diff, "ci": [low, high], "p_value": p, "n_groups": n_groups,
        "conclusive": bool(p < significance and not (low <= 0.0 <= high)),
    }


def arm_provenance(payload: dict, arm: str) -> dict:
    job = next((j for j in payload.get("jobs", []) if j.get("arm") == arm), {})
    return {
        "backend": job.get("backend") or payload.get("backend"),
        "account_profile": payload.get("account_profile", "default"),
        "job_id": job.get("job_id"),
        "submitted_at": job.get("submitted_at"),
        "completed_at": job.get("completed_at"),
        "qpu_seconds": job.get("qpu_seconds"),
        "layout": payload.get("layout"),
    }


def same_qubit_control(root: Path, tag: str) -> tuple[dict, bool] | None:
    """(payload, exploratory) of the resilience-0 run on the mitigated arm's qubits."""
    for name, exploratory in ((f"control_{tag}_unmitigated.json", False),
                              (f"diagnostic_{tag}_layout_control.json", True)):
        path = hardware_dir(root) / name
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8")), exploratory
    return None


def analyse_dataset(name: str, root: Path, plan: AnalysisPlan,
                    mitigation_plan: AnalysisPlan | None = None) -> dict | None:
    spec = DATASETS[name]
    tag = spec["tag"]
    campaigns = {}
    for path in sorted(hardware_dir(root).glob(f"campaign_{tag}_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for arm, values in payload.get("expectations", {}).items():
            if values:
                campaigns[arm] = (payload, np.asarray(values, dtype=float))
    if not campaigns:
        return None

    completions = [
        job["completed_at"]
        for payload, _ in campaigns.values()
        for job in payload["jobs"]
        if job.get("completed_at")
    ]
    require_predates(plan, min(completions) if completions else None)

    weights_path = root / "artifacts" / "round2" / tag / "final" / "quantum_weights.npy"
    weights, model, provenance = load_model_for_weights(weights_path)
    threshold = provenance.config.threshold
    coverage = coverage_module.analyse(provenance.config)

    subset = EvaluationSubset.load(root / spec["subset"])
    data = TrainingData.load(
        features_dir=root / spec["features_dir"] if spec["features_dir"] else None,
        split_path=root / spec["split_path"] if spec["split_path"] else None,
    )
    position = {str(k): i for i, k in enumerate(data.keys)}
    features = data.features[[position[k] for k in subset.keys]]
    labels = np.asarray(subset.labels)
    groups = np.asarray(subset.groups, dtype=object)

    qnn = build_qnn(model, input_gradients=False, default_precision=0.0)
    ideal = np.asarray(qnn.forward(features, weights)).reshape(-1)

    values = {"ideal": ideal, **{arm: v for arm, (_, v) in campaigns.items()}}
    metric_sets = [
        evaluate(arm, labels, (v > threshold).astype(np.int8), groups, scores=v,
                 n_boot=N_BOOT, seed=SEED)
        for arm, v in values.items()
    ]
    print(f"\n{name}  (readout Z{provenance.config.observable_qubit}, "
          f"{len(coverage.live_two_qubit)}/{coverage.n_two_qubit} two-qubit gates live)")
    print(results_table(metric_sets))

    deviations, comparisons = {}, {}
    for arm, (_payload, hw) in campaigns.items():
        if len(hw) != len(ideal):
            raise Round2AnalysisError(f"{name}/{arm}: {len(hw)} values for {len(ideal)} samples")
        deviations[arm] = deviation_summary(ideal, hw, threshold)
        diff, low, high, p, n_groups = paired_group_test(
            labels, ideal, hw, groups, threshold, n_boot=N_BOOT, seed=SEED
        )
        comparisons[f"ideal_vs_{arm}"] = {
            "accuracy_difference": diff, "ci": [low, high], "p_value": p,
            "n_groups": n_groups,
            "conclusive": bool(p < plan.significance_threshold and not (low <= 0.0 <= high)),
        }

    mitigation = None
    if "mitigated" in campaigns and "unmitigated" in campaigns:
        if mitigation_plan is None:
            raise Round2AnalysisError(
                f"{name}: mitigated results exist but no mitigation addendum was declared"
            )
        mitigated_done = [j["completed_at"] for j in campaigns["mitigated"][0]["jobs"]
                          if j.get("arm") == "mitigated" and j.get("completed_at")]
        require_predates(mitigation_plan, min(mitigated_done) if mitigated_done else None)
        mitigation = mitigation_summary(
            ideal, campaigns["unmitigated"][1], campaigns["mitigated"][1], labels, groups,
            threshold, significance=mitigation_plan.significance_threshold,
        )

    evaluation = root / "artifacts" / "round2" / tag / "test_evaluation.json"
    calibrated = (json.loads(evaluation.read_text(encoding="utf-8")).get("threshold_calibrated")
                  if evaluation.is_file() else None)

    control_block, control_values = None, None
    found = same_qubit_control(root, tag)
    if found and found[0].get("expectations", {}).get("unmitigated"):
        payload, exploratory = found
        control_values = np.asarray(payload["expectations"]["unmitigated"], dtype=float)
        control_metrics = evaluate("control", labels, (control_values > threshold).astype(np.int8),
                                   groups, scores=control_values, n_boot=N_BOOT, seed=SEED)
        control_block = {
            "exploratory": exploratory,
            "layout": payload.get("layout"),
            "provenance": arm_provenance(payload, "unmitigated"),
            "deviation": deviation_summary(ideal, control_values, threshold),
            "metrics": to_rows([control_metrics])[0],
            "mitigation_same_qubits": (
                mitigation_summary(ideal, control_values, campaigns["mitigated"][1], labels,
                                   groups, threshold)
                if "mitigated" in campaigns else None
            ),
        }

    diagnostics = []
    for path in sorted(hardware_dir(root).glob(f"diagnostic_{tag}_*.json")):
        if path.name.endswith(".dryrun.json"):
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        recorded = payload.get("expectations", {}).get("unmitigated")
        if not recorded:
            continue
        recorded = np.asarray(recorded, dtype=float)
        diagnostics.append({
            "record": path.stem, "exploratory": True, "question": payload.get("question"),
            "layout": payload.get("layout"), "verdict": payload.get("verdict"),
            "provenance": arm_provenance(payload, "unmitigated"),
            "deviation": deviation_summary(ideal, recorded, threshold),
            "accuracy": float(((recorded > threshold) == (labels == 1)).mean()),
        })

    return {
        "dataset": name,
        "model_config": provenance.describe()["model_config"],
        "live_two_qubit_gates": len(coverage.live_two_qubit),
        "total_two_qubit_gates": coverage.n_two_qubit,
        "backend": next(iter(campaigns.values()))[0].get("backend"),
        "subset_hash": subset.content_hash(),
        "arms": to_rows(metric_sets),
        "deviations": deviations,
        "comparisons": comparisons,
        "calibrated_threshold": calibrated,
        "accuracy_at_calibrated_threshold": (
            calibrated_accuracy(
                {**values, **({"same_qubit_control": control_values}
                              if control_block else {})}, labels, calibrated)
            if calibrated is not None else None
        ),
        "mitigation": mitigation,
        "same_qubit_control": control_block,
        "diagnostics": diagnostics,
        "arm_provenance": {arm: arm_provenance(payload, arm)
                           for arm, (payload, _) in campaigns.items()},
    }


def round1_reference(root: Path) -> dict | None:
    path = root / "artifacts" / "analysis" / "hardware_analysis.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        "dataset": "lc25000",
        "readout": "Z0",
        "live_two_qubit_gates": 3,
        "total_two_qubit_gates": 14,
        "deviations": payload.get("deviations"),
        "arms": payload.get("arms"),
    }


def run(output_path: Path | None = None) -> dict:
    root = repo_root()
    plan_path = hardware_dir(root) / "analysis_plan.json"
    if not plan_path.is_file():
        raise Round2AnalysisError("no round-2 hardware analysis plan; nothing was submitted")
    plan = AnalysisPlan.load(plan_path)
    mitigation_path = hardware_dir(root) / MITIGATION_PLAN
    mitigation_plan = AnalysisPlan.load(mitigation_path) if mitigation_path.is_file() else None

    datasets = [r for r in (analyse_dataset(n, root, plan, mitigation_plan) for n in DATASETS)
                if r]
    if not datasets:
        raise Round2AnalysisError("no round-2 hardware results recorded yet")
    summary = {"plan_declared_at": plan.declared_at,
               "mitigation_plan_declared_at": (mitigation_plan.declared_at
                                               if mitigation_plan else None),
               "round2": datasets, "round1_reference": round1_reference(root)}

    output_path = Path(output_path or hardware_dir(root) / "hardware_analysis.json")
    output_path.write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    manifest = Manifest(default_manifest_path(root), root=root)
    manifest.record_artifact(
        "r2_hardware_analysis", output_path, stage=STAGE, stage_version=STAGE_VERSION,
        seed=SEED,
        upstream=[n for n in manifest.artifacts
                  if n.startswith("r2_") and "_hardware_" in n and n.endswith("mitigated")],
    )
    manifest.save()
    print(f"\nwritten to {output_path}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-path", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        run(args.output_path)
    except (Round2AnalysisError, PlanError) as error:
        print(f"\nFAILED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
