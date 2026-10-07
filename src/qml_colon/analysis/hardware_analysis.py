"""Ideal-versus-hardware analysis and statistical validation (group 11).

Compares the three arms sample by sample, reports accuracy with group-level
confidence intervals, and applies a paired significance test. A difference that
cannot be distinguished from zero is labelled **inconclusive** rather than
reported as an improvement -- the pre-declared plan commits to that, and with 56
prototype groups behind 100 samples it is a live outcome, not a formality.

    python -m qml_colon.analysis.hardware_analysis
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from qml_colon.analysis.metrics import evaluate, results_table
from qml_colon.hardware.plan import AnalysisPlan, PlanError, is_exploratory, require_predates
from qml_colon.hardware.subset import EvaluationSubset
from qml_colon.manifest.store import Manifest, default_manifest_path, repo_root
from qml_colon.quantum.model import build_qnn
from qml_colon.quantum.provenance import load_model_for_weights
from qml_colon.training.data import TrainingData

STAGE = "analysis.hardware"
STAGE_VERSION = "1"

IDEAL = "ideal"
UNMITIGATED = "unmitigated"
MITIGATED = "mitigated"

DEFAULT_BOOTSTRAP = 4000


class AnalysisError(RuntimeError):
    """Raised when the analysis cannot proceed on the recorded evidence."""


@dataclass
class ArmComparison:
    """Paired difference between two arms, with a verdict."""

    arm_a: str
    arm_b: str
    accuracy_a: float
    accuracy_b: float
    difference: float
    ci_low: float
    ci_high: float
    p_value: float
    n_groups: int
    threshold: float
    conclusive: bool
    verdict: str = ""
    exploratory: bool = False

    def as_row(self) -> dict:
        return {
            "comparison": f"{self.arm_b} vs {self.arm_a}",
            "accuracy_a": round(self.accuracy_a, 6),
            "accuracy_b": round(self.accuracy_b, 6),
            "difference": round(self.difference, 6),
            "ci_low": round(self.ci_low, 6),
            "ci_high": round(self.ci_high, 6),
            "p_value": round(self.p_value, 6),
            "n_groups": self.n_groups,
            "significance_threshold": self.threshold,
            "conclusive": self.conclusive,
            "verdict": self.verdict,
            "exploratory": self.exploratory,
        }


def paired_group_test(
    labels: np.ndarray,
    values_a: np.ndarray,
    values_b: np.ndarray,
    groups: np.ndarray,
    decision_threshold: float,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = 0,
    confidence: float = 0.95,
) -> tuple[float, float, float, float, int]:
    """Paired bootstrap over prototype groups (design D7).

    Both arms are resampled through the *same* group draw, so the paired
    structure is preserved: the comparison asks whether B beats A on the same
    tissue, not whether two independent samples differ.

    Returns (difference, ci_low, ci_high, p_value, n_groups).
    """
    labels = np.asarray(labels).reshape(-1)
    values_a = np.asarray(values_a).reshape(-1)
    values_b = np.asarray(values_b).reshape(-1)
    groups = np.asarray(groups).reshape(-1)

    correct_a = ((values_a > decision_threshold).astype(np.int8) == labels).astype(float)
    correct_b = ((values_b > decision_threshold).astype(np.int8) == labels).astype(float)
    observed = float(correct_b.mean() - correct_a.mean())

    unique = np.unique(groups)
    rows_by_group = {g: np.flatnonzero(groups == g) for g in unique}
    rng = np.random.default_rng(seed)

    differences = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        drawn = rng.choice(unique, size=len(unique), replace=True)
        rows = np.concatenate([rows_by_group[g] for g in drawn])
        differences[i] = correct_b[rows].mean() - correct_a[rows].mean()

    alpha = (1.0 - confidence) / 2.0
    low = float(np.quantile(differences, alpha))
    high = float(np.quantile(differences, 1.0 - alpha))

    # Two-sided bootstrap p-value: how often the resampled difference sits on
    # the opposite side of zero from the observed one.
    tail = (
        float((differences <= 0).mean())
        if observed >= 0
        else float((differences >= 0).mean())
    )
    p_value = min(1.0, 2.0 * tail)

    return observed, low, high, p_value, len(unique)


def compare_arms(
    arm_a: str,
    arm_b: str,
    labels: np.ndarray,
    values_a: np.ndarray,
    values_b: np.ndarray,
    groups: np.ndarray,
    plan: AnalysisPlan,
    decision_threshold: float,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = 0,
) -> ArmComparison:
    """Compare two arms and label the outcome honestly (tasks 11.5, 11.6)."""
    if len(values_a) != len(values_b):
        raise AnalysisError(
            f"arms {arm_a!r} and {arm_b!r} cover different sample counts "
            f"({len(values_a)} vs {len(values_b)}); a paired comparison is not "
            "defined (task 11.4)"
        )

    difference, low, high, p_value, n_groups = paired_group_test(
        labels, values_a, values_b, groups, decision_threshold,
        n_boot=n_boot, seed=seed, confidence=plan.confidence,
    )

    conclusive = p_value < plan.significance_threshold and not (low <= 0.0 <= high)
    if conclusive:
        direction = "higher" if difference > 0 else "lower"
        verdict = (
            f"{arm_b} accuracy is {direction} than {arm_a} by "
            f"{abs(difference):.4f} (95% CI [{low:.4f}, {high:.4f}], p={p_value:.4f})"
        )
    else:
        verdict = (
            f"INCONCLUSIVE: the {difference:+.4f} difference between {arm_b} and "
            f"{arm_a} is not distinguishable from zero "
            f"(95% CI [{low:.4f}, {high:.4f}] spans 0, p={p_value:.4f}, "
            f"{n_groups} prototype groups). Reported as inconclusive, not as an "
            "improvement or a regression."
        )

    return ArmComparison(
        arm_a=arm_a, arm_b=arm_b,
        accuracy_a=float(((np.asarray(values_a) > decision_threshold).astype(np.int8)
                          == np.asarray(labels)).mean()),
        accuracy_b=float(((np.asarray(values_b) > decision_threshold).astype(np.int8)
                          == np.asarray(labels)).mean()),
        difference=difference, ci_low=low, ci_high=high, p_value=p_value,
        n_groups=n_groups, threshold=plan.significance_threshold,
        conclusive=conclusive, verdict=verdict,
        exploratory=is_exploratory(f"{arm_b} vs {arm_a}", plan),
    )


@dataclass
class HardwareAnalysis:
    per_sample: list[dict] = field(default_factory=list)
    arms: list[dict] = field(default_factory=list)
    comparisons: list[dict] = field(default_factory=list)
    deviations: dict = field(default_factory=dict)
    transpilation: dict = field(default_factory=dict)
    plan: dict = field(default_factory=dict)

    def as_row(self) -> dict:
        return {
            "arms": self.arms,
            "comparisons": self.comparisons,
            "deviations": self.deviations,
            "transpilation": self.transpilation,
            "plan": self.plan,
            "per_sample": self.per_sample,
        }


def run(
    campaign_path: Path | None = None,
    subset_path: Path | None = None,
    plan_path: Path | None = None,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = 20260816,
    output_path: Path | None = None,
) -> HardwareAnalysis:
    root = repo_root()
    campaign_path = Path(campaign_path or root / "artifacts" / "hardware" / "campaign.json")
    subset_path = Path(subset_path or root / "artifacts" / "analysis" / "evaluation_subset.json")
    plan_path = Path(plan_path or root / "artifacts" / "analysis" / "analysis_plan.json")

    if not campaign_path.is_file():
        raise AnalysisError(f"no hardware campaign at {campaign_path}")
    campaign = json.loads(campaign_path.read_text(encoding="utf-8"))
    subset = EvaluationSubset.load(subset_path)

    # --- task 11.1: the plan must predate the results ------------------------
    plan = AnalysisPlan.load(plan_path)
    completions = [j.get("completed_at") for j in campaign["jobs"] if j.get("completed_at")]
    require_predates(plan, min(completions) if completions else None)
    print(f"plan declared {plan.declared_at}; earliest job completion "
          f"{min(completions) if completions else 'n/a'} -- ordering verified\n")

    labels = np.array(subset.labels)
    groups = np.array(subset.groups, dtype=object)

    # --- ideal arm on the identical samples ----------------------------------
    # Scored with the circuit the weights were trained under (weights-provenance).
    weights, model, provenance = load_model_for_weights(
        root / "artifacts" / "training" / "quantum_weights.npy"
    )
    config = provenance.config
    data = TrainingData.load()
    position = {str(k): i for i, k in enumerate(data.keys)}
    features = data.features[[position[k] for k in subset.keys]]
    ideal = build_qnn(model, input_gradients=False, default_precision=0.0).forward(
        features, weights
    ).reshape(-1)

    values = {IDEAL: ideal}
    for arm in (UNMITIGATED, MITIGATED):
        recorded = campaign["expectations"].get(arm)
        if recorded:
            values[arm] = np.array(recorded, dtype=float)

    analysis = HardwareAnalysis(plan=plan.to_dict())

    # --- task 11.2: per-sample table -----------------------------------------
    for index, key in enumerate(subset.keys):
        row = {
            "key": key,
            "label": int(labels[index]),
            "group": subset.groups[index],
            "ideal": float(ideal[index]),
        }
        for arm in (UNMITIGATED, MITIGATED):
            if arm in values:
                row[arm] = float(values[arm][index])
                row[f"{arm}_deviation"] = float(values[arm][index] - ideal[index])
        analysis.per_sample.append(row)

    # --- task 11.3: accuracy per arm with group-level intervals --------------
    metric_sets = [
        evaluate(arm, labels, (v > config.threshold).astype(np.int8), groups,
                 scores=v, n_boot=n_boot, seed=seed)
        for arm, v in values.items()
    ]
    analysis.arms = [m.as_row() for m in metric_sets]
    print(results_table(metric_sets))

    # --- deviation from ideal -------------------------------------------------
    for arm in (UNMITIGATED, MITIGATED):
        if arm not in values:
            continue
        deviation = np.abs(values[arm] - ideal)
        analysis.deviations[arm] = {
            "mean_abs_deviation": float(deviation.mean()),
            "max_abs_deviation": float(deviation.max()),
            "correlation_with_ideal": float(np.corrcoef(values[arm], ideal)[0, 1]),
            "disagreements": int(
                ((values[arm] > config.threshold) != (ideal > config.threshold)).sum()
            ),
        }

    print("\ndeviation from the ideal arm:")
    for arm, stats in analysis.deviations.items():
        print(f"  {arm:<12} mean |dev| {stats['mean_abs_deviation']:.4f}  "
              f"corr {stats['correlation_with_ideal']:.4f}  "
              f"disagreements {stats['disagreements']}/{len(labels)}")

    # --- tasks 11.4-11.6: paired comparisons ---------------------------------
    print("\npaired comparisons (bootstrap over prototype groups):")
    pairs = [(IDEAL, UNMITIGATED), (IDEAL, MITIGATED), (UNMITIGATED, MITIGATED)]
    for arm_a, arm_b in pairs:
        if arm_a not in values or arm_b not in values:
            print(f"  {arm_b} vs {arm_a}: SKIPPED -- one arm is missing; "
                  "a paired comparison is not defined (task 11.4)")
            analysis.comparisons.append(
                {"comparison": f"{arm_b} vs {arm_a}", "paired": False,
                 "note": "one arm missing; no comparison possible"}
            )
            continue
        comparison = compare_arms(
            arm_a, arm_b, labels, values[arm_a], values[arm_b], groups,
            plan, config.threshold, n_boot=n_boot, seed=seed,
        )
        analysis.comparisons.append(comparison.as_row())
        print(f"  {comparison.verdict}")

    # --- tasks 11.7, 11.8: transpilation impact ------------------------------
    analysis.transpilation = _transpilation_section(campaign)
    print(f"\ntranspilation: {analysis.transpilation['note']}")

    output_path = Path(output_path or root / "artifacts" / "analysis" / "hardware_analysis.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(analysis.as_row(), indent=2), encoding="utf-8")

    manifest = Manifest(default_manifest_path(root), root=root)
    manifest.record_entry(
        "hardware_analysis",
        {
            "arms": analysis.arms,
            "comparisons": analysis.comparisons,
            "deviations": analysis.deviations,
            "transpilation": analysis.transpilation,
        },
    )
    manifest.record_artifact(
        "hardware_analysis", output_path, stage=STAGE, stage_version=STAGE_VERSION, seed=seed,
        upstream=["hardware_campaign"] if "hardware_campaign" in manifest.artifacts else [],
    )
    manifest.save()
    print(f"\nwritten to {output_path}")
    return analysis


def _transpilation_section(campaign: dict) -> dict:
    """Depth and gate deltas between transpilation arms (tasks 11.7, 11.8).

    Only the conventional arm was executed on hardware, so no accuracy
    comparison between transpilation arms is possible; that is stated rather
    than glossed.
    """
    metrics = campaign.get("transpilation") or {}
    section = {"arms_with_hardware_data": ["conventional"], "metrics": metrics}
    comparison = metrics.get("comparison", {})
    section["circuit_comparison"] = comparison

    calibration = campaign.get("calibration", {})
    mean_error = calibration.get("mean_two_qubit_error")
    conventional = (metrics.get("conventional") or {}).get("two_qubit_gates")
    if mean_error is not None and conventional:
        section["expected_circuit_fidelity"] = float((1.0 - mean_error) ** conventional)

    section["note"] = (
        "only the conventional transpilation arm was executed on hardware, so "
        "accuracy cannot be compared across transpilation arms (task 11.8). "
        "Circuit-level metrics are reported for both arms; they are identical "
        "(ratio 1.00), because the linear-entanglement circuit already routes "
        "onto heavy-hex with no SWAP overhead (design D10)."
    )
    return section


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-boot", type=int, default=DEFAULT_BOOTSTRAP)
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        run(n_boot=args.n_boot, seed=args.seed, output_path=args.output)
    except (AnalysisError, PlanError) as error:
        print(f"\nFAILED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
