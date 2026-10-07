"""Evaluate the quantum arm on the NCT-CRC patient-disjoint holdout.

Separates two things that a single accuracy number conflates:

**Ranking quality** -- ROC-AUC, which is threshold-free. This is what the
circuit has actually learned about the data.

**Threshold placement** -- where the decision boundary sits on the expectation
value. The model's default is `<Z> > 0`, which is the natural choice for a
balanced problem. NCT-CRC is 62.5% TUM, so a boundary fixed at zero can sit
badly even when the ranking is good, and raw accuracy will understate the model
while looking like a learning failure.

The calibrated threshold is chosen on the **validation** split and then applied
unchanged to the test split. Choosing it on test would be fitting the decision
rule to the data it is scored on.

Both arms are reported: the pre-declared `<Z> > 0` rule, and the
validation-calibrated rule. Neither replaces the other.

    python -m qml_colon.analysis.nct_evaluate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from qml_colon.analysis.metrics import MetricSet, evaluate, results_table, to_rows
from qml_colon.manifest.store import Manifest, default_manifest_path, repo_root
from qml_colon.quantum.model import QuantumModel, build_qnn
from qml_colon.quantum.provenance import ProvenanceError, load_model_for_weights
from qml_colon.training.data import TrainingData

STAGE = "analysis.nct_evaluate"
STAGE_VERSION = "1"

ARTIFACT_PREFIX = "nct_"
DEFAULT_SEED = 20260816


class EvaluationError(RuntimeError):
    """Raised when the quantum arm cannot be evaluated."""


def balanced_accuracy_at(scores: np.ndarray, labels: np.ndarray, t: float) -> float:
    """Mean per-class recall for the rule `score > t`."""
    predicted = (scores > t).astype(np.int8)
    recalls = []
    for cls in (0, 1):
        mask = labels == cls
        if not mask.any():
            continue
        recalls.append(float((predicted[mask] == cls).mean()))
    return float(np.mean(recalls)) if recalls else 0.0


def calibrate_threshold(
    scores: np.ndarray, labels: np.ndarray, n_candidates: int = 512
) -> tuple[float, float]:
    """Pick the threshold maximising balanced accuracy on these scores.

    Candidates are quantiles of the observed scores, so the search adapts to
    wherever the model's output actually lives rather than assuming a range.
    Returns (threshold, balanced accuracy at it).
    """
    if scores.size == 0:
        raise EvaluationError("no scores to calibrate on")
    candidates = np.unique(
        np.quantile(scores, np.linspace(0.0, 1.0, n_candidates))
    )
    # Midpoints between adjacent candidates: a threshold exactly on an observed
    # value is decided by the strict `>` and is needlessly brittle.
    if candidates.size > 1:
        candidates = np.concatenate(
            [[candidates[0] - 1e-9], (candidates[:-1] + candidates[1:]) / 2.0]
        )
    best_t = float(candidates[0])
    best_v = -1.0
    for t in candidates:
        v = balanced_accuracy_at(scores, labels, float(t))
        if v > best_v:
            best_v, best_t = v, float(t)
    return best_t, best_v


def auc_below_chance(
    scores: np.ndarray, labels: np.ndarray, groups: np.ndarray, n_boot: int, seed: int
) -> float:
    """Fraction of group-bootstrap replicates whose ROC-AUC falls below 0.5.

    Resamples the same unit as the reported intervals (design D7): prototype
    groups on LC25000, single images on NCT-CRC where every image is its own
    group. 1.0 means the ranking is inverted, not merely uninformative.
    """
    from sklearn.metrics import roc_auc_score

    scores = np.asarray(scores).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    groups = np.asarray(groups).reshape(-1)
    unique = np.unique(groups)
    rows_by_group = {g: np.flatnonzero(groups == g) for g in unique}
    rng = np.random.default_rng(seed)
    below = total = 0
    for _ in range(n_boot):
        rows = np.concatenate([rows_by_group[g] for g in rng.choice(unique, len(unique))])
        if len(np.unique(labels[rows])) < 2:
            continue
        total += 1
        below += roc_auc_score(labels[rows], scores[rows]) < 0.5
    return below / total if total else float("nan")


def forward(features: np.ndarray, weights: np.ndarray, model: QuantumModel) -> np.ndarray:
    """Exact expectation values for each row.

    The model is required: building a default circuit here is how stored
    weights could be scored against the wrong circuit (weights-provenance).
    """
    qnn = build_qnn(model, input_gradients=False, default_precision=0.0)
    return np.asarray(qnn.forward(features, weights)).reshape(-1)


def run(
    features_dir: Path | None = None,
    split_path: Path | None = None,
    weights_path: Path | None = None,
    seed: int = DEFAULT_SEED,
    n_boot: int = 2000,
    output_path: Path | None = None,
    manifest_path: Path | None = None,
    arm: str = "",
    prefix: str = ARTIFACT_PREFIX,
    baselines_path: Path | None = None,
    force: bool = False,
    disclosure: str | None = None,
) -> dict:
    root = repo_root()
    features_dir = Path(features_dir or root / "artifacts" / "nct")
    split_path = Path(split_path or features_dir / "split.json")
    weights_path = Path(
        weights_path or features_dir / "training" / "quantum_weights.npy"
    )
    output_path = Path(output_path or features_dir / "quantum_evaluation.json")

    if not weights_path.is_file():
        raise EvaluationError(
            f"no trained weights at {weights_path}; run the NCT training arm first"
        )
    # One test evaluation per model (configuration-selection). A repeat must be
    # asked for, and is then recorded as forced.
    if output_path.is_file() and not force:
        raise EvaluationError(
            f"{output_path} already records a test evaluation of these weights; "
            "a model is evaluated on its test split once. Pass force to re-run, "
            "which is recorded as a forced re-evaluation."
        )

    try:
        weights, model, provenance = load_model_for_weights(weights_path)
    except ProvenanceError as error:
        raise EvaluationError(str(error)) from error
    config = provenance.config

    data = TrainingData.load(features_dir=features_dir, split_path=split_path)
    val_x, val_y, _ = data.access("validation")
    # Evaluation is where the test split opens, deliberately and once.
    test_x, test_y, test_groups = data.unsealed("test")

    print(f"model : {model.metrics['two_qubit_gates']} two-qubit gates, "
          f"depth {model.metrics['depth']}, {model.num_weights} weights, "
          f"readout Z{config.observable_qubit} "
          f"(configuration {'inferred' if provenance.inferred else 'recorded'})")
    print(f"data  : validation {len(val_x)}  test {len(test_x)}\n")

    print("computing expectation values ...")
    val_scores = forward(val_x, weights, model)
    test_scores = forward(test_x, weights, model)
    print(f"  validation <Z0> range [{val_scores.min():.4f}, {val_scores.max():.4f}]"
          f"  mean {val_scores.mean():.4f}")
    print(f"  test       <Z0> range [{test_scores.min():.4f}, {test_scores.max():.4f}]"
          f"  mean {test_scores.mean():.4f}\n")

    default_t = config.threshold
    calibrated_t, calibrated_val = calibrate_threshold(val_scores, val_y)
    print(f"threshold (pre-declared)      : {default_t:+.6f}")
    print(f"threshold (validation-chosen) : {calibrated_t:+.6f}  "
          f"-> validation balanced accuracy {calibrated_val:.4f}\n")

    metric_sets: list[MetricSet] = []
    for name, t in (
        ("quantum_z_gt_0", default_t),
        ("quantum_calibrated", calibrated_t),
    ):
        metric_sets.append(
            evaluate(
                arm=name,
                y_true=test_y,
                y_pred=(test_scores > t).astype(np.int8),
                groups=test_groups,
                # Scores are the same for both arms, so ROC-AUC is identical --
                # which is the point: the threshold does not change the ranking.
                scores=test_scores,
                n_boot=n_boot,
                seed=seed,
            )
        )

    print(results_table(metric_sets))

    quantum = {m.arm: m for m in metric_sets}
    auc = quantum["quantum_z_gt_0"].roc_auc
    auc_interval = quantum["quantum_z_gt_0"].intervals.get("roc_auc")
    p_below = auc_below_chance(test_scores, test_y, test_groups, n_boot, seed)

    baselines_path = Path(baselines_path or features_dir / "baselines.json")
    classical = []
    if baselines_path.is_file():
        classical = json.loads(baselines_path.read_text(encoding="utf-8"))["arms"]

    summary = {
        "seed": seed,
        "n_bootstrap": n_boot,
        "n_test_samples": int(len(test_y)),
        "weights_path": str(weights_path),
        "provenance": provenance.describe(),
        "forced_reevaluation": bool(force and output_path.is_file()),
        "disclosure": disclosure,
        "threshold_pre_declared": default_t,
        "threshold_calibrated": calibrated_t,
        "threshold_calibrated_on": "validation",
        "validation_balanced_accuracy_at_calibrated": calibrated_val,
        "roc_auc_test": auc,
        "roc_auc_test_ci": auc_interval.as_row() if auc_interval else None,
        "roc_auc_test_prob_below_chance": p_below,
        "bootstrap_unit": (
            "prototype groups"
            if len(np.unique(test_groups)) < len(test_groups)
            else "images (one group per image)"
        ),
        "score_stats": {
            "validation": {
                "min": float(val_scores.min()),
                "max": float(val_scores.max()),
                "mean": float(val_scores.mean()),
            },
            "test": {
                "min": float(test_scores.min()),
                "max": float(test_scores.max()),
                "mean": float(test_scores.mean()),
            },
        },
        "arms": to_rows(metric_sets),
        "classical_arms": classical,
        "test_reads_during_training": data.reads_of("test"),
    }

    print("\n" + "=" * 70)
    print("  QUANTUM ARM ON THE EXTERNAL COHORT")
    print("=" * 70)
    print(f"  ROC-AUC (threshold-free)        : {auc:.4f}")
    for m in metric_sets:
        print(f"  {m.arm:<30} : acc {m.accuracy:.4f}  "
              f"bal {m.balanced_accuracy:.4f}")
    if classical:
        best = max(classical, key=lambda a: a["balanced_accuracy"])
        print(f"  best classical ({best['arm']:<18}): acc {best['accuracy']:.4f}  "
              f"bal {best['balanced_accuracy']:.4f}  auc {best['roc_auc']:.4f}")
    print("=" * 70 + "\n")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Each evaluated arm gets its own manifest name. Defaulting to the output
    # file's stem means two evaluations cannot silently collide even when the
    # caller forgets to name the arm -- which is what orphaned the first
    # evaluation when the weighted arm was scored.
    name = f"{prefix}{arm}_evaluation" if arm else f"{prefix}{output_path.stem}"
    manifest = Manifest(manifest_path or default_manifest_path(root), root=root)
    manifest.record_entry(name, {
        k: v for k, v in summary.items() if k != "classical_arms"
    })
    manifest.record_artifact(
        name,
        output_path,
        stage=STAGE,
        stage_version=STAGE_VERSION,
        seed=seed,
        upstream=[
            n for n in (f"{prefix}quantum_weights",
                        f"{prefix}weighted_quantum_weights",
                        f"{prefix}quantum_features")
            if n in manifest.artifacts
        ],
    )
    manifest.save()
    print(f"written to {output_path}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", type=Path, default=None)
    parser.add_argument("--split-path", type=Path, default=None)
    parser.add_argument("--weights-path", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--arm", default="", help="name for this arm in the manifest")
    parser.add_argument(
        "--force", action="store_true", help="re-evaluate a model already evaluated on test"
    )
    args = parser.parse_args(argv)

    try:
        run(
            features_dir=args.features_dir,
            split_path=args.split_path,
            weights_path=args.weights_path,
            seed=args.seed,
            n_boot=args.n_boot,
            output_path=args.output_path,
            arm=args.arm,
            force=args.force,
        )
    except EvaluationError as error:
        print(f"\nFAILED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
