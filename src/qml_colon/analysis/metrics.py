"""Metrics and group-level confidence intervals.

Confidence intervals resample **prototype groups**, not images (design D7).
Twenty rotations of one tissue tile are not twenty independent observations; a
per-image bootstrap over a 1,474-image test split would report intervals roughly
sqrt(20) ~ 4.5x too narrow and manufacture significance that is not there. With
~77 test groups the honest intervals are wide, and that is the publishable
finding.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

STAGE = "analysis.metrics"
STAGE_VERSION = "1"

DEFAULT_BOOTSTRAP = 2000
DEFAULT_CONFIDENCE = 0.95

# Below this many samples a metric is reported with an explicit caveat.
SMALL_SAMPLE_THRESHOLD = 100


@dataclass
class Interval:
    low: float
    high: float

    def as_row(self) -> dict:
        return {"low": round(self.low, 6), "high": round(self.high, 6)}


@dataclass
class MetricSet:
    """Every metric the `evaluation` spec requires, plus its provenance."""

    arm: str
    n_samples: int
    n_groups: int
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float | None
    confusion_matrix: list[list[int]]
    intervals: dict[str, Interval] = field(default_factory=dict)
    small_sample: bool = False

    def as_row(self) -> dict:
        row = {
            "arm": self.arm,
            "n_samples": self.n_samples,
            "n_groups": self.n_groups,
            "accuracy": round(self.accuracy, 6),
            "balanced_accuracy": round(self.balanced_accuracy, 6),
            "precision": round(self.precision, 6),
            "recall": round(self.recall, 6),
            "f1": round(self.f1, 6),
            "roc_auc": None if self.roc_auc is None else round(self.roc_auc, 6),
            "confusion_matrix": self.confusion_matrix,
            "intervals": {k: v.as_row() for k, v in sorted(self.intervals.items())},
            "small_sample": self.small_sample,
        }
        if self.small_sample:
            row["small_sample_note"] = (
                f"computed over {self.n_samples} samples "
                f"(< {SMALL_SAMPLE_THRESHOLD}); treat as indicative"
            )
        return row


def _point_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores=None) -> dict:
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    values = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    # AUC is undefined when a resample happens to contain one class only.
    values["roc_auc"] = (
        float(roc_auc_score(y_true, scores))
        if scores is not None and len(np.unique(y_true)) > 1
        else None
    )
    values["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    return values


def group_bootstrap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    scores: np.ndarray | None = None,
    n_boot: int = DEFAULT_BOOTSTRAP,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 0,
) -> dict[str, Interval]:
    """Percentile bootstrap over prototype groups (design D7).

    Each replicate draws `n_groups` groups with replacement and pools every
    image belonging to them, so correlated augmentations move together as a
    unit -- which is the whole point.
    """
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    groups = np.asarray(groups).reshape(-1)

    unique = np.unique(groups)
    rows_by_group = {g: np.flatnonzero(groups == g) for g in unique}
    rng = np.random.default_rng(seed)

    collected: dict[str, list[float]] = {}
    for _ in range(n_boot):
        drawn = rng.choice(unique, size=len(unique), replace=True)
        rows = np.concatenate([rows_by_group[g] for g in drawn])
        if len(np.unique(y_true[rows])) < 2:
            continue  # degenerate replicate; precision/recall are meaningless
        replicate = _point_metrics(
            y_true[rows], y_pred[rows], None if scores is None else np.asarray(scores)[rows]
        )
        for name, value in replicate.items():
            if name == "confusion_matrix" or value is None:
                continue
            collected.setdefault(name, []).append(float(value))

    alpha = (1.0 - confidence) / 2.0
    return {
        name: Interval(
            low=float(np.quantile(values, alpha)),
            high=float(np.quantile(values, 1.0 - alpha)),
        )
        for name, values in collected.items()
        if values
    }


def evaluate(
    arm: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    scores: np.ndarray | None = None,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = 0,
) -> MetricSet:
    """Full metric set with group-level intervals."""
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    groups = np.asarray(groups).reshape(-1)

    if not (len(y_true) == len(y_pred) == len(groups)):
        raise ValueError(
            f"length mismatch: y_true={len(y_true)} y_pred={len(y_pred)} groups={len(groups)}"
        )

    point = _point_metrics(y_true, y_pred, scores)
    intervals = group_bootstrap(
        y_true, y_pred, groups, scores=scores, n_boot=n_boot, seed=seed
    )

    return MetricSet(
        arm=arm,
        n_samples=len(y_true),
        n_groups=int(len(np.unique(groups))),
        accuracy=point["accuracy"],
        balanced_accuracy=point["balanced_accuracy"],
        precision=point["precision"],
        recall=point["recall"],
        f1=point["f1"],
        roc_auc=point["roc_auc"],
        confusion_matrix=point["confusion_matrix"],
        intervals=intervals,
        small_sample=len(y_true) < SMALL_SAMPLE_THRESHOLD,
    )


def results_table(metric_sets: list[MetricSet]) -> str:
    """Render the headline comparison table."""
    header = (
        f"{'arm':<24} {'n':>6} {'grp':>5} {'acc':>7} {'95% CI':>18} "
        f"{'bal_acc':>8} {'f1':>7} {'auc':>7}"
    )
    lines = [header, "-" * len(header)]
    for m in metric_sets:
        ci = m.intervals.get("accuracy")
        ci_text = f"[{ci.low:.4f}, {ci.high:.4f}]" if ci else "-"
        auc = "-" if m.roc_auc is None else f"{m.roc_auc:.4f}"
        flag = " *" if m.small_sample else ""
        lines.append(
            f"{m.arm:<24} {m.n_samples:>6} {m.n_groups:>5} {m.accuracy:>7.4f} "
            f"{ci_text:>18} {m.balanced_accuracy:>8.4f} {m.f1:>7.4f} {auc:>7}{flag}"
        )
    if any(m.small_sample for m in metric_sets):
        lines.append(f"  * fewer than {SMALL_SAMPLE_THRESHOLD} samples; indicative only")
    lines.append("")
    # On LC25000 each group is a prototype with ~20 augmented siblings, so
    # resampling groups is what makes the interval honest (design D7). On
    # NCT-CRC every image is its own group, so the same code performs an
    # ordinary image-level bootstrap -- claiming otherwise would overstate what
    # the interval accounts for.
    grouped = any(m.n_groups < m.n_samples for m in metric_sets)
    if grouped:
        lines.append(
            "Intervals are percentile bootstrap over prototype GROUPS, not images"
        )
        lines.append(
            "(design D7): augmented siblings are not independent observations."
        )
    else:
        lines.append(
            "Intervals are percentile bootstrap over images: one group per image,"
        )
        lines.append(
            "so there are no augmented siblings to account for in this dataset."
        )
    return "\n".join(lines)


def to_rows(metric_sets: list[MetricSet]) -> list[dict]:
    return [m.as_row() for m in metric_sets]


def asdict_safe(metric_set: MetricSet) -> dict:
    return asdict(metric_set)
