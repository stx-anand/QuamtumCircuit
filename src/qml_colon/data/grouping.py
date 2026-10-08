"""Prototype group recovery.

LC25000's 10,000 colon images are rotation/flip augmentations of 500 source
tiles, and the filenames (`colonca1` … `colonca5000`) carry no prototype
identity. Recovering that identity is what makes a leakage-free split possible.

Primary source is the published LC25000-clean grouping (design D1), which
identified the source-tile clusters for exactly this problem. A validated
embedding-clustering fallback exists behind the same interface for the case
where the published file becomes unavailable.

Thresholds here are calibrated against the real grouping; see design D1.
"""

from __future__ import annotations

import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from qml_colon.data.ingest import ImageRecord

STAGE = "data.grouping"
STAGE_VERSION = "1"

# Structural prior: 500 source tiles, ~20 augmentations each.
EXPECTED_GROUPS = 500
MIN_GROUPS = 450
MAX_GROUPS = 550

# Fails: a group this large suggests a degenerate clustering. Set to 60 after
# observing max=53 in the published grouping (design D1). Over-merging is the
# conservative direction, so this ceiling is deliberately loose.
MAX_GROUP_SIZE = 60

# Warns: over-splitting a prototype is what actually leaks, so small groups are
# surfaced and recorded, but do not fail the stage.
SMALL_GROUP_SIZE = 5

GROUPS_CSV_URL = (
    "https://raw.githubusercontent.com/GeorgeBatch/LC25000-clean/main/"
    "kaggle/lc25000_image_groups.csv"
)
DEFAULT_GROUPS_CSV = Path("data/external/lc25000_image_groups.csv")


class GroupingError(RuntimeError):
    """Raised when recovered groups fail structural validation."""


@dataclass
class GroupingResult:
    """Group assignment plus the evidence that justifies trusting it."""

    assignment: dict[str, str]  # image key -> group id
    method: str
    source: str
    group_count: int
    size_min: int
    size_max: int
    size_mean: float
    size_median: float
    small_groups: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def evidence(self) -> dict:
        """Manifest-safe record of how grouping was established and validated."""
        return {
            "method": self.method,
            "source": self.source,
            "group_count": self.group_count,
            "size_min": self.size_min,
            "size_max": self.size_max,
            "size_mean": round(self.size_mean, 4),
            "size_median": self.size_median,
            "expected_groups": EXPECTED_GROUPS,
            "accepted_group_range": [MIN_GROUPS, MAX_GROUPS],
            "max_group_size_threshold": MAX_GROUP_SIZE,
            "small_group_threshold": SMALL_GROUP_SIZE,
            "small_group_count": len(self.small_groups),
            "small_group_ids": sorted(self.small_groups),
            "warnings": self.warnings,
        }


def _size_stats(sizes: list[int]) -> tuple[int, int, float, float]:
    ordered = sorted(sizes)
    n = len(ordered)
    median = (
        float(ordered[n // 2])
        if n % 2
        else (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0
    )
    return ordered[0], ordered[-1], sum(ordered) / n, median


def validate_grouping(
    assignment: dict[str, str],
    records: list[ImageRecord],
    method: str,
    source: str,
) -> GroupingResult:
    """Validate an assignment against the structural prior.

    Fails on: unassigned images, a group spanning both class labels, a group
    count outside [450, 550], or any group larger than MAX_GROUP_SIZE.
    Warns on: groups smaller than SMALL_GROUP_SIZE.
    """
    missing = [r.key for r in records if r.key not in assignment]
    if missing:
        raise GroupingError(
            f"{len(missing)} image(s) have no group assignment, e.g. {missing[:5]}. "
            "Every image in the working set must carry exactly one group id."
        )

    labels_per_group: dict[str, set[str]] = {}
    for record in records:
        labels_per_group.setdefault(assignment[record.key], set()).add(record.label)

    straddling = sorted(g for g, labels in labels_per_group.items() if len(labels) > 1)
    if straddling:
        raise GroupingError(
            f"{len(straddling)} group(s) span more than one class label, e.g. "
            f"{straddling[:5]}. A prototype cannot belong to two classes."
        )

    sizes = Counter(assignment[r.key] for r in records)
    group_count = len(sizes)
    size_min, size_max, size_mean, size_median = _size_stats(list(sizes.values()))

    def distribution_report() -> str:
        histogram = Counter(sizes.values())
        rendered = ", ".join(f"{s}:{c}" for s, c in sorted(histogram.items()))
        return (
            f"groups={group_count} min={size_min} max={size_max} "
            f"mean={size_mean:.2f} median={size_median}\n"
            f"  size:count -> {rendered}"
        )

    if not MIN_GROUPS <= group_count <= MAX_GROUPS:
        raise GroupingError(
            f"recovered {group_count} groups, outside the accepted range "
            f"[{MIN_GROUPS}, {MAX_GROUPS}] implied by {EXPECTED_GROUPS} source tiles. "
            f"No split emitted.\n  {distribution_report()}"
        )

    oversized = sorted(g for g, size in sizes.items() if size > MAX_GROUP_SIZE)
    if oversized:
        raise GroupingError(
            f"{len(oversized)} group(s) exceed {MAX_GROUP_SIZE} members, e.g. "
            f"{oversized[:5]}. This suggests a degenerate clustering. "
            f"No split emitted.\n  {distribution_report()}"
        )

    small_groups = sorted(g for g, size in sizes.items() if size < SMALL_GROUP_SIZE)
    messages: list[str] = []
    if small_groups:
        # Over-splitting places correlated images on both sides of a split, so
        # this is the direction that can inflate accuracy. Recorded, not fatal.
        messages.append(
            f"{len(small_groups)} group(s) have fewer than {SMALL_GROUP_SIZE} members "
            f"({small_groups[:5]}{'...' if len(small_groups) > 5 else ''}). "
            "These may be over-split prototypes; recorded in the manifest for audit."
        )
        warnings.warn(messages[-1], stacklevel=2)

    return GroupingResult(
        assignment=assignment,
        method=method,
        source=source,
        group_count=group_count,
        size_min=size_min,
        size_max=size_max,
        size_mean=size_mean,
        size_median=size_median,
        small_groups=small_groups,
        warnings=messages,
    )


def load_published_grouping(
    records: list[ImageRecord],
    csv_path: Path | None = None,
) -> GroupingResult:
    """Design D1 primary path: the LC25000-clean prototype clustering.

    Group ids are namespaced by tissue and class so they cannot collide with
    the lung groups sharing the same integer space in the source file.
    """
    import pandas as pd

    path = Path(csv_path) if csv_path is not None else DEFAULT_GROUPS_CSV
    if not path.is_file():
        raise GroupingError(
            f"published grouping not found at {path}. Download it from "
            f"{GROUPS_CSV_URL} (see design D1), or use the embedding fallback."
        )

    frame = pd.read_csv(path)
    required = {"stem", "group_id"}
    if not required.issubset(frame.columns):
        raise GroupingError(
            f"{path} is missing column(s) {sorted(required - set(frame.columns))}; "
            f"found {list(frame.columns)}"
        )

    by_stem = dict(zip(frame["stem"].astype(str), frame["group_id"].astype(str), strict=True))

    assignment: dict[str, str] = {}
    unmatched: list[str] = []
    for record in records:
        group = by_stem.get(record.key)
        if group is None:
            unmatched.append(record.key)
        else:
            assignment[record.key] = f"{record.class_dir}:{group}"

    if unmatched:
        raise GroupingError(
            f"{len(unmatched)} image(s) in the working set are absent from {path.name}, "
            f"e.g. {unmatched[:5]}. The grouping file does not cover this dataset copy."
        )

    return validate_grouping(
        assignment=assignment,
        records=records,
        method="published:LC25000-clean",
        source=str(path),
    )


def recover_groups(
    records: list[ImageRecord],
    csv_path: Path | None = None,
    allow_fallback: bool = True,
) -> GroupingResult:
    """Recover prototype groups, preferring the published clustering."""
    try:
        return load_published_grouping(records, csv_path=csv_path)
    except GroupingError:
        if not allow_fallback:
            raise
        warnings.warn(
            "published grouping unusable; falling back to embedding clustering "
            "(design D1 fallback). The manuscript must report which path was used.",
            stacklevel=2,
        )
        return cluster_groups_from_embeddings(records)


def cluster_groups_from_embeddings(
    records: list[ImageRecord],
    embeddings=None,
    clusters_per_class: int = 250,
    seed: int = 0,
) -> GroupingResult:
    """Design D1 fallback: cluster within each class into ~250 prototypes.

    Clustering runs per class, so a cluster can never span class labels by
    construction. The caller supplies embeddings keyed by image key; when
    omitted they are computed with the frozen feature extractor.
    """
    import numpy as np
    from sklearn.cluster import KMeans

    if embeddings is None:
        from qml_colon.features.extract import extract_embeddings

        embeddings = extract_embeddings(records)

    assignment: dict[str, str] = {}
    for class_dir in sorted({r.class_dir for r in records}):
        members = [r for r in records if r.class_dir == class_dir]
        matrix = np.stack([embeddings[r.key] for r in members])
        k = min(clusters_per_class, len(members))
        labels = KMeans(n_clusters=k, random_state=seed, n_init="auto").fit_predict(matrix)
        for record, label in zip(members, labels, strict=True):
            assignment[record.key] = f"{class_dir}:k{label}"

    return validate_grouping(
        assignment=assignment,
        records=records,
        method=f"fallback:kmeans(k={clusters_per_class},seed={seed})",
        source="embeddings",
    )
