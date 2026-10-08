"""LC25000 colon subset ingestion.

Builds the 10,000-image working set (5,000 colon adenocarcinoma, 5,000 colon
benign) and excludes every lung class.

The Kaggle mirror ships the images already partitioned into "Test Set" and
"Train and Validation Set". That partition is a *random* split of augmented
images, which is precisely the leakage this project exists to avoid (design
D1). We therefore pool both directories and discard the vendor split entirely;
the only split that matters is the prototype-group split built downstream.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

STAGE = "data.ingest"
STAGE_VERSION = "1"

# Directory name -> (label, integer code). Adenocarcinoma is the positive class.
COLON_CLASSES: dict[str, tuple[str, int]] = {
    "colon_aca": ("colon_adenocarcinoma", 1),
    "colon_n": ("colon_benign", 0),
}
EXPECTED_PER_CLASS = 5_000
IMAGE_SUFFIXES = {".jpeg", ".jpg"}

# Present in the archive but deliberately out of scope.
LUNG_CLASSES = {"lung_aca", "lung_n", "lung_scc"}


class IngestError(RuntimeError):
    """Raised when the source directory does not yield the expected working set."""


@dataclass(frozen=True, order=True)
class ImageRecord:
    """One image in the working set.

    `key` is the filename stem, unique across the whole colon subset, and is the
    stable identifier used by every downstream stage. Order is by key so the
    working set is deterministic regardless of filesystem traversal order.
    """

    key: str
    path: Path
    label: str
    label_code: int
    class_dir: str


def find_image_root(base: Path) -> Path:
    """Locate the directory whose subtree holds every colon class folder.

    The Kaggle mirror nests each class under a vendor split directory
    ("Test Set", "Train and Validation Set"), so a class folder appears more
    than once. We return the common ancestor of all occurrences rather than the
    first match, so that ingestion pools every copy instead of silently reading
    one vendor partition. Accepts either the archive root or the
    `lung_colon_image_set` directory.
    """
    base = Path(base)
    if not base.exists():
        raise IngestError(f"dataset path does not exist: {base}")

    located: list[Path] = []
    for class_dir in COLON_CLASSES:
        matches = [p for p in base.rglob(class_dir) if p.is_dir()]
        if not matches:
            raise IngestError(
                f"could not find a {class_dir!r} directory under {base}. "
                "Expected the LC25000 layout with per-class folders."
            )
        located.extend(matches)

    ancestor = Path(os.path.commonpath([str(p) for p in located]))
    # commonpath of a single class folder is that folder itself; step up so the
    # per-class rglob below still resolves.
    return ancestor if ancestor.is_dir() and ancestor not in located else ancestor.parent


def _collect_class(image_root: Path, class_dir: str) -> list[Path]:
    """Gather every image for one class, pooling across any vendor split dirs."""
    found: list[Path] = []
    for directory in sorted(image_root.rglob(class_dir)):
        if not directory.is_dir():
            continue
        found.extend(
            p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
    return found


def ingest(dataset_path: Path, strict: bool = True) -> list[ImageRecord]:
    """Build the colon working set.

    Fails with the class name and observed count when a class has fewer than
    5,000 images, per the `data-pipeline` spec, and emits no partial output.
    """
    image_root = find_image_root(Path(dataset_path))

    per_class: dict[str, list[Path]] = {}
    shortfalls: list[str] = []
    for class_dir in COLON_CLASSES:
        paths = _collect_class(image_root, class_dir)
        per_class[class_dir] = paths
        if len(paths) < EXPECTED_PER_CLASS:
            label, _ = COLON_CLASSES[class_dir]
            shortfalls.append(
                f"{class_dir} ({label}): found {len(paths)}, expected {EXPECTED_PER_CLASS}"
            )

    if shortfalls:
        raise IngestError(
            "LC25000 colon classes are incomplete; no artifacts written.\n  "
            + "\n  ".join(shortfalls)
            + f"\nSearched under {image_root}"
        )

    records: list[ImageRecord] = []
    seen: dict[str, Path] = {}
    for class_dir, paths in per_class.items():
        label, code = COLON_CLASSES[class_dir]
        for path in paths:
            key = path.stem
            if key in seen:
                raise IngestError(
                    f"duplicate image key {key!r}: {seen[key]} and {path}. "
                    "Keys must be unique across the colon subset."
                )
            seen[key] = path
            records.append(
                ImageRecord(
                    key=key,
                    path=path,
                    label=label,
                    label_code=code,
                    class_dir=class_dir,
                )
            )

    records.sort()

    if strict:
        total = len(records)
        expected_total = EXPECTED_PER_CLASS * len(COLON_CLASSES)
        if total != expected_total:
            counts = {c: len(p) for c, p in per_class.items()}
            raise IngestError(
                f"expected {expected_total} colon images, assembled {total}: {counts}. "
                "A class directory holds more images than LC25000 defines."
            )
        for record in records:
            if record.class_dir in LUNG_CLASSES:
                raise IngestError(f"lung image leaked into the working set: {record.path}")

    return records


def class_counts(records: list[ImageRecord]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        counts[record.label] = counts.get(record.label, 0) + 1
    return counts


def default_dataset_path() -> Path | None:
    """Best-effort location of the kagglehub download.

    Honours LC25000_PATH first so a run can point at a copy elsewhere.
    """
    override = os.environ.get("LC25000_PATH")
    if override:
        return Path(override)

    cache = (
        Path.home()
        / ".cache"
        / "kagglehub"
        / "datasets"
        / "javaidahmadwani"
        / "lc25000"
        / "versions"
    )
    if cache.is_dir():
        versions = sorted(
            (p for p in cache.iterdir() if p.is_dir()),
            key=lambda p: int(p.name) if p.name.isdigit() else -1,
        )
        if versions:
            return versions[-1]
    return None
