"""NCT-CRC-HE-100K / CRC-VAL-HE-7K ingestion — external validation dataset.

Kather et al. (2018), DOI 10.5281/zenodo.1214456, CC-BY-4.0.

Why this dataset is here
------------------------
LC25000 required reconstructing prototype groups from a third-party clustering
because its 10,000 colon images derive from only ~500 augmented tissue tiles.
This dataset needs none of that: `CRC-VAL-HE-7K` comes from **N=50 patients with
no overlap** with the N=86 slides behind `NCT-CRC-HE-100K`, and patches are
non-overlapping rather than augmented. The train/test boundary is therefore a
genuine patient-level holdout, supplied by the authors.

Scope
-----
Binary **TUM vs NORM** only, chosen to mirror LC25000's adenocarcinoma-vs-benign
task so the same 8-qubit circuit, training loop and statistics apply unchanged:

    NORM = normal colon mucosa            -> label 0  (cf. colon_benign)
    TUM  = colorectal adenocarcinoma      -> label 1  (cf. colon_adenocarcinoma)

The other seven classes (ADI, BACK, DEB, LYM, MUC, MUS, STR) are ignored. That
is a deliberate scope choice, not an oversight: a 9-class task would need a
different readout than a single thresholded Pauli-Z.

The grouping caveat — read this before quoting any interval
-----------------------------------------------------------
**Neither distributed set contains patient or slide identifiers.** Filenames are
`TUM-TCGA-YYKLKLPC.tif`, where `TCGA` is a constant literal and the suffix is
random. Verified against the published zip index.

Consequences, which must be stated wherever results from this dataset appear:

* The train/test split **is** patient-disjoint, so the point estimate on
  CRC-VAL-HE-7K is unbiased. This is the property LC25000 could not offer.
* Patient identity is **not recoverable**, so each image is treated as its own
  group and the group bootstrap degrades to a per-image bootstrap. With 1,976
  test images drawn from 50 patients, those intervals are **optimistically
  narrow** — the same correlation problem design D7 solves for LC25000, in a
  place the distributed data cannot fix.

Class balance
-------------
Both sides are imbalanced toward tumour (~62% TUM). A constant "always TUM"
classifier scores about 0.625 on the test set, so **accuracy alone is
misleading** — the dataset authors warn about exactly this. Report balanced
accuracy and ROC-AUC as primary.

    python -m qml_colon.data.nct_crc
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from qml_colon.data.ingest import ImageRecord
from qml_colon.data.splitting import SPLIT_NAMES, SplitError, SplitManifest
from qml_colon.manifest.store import Manifest, default_manifest_path, hash_json, repo_root

STAGE = "data.nct_crc"
STAGE_VERSION = "1"

# Binary subset. Keys mirror the LC25000 label codes so downstream code and
# figures read identically across the two datasets.
CLASSES: dict[str, tuple[str, int]] = {
    "NORM": ("colon_normal_mucosa", 0),
    "TUM": ("colon_adenocarcinoma_epithelium", 1),
}

TRAIN_SET = "NCT-CRC-HE-100K"
TEST_SET = "CRC-VAL-HE-7K"

IMAGE_SUFFIXES = {".tif", ".tiff"}

# Counts read from the published zip indexes; used as a sanity check, not as a
# hard requirement, since a partial extraction is a legitimate smaller run.
# Counted from each archive's own central directory, not from the paper. Both
# sets verified 2026-10-05 against the downloaded archives:
#   NCT-CRC-HE-100K  md5 6fd702d11df6292bc054397ae038a464
#   CRC-VAL-HE-7K    md5 2fd1651b4f94ebd818ebf90ad2b6ce06
# An earlier draft of this file carried TEST_SET TUM=1235 from the literature,
# which the archive contradicts by 2 files. The training figures did match.
EXPECTED = {
    TRAIN_SET: {"TUM": 14_317, "NORM": 8_763},
    TEST_SET: {"TUM": 1_233, "NORM": 741},
}
EXPECTED_VERIFIED = (TRAIN_SET, TEST_SET)

DEFAULT_VALIDATION_FRACTION = 0.15
DEFAULT_SEED = 20260816
DEFAULT_ROOT = Path("data/external/nct-crc")


class NCTError(RuntimeError):
    """Raised when the NCT-CRC working set cannot be assembled."""


@dataclass
class NCTWorkingSet:
    """The binary TUM/NORM working set, already partitioned by the authors."""

    train_pool: list[ImageRecord]   # from NCT-CRC-HE-100K  (train + validation)
    test: list[ImageRecord]         # from CRC-VAL-HE-7K    (patient-disjoint)

    def counts(self) -> dict:
        return {
            TRAIN_SET: dict(Counter(r.label for r in self.train_pool)),
            TEST_SET: dict(Counter(r.label for r in self.test)),
        }


# --- extraction ---------------------------------------------------------------


def ensure_extracted(root: Path | None = None, members: tuple[str, ...] = (TRAIN_SET, TEST_SET)):
    """Extract only the TUM and NORM directories from each archive.

    Unpacking all nine classes would cost roughly four times the disk for seven
    classes this study does not use.
    """
    root = Path(root or DEFAULT_ROOT)
    for name in members:
        target = root / name
        archive = root / f"{name}.zip"
        if target.is_dir() and any(target.rglob("*.tif")):
            continue
        if not archive.is_file():
            raise NCTError(
                f"neither {target} nor {archive} exists. Download from "
                "https://zenodo.org/records/1214456"
            )
        wanted = tuple(f"{name}/{c}/" for c in CLASSES)
        print(f"      extracting {', '.join(CLASSES)} from {archive.name} ...")
        with zipfile.ZipFile(archive) as zf:
            selected = [n for n in zf.namelist() if n.startswith(wanted)]
            if not selected:
                raise NCTError(f"{archive.name} contains no {list(CLASSES)} entries")
            zf.extractall(root, members=selected)
        print(f"      extracted {len(selected)} files")
    return root


# --- ingestion ----------------------------------------------------------------


def ingest_set(root: Path, set_name: str, strict: bool = True) -> list[ImageRecord]:
    """Load the TUM and NORM images of one distributed set."""
    base = Path(root) / set_name
    if not base.is_dir():
        raise NCTError(f"{base} does not exist; extract the archive first")

    records: list[ImageRecord] = []
    observed: dict[str, int] = {}

    for class_dir, (label, code) in CLASSES.items():
        directory = base / class_dir
        if not directory.is_dir():
            raise NCTError(f"missing class directory {directory}")
        paths = sorted(
            p for p in directory.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        observed[class_dir] = len(paths)
        for path in paths:
            # Namespaced so a key is unique across both distributed sets even if
            # the two archives ever reuse a stem.
            records.append(
                ImageRecord(
                    key=f"{set_name}:{path.stem}",
                    path=path,
                    label=label,
                    label_code=code,
                    class_dir=class_dir,
                )
            )

    if strict:
        # A mismatch fails the stage (data-pipeline spec, "Counts verified against
        # the archive"). This used to print a NOTE and carry on, while the docs
        # described it as a hard stop; the guard that actually stopped the Day-1
        # run before GPU time was scripts/nct_count_archive.py.
        expected = EXPECTED.get(set_name, {})
        mismatched = {
            class_dir: (observed.get(class_dir, 0), count)
            for class_dir, count in expected.items()
            if observed.get(class_dir, 0) != count
        }
        if mismatched:
            detail = ", ".join(
                f"{c}: found {found}, expected {want}"
                for c, (found, want) in sorted(mismatched.items())
            )
            raise NCTError(
                f"{set_name} does not match its recorded counts ({detail}). "
                "Counts in EXPECTED are read from the archive itself; re-count with "
                "scripts/nct_count_archive.py, or pass strict=False to ingest anyway."
            )

    duplicates = [k for k, n in Counter(r.key for r in records).items() if n > 1]
    if duplicates:
        raise NCTError(f"duplicate image keys in {set_name}: {duplicates[:5]}")

    records.sort()
    return records


def ingest(root: Path | None = None, strict: bool = True) -> NCTWorkingSet:
    root = Path(root or DEFAULT_ROOT)
    return NCTWorkingSet(
        train_pool=ingest_set(root, TRAIN_SET, strict=strict),
        test=ingest_set(root, TEST_SET, strict=strict),
    )


# --- grouping -----------------------------------------------------------------


def assign_groups(records: list[ImageRecord]) -> dict[str, str]:
    """One group per image.

    Patient identity is not distributed, so no coarser grouping is recoverable.
    Making each image its own group keeps every downstream group-aware component
    working unchanged while being honest that it provides no clustering: the
    bootstrap then resamples images, and that limitation is recorded with the
    results rather than hidden.
    """
    return {r.key: f"image:{r.key}" for r in records}


# --- split --------------------------------------------------------------------


def build_split(
    working: NCTWorkingSet,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    seed: int = DEFAULT_SEED,
) -> SplitManifest:
    """Use the authors' patient-disjoint boundary; carve validation from train.

    The test split is fixed by the data distribution, which is the entire point
    of using this dataset. Only the train/validation boundary is ours, and it is
    stratified by class and seeded.
    """
    import random

    if not 0.0 < validation_fraction < 0.5:
        raise SplitError(f"validation_fraction must be in (0, 0.5), got {validation_fraction}")

    rng = random.Random(seed)
    by_label: dict[str, list[str]] = {}
    for record in working.train_pool:
        by_label.setdefault(record.label, []).append(record.key)

    train_keys: list[str] = []
    validation_keys: list[str] = []
    for label in sorted(by_label):
        pool = sorted(by_label[label])          # sort before shuffle: seed alone decides
        rng.shuffle(pool)
        cut = int(round(len(pool) * validation_fraction))
        validation_keys.extend(pool[:cut])
        train_keys.extend(pool[cut:])

    test_keys = [r.key for r in working.test]
    images = {
        "train": sorted(train_keys),
        "validation": sorted(validation_keys),
        "test": sorted(test_keys),
    }

    assignment = assign_groups(working.train_pool + working.test)
    groups = {name: sorted(assignment[k] for k in keys) for name, keys in images.items()}

    label_of = {r.key: r.label for r in working.train_pool + working.test}
    class_balance = {
        name: dict(Counter(label_of[k] for k in keys)) for name, keys in images.items()
    }

    all_records = sorted(working.train_pool + working.test, key=lambda r: r.key)
    manifest = SplitManifest(
        seed=seed,
        fractions={
            "train": round(1.0 - validation_fraction, 4),
            "validation": validation_fraction,
            "test": 0.0,   # fixed by the distribution, not by a fraction we chose
        },
        groups=groups,
        images=images,
        class_balance=class_balance,
        grouping_method="none:one-group-per-image (patient IDs not distributed)",
        working_set_hash=hash_json(
            [[r.key, r.label_code, assignment[r.key]] for r in all_records]
        ),
    )
    validate(manifest, working)
    return manifest


def validate(manifest: SplitManifest, working: NCTWorkingSet) -> None:
    """Checks appropriate to a distribution-fixed split.

    Deliberately *not* the LC25000 group validation: there are no prototype
    groups here, and asserting 450-550 of them would be meaningless.
    """
    for index, a in enumerate(SPLIT_NAMES):
        for b in SPLIT_NAMES[index + 1:]:
            overlap = set(manifest.images[a]) & set(manifest.images[b])
            if overlap:
                raise SplitError(
                    f"image(s) in both {a!r} and {b!r}: {sorted(overlap)[:5]}"
                )

    test_keys = {r.key for r in working.test}
    train_side = set(manifest.images["train"]) | set(manifest.images["validation"])
    crossed = train_side & test_keys
    if crossed:
        raise SplitError(
            f"{len(crossed)} test-set image(s) leaked into train/validation, e.g. "
            f"{sorted(crossed)[:5]}. The patient-disjoint boundary must be preserved."
        )

    if set(manifest.images["test"]) != test_keys:
        raise SplitError(
            "the test split must be exactly CRC-VAL-HE-7K; using anything else "
            "discards the patient-level holdout this dataset was chosen for"
        )

    assigned = [k for keys in manifest.images.values() for k in keys]
    expected = {r.key for r in working.train_pool + working.test}
    if set(assigned) != expected or len(assigned) != len(expected):
        raise SplitError("split does not cover the working set exactly")

    for name, counts in manifest.class_balance.items():
        if not counts:
            raise SplitError(f"split {name!r} is empty")


# --- runner -------------------------------------------------------------------


def run(
    root: Path | None = None,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    seed: int = DEFAULT_SEED,
    output_dir: Path | None = None,
) -> tuple[SplitManifest, NCTWorkingSet]:
    project = repo_root()
    root = Path(root or project / DEFAULT_ROOT)
    output_dir = Path(output_dir or project / "artifacts" / "nct")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] preparing {root}")
    ensure_extracted(root)

    print("[2/3] ingesting TUM vs NORM")
    working = ingest(root)
    counts = working.counts()
    print(f"      {TRAIN_SET}: {sum(counts[TRAIN_SET].values())} images {counts[TRAIN_SET]}")
    print(f"      {TEST_SET}:  {sum(counts[TEST_SET].values())} images {counts[TEST_SET]}")

    print("[3/3] building the split (test fixed by the distribution)")
    split = build_split(working, validation_fraction=validation_fraction, seed=seed)
    split_path = output_dir / "split.json"
    split_hash = split.save(split_path)

    print(f"      images {split.image_counts()}")
    for name, counts_ in split.class_balance.items():
        total = sum(counts_.values())
        tumour = counts_.get("colon_adenocarcinoma_epithelium", 0)
        print(f"      {name:<11} n={total:<6} TUM={tumour / total:.1%}")
    print(f"      split manifest {split_path} ({split_hash[:12]})")

    manifest = Manifest(default_manifest_path(project), root=project)
    manifest.record_entry(
        "nct_crc_working_set",
        {
            "dataset": "NCT-CRC-HE-100K / CRC-VAL-HE-7K",
            "doi": "10.5281/zenodo.1214456",
            "license": "CC-BY-4.0",
            "classes": {k: v[0] for k, v in CLASSES.items()},
            "counts": counts,
            "split": {
                "seed": seed,
                "image_counts": split.image_counts(),
                "class_balance": split.class_balance,
                "content_hash": split_hash,
                "working_set_hash": split.working_set_hash,
            },
            "grouping": "none; one group per image (patient IDs not distributed)",
            "holdout": (
                "CRC-VAL-HE-7K is N=50 patients with no overlap with the N=86 "
                "slides behind NCT-CRC-HE-100K, so the test boundary is a true "
                "patient-level holdout supplied by the authors"
            ),
            "interval_caveat": (
                "Patient identifiers are not distributed. Intervals resample "
                "images, not patients, and with 1,976 test images from 50 "
                "patients they are optimistically narrow."
            ),
            "class_imbalance_caveat": (
                "Both sides are ~62% TUM; a constant classifier scores ~0.625. "
                "Report balanced accuracy and ROC-AUC as primary."
            ),
        },
    )
    manifest.record_artifact(
        "nct_split_manifest", split_path, stage=STAGE, stage_version=STAGE_VERSION, seed=seed
    )
    manifest.save()
    print(f"      provenance recorded in {manifest.path}")
    return split, working


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--validation-fraction", type=float, default=DEFAULT_VALIDATION_FRACTION)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        run(
            root=args.root,
            validation_fraction=args.validation_fraction,
            seed=args.seed,
            output_dir=args.output_dir,
        )
    except (NCTError, SplitError) as error:
        print(f"\nFAILED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
