"""Run the data foundation: ingest -> recover groups -> freeze the split.

This is the stage the whole study is keyed to. Once the split manifest exists it
is immutable, and every downstream artifact records its hash, so an accidental
re-split shows up as a refusal rather than as quietly shifted numbers.

    python -m qml_colon.data.pipeline
    python -m qml_colon.data.pipeline --seed 20260816 --dataset-path ...
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

from qml_colon.data import grouping, ingest, splitting
from qml_colon.manifest.store import Manifest, default_manifest_path, repo_root

STAGE = "data.pipeline"
STAGE_VERSION = "1"

DEFAULT_SEED = 20260816


def run(
    dataset_path: Path | None = None,
    seed: int = DEFAULT_SEED,
    groups_csv: Path | None = None,
    output_dir: Path | None = None,
    manifest_path: Path | None = None,
    allow_fallback: bool = True,
) -> tuple[splitting.SplitManifest, grouping.GroupingResult]:
    root = repo_root()
    output_dir = Path(output_dir) if output_dir else root / "artifacts" / "data"
    output_dir.mkdir(parents=True, exist_ok=True)

    path = Path(dataset_path) if dataset_path else ingest.default_dataset_path()
    if path is None:
        raise ingest.IngestError(
            "LC25000 not found. Download it with:\n"
            "  import kagglehub; kagglehub.dataset_download('javaidahmadwani/lc25000')\n"
            "then set LC25000_PATH or pass --dataset-path."
        )

    print(f"[1/3] ingesting from {path}")
    records = ingest.ingest(path)
    counts = ingest.class_counts(records)
    print(f"      {len(records)} images  {counts}")

    print("[2/3] recovering prototype groups")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = grouping.recover_groups(
            records, csv_path=groups_csv, allow_fallback=allow_fallback
        )
    print(
        f"      {result.group_count} groups via {result.method}  "
        f"(size min={result.size_min} max={result.size_max} mean={result.size_mean:.2f})"
    )
    for warning in caught:
        print(f"      WARNING: {warning.message}")

    print("[3/3] building the frozen split")
    split = splitting.build_split(
        records, result.assignment, seed=seed, grouping_method=result.method
    )
    split_path = output_dir / "split.json"
    split_hash = split.save(split_path)
    print(f"      groups {split.group_counts()}")
    print(f"      images {split.image_counts()}")
    print(f"      split manifest {split_path} ({split_hash[:12]})")

    manifest = Manifest(manifest_path or default_manifest_path(root), root=root)
    manifest.record_entry("dataset_path", str(path))
    manifest.record_entry("working_set", {"count": len(records), "class_counts": counts})
    manifest.record_entry("grouping", result.evidence())
    manifest.record_entry(
        "split",
        {
            "seed": seed,
            "fractions": split.fractions,
            "group_counts": split.group_counts(),
            "image_counts": split.image_counts(),
            "class_balance": split.class_balance,
            "content_hash": split_hash,
            "working_set_hash": split.working_set_hash,
        },
    )
    manifest.record_artifact(
        "split_manifest",
        split_path,
        stage=STAGE,
        stage_version=STAGE_VERSION,
        seed=seed,
        extra={"grouping_method": result.method},
    )
    manifest.save()
    print(f"      provenance recorded in {manifest.path}")

    return split, result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, default=None)
    parser.add_argument("--groups-csv", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="fail instead of falling back to embedding clustering",
    )
    args = parser.parse_args(argv)

    try:
        run(
            dataset_path=args.dataset_path,
            seed=args.seed,
            groups_csv=args.groups_csv,
            output_dir=args.output_dir,
            allow_fallback=not args.no_fallback,
        )
    except (ingest.IngestError, grouping.GroupingError, splitting.SplitError) as error:
        print(f"\nFAILED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
