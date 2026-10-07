"""Run the feature stage: extract -> reduce -> scale -> emit.

Consumes the frozen split and refuses to run against a stale one. Emits
`quantum_features.npy`, `quantum_labels.npy`, and `quantum_groups.npy` — the
group array travels with the features so every downstream statistic can
resample prototypes rather than images (design D7).

    python -m qml_colon.features.pipeline
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

from qml_colon.data import grouping, ingest, splitting
from qml_colon.features import extract, reduce
from qml_colon.manifest.store import Manifest, default_manifest_path, repo_root

STAGE = "features.pipeline"
STAGE_VERSION = "1"


def run(
    dataset_path: Path | None = None,
    split_path: Path | None = None,
    output_dir: Path | None = None,
    groups_csv: Path | None = None,
    batch_size: int = extract.DEFAULT_BATCH_SIZE,
    device: str | None = None,
    num_workers: int | None = None,
    seed: int = 0,
) -> reduce.ReductionResult:
    root = repo_root()
    output_dir = Path(output_dir) if output_dir else root / "artifacts" / "features"
    split_path = Path(split_path) if split_path else root / "artifacts" / "data" / "split.json"
    output_dir.mkdir(parents=True, exist_ok=True)

    path = Path(dataset_path) if dataset_path else ingest.default_dataset_path()
    if path is None:
        raise ingest.IngestError("LC25000 not found; see qml_colon.data.pipeline for setup")

    print(f"[1/5] ingesting from {path}")
    records = ingest.ingest(path)
    print(f"      {len(records)} images")

    print("[2/5] recovering prototype groups")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        group_result = grouping.recover_groups(records, csv_path=groups_csv)
    print(f"      {group_result.group_count} groups via {group_result.method}")

    # Refuse a stale split before spending minutes on the GPU.
    expected = splitting.working_set_hash(records, group_result.assignment)
    split = splitting.require_split(split_path, expected)
    print(f"      split verified: {split.image_counts()}")

    print("[3/5] extracting ResNet18 features")
    embeddings, keys, info = extract.extract_embedding_matrix(
        records, batch_size=batch_size, device=device, num_workers=num_workers
    )
    print(f"      {embeddings.shape} on {info['device']} ({info['device_note']})")

    print("[4/5] reducing to 8 components and scaling to [0, pi]")
    split_of = {key: name for name, ks in split.images.items() for key in ks}
    result = reduce.reduce_and_scale(
        embeddings,
        keys,
        train_keys=set(split.images["train"]),
        split_of=split_of,
        seed=seed,
    )
    evidence = result.evidence()
    print(
        f"      explained variance {evidence['explained_variance_total']:.4f} "
        f"over {reduce.N_COMPONENTS} components (fit on {result.n_fit_samples} train samples)"
    )
    print(
        f"      range [{evidence['observed_min']:.6f}, {evidence['observed_max']:.6f}]  "
        f"clipped {evidence['clipped_total']} value(s) {evidence['clipped_by_split']}"
    )

    print("[5/5] writing artifacts")
    label_of = {r.key: r.label_code for r in records}
    features_path = output_dir / "quantum_features.npy"
    labels_path = output_dir / "quantum_labels.npy"
    groups_path = output_dir / "quantum_groups.npy"
    keys_path = output_dir / "quantum_keys.npy"

    np.save(features_path, result.features)
    np.save(labels_path, np.array([label_of[k] for k in result.keys], dtype=np.int8))
    np.save(
        groups_path,
        np.array([group_result.assignment[k] for k in result.keys], dtype=object),
        allow_pickle=True,
    )
    np.save(keys_path, np.array(result.keys, dtype=object), allow_pickle=True)

    manifest = Manifest(default_manifest_path(root), root=root)
    manifest.record_entry("feature_extraction", info)
    manifest.record_entry("feature_reduction", evidence)
    upstream = ["split_manifest"] if "split_manifest" in manifest.artifacts else []
    for artifact_id, artifact_path in (
        ("quantum_features", features_path),
        ("quantum_labels", labels_path),
        ("quantum_groups", groups_path),
        ("quantum_keys", keys_path),
    ):
        manifest.record_artifact(
            artifact_id,
            artifact_path,
            stage=STAGE,
            stage_version=STAGE_VERSION,
            seed=seed,
            upstream=upstream,
            extra={"split_hash": split.content_hash()},
        )
    manifest.save()

    print(f"      features {result.features.shape} -> {features_path}")
    print(f"      provenance recorded in {manifest.path}")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, default=None)
    parser.add_argument("--split-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--groups-csv", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=extract.DEFAULT_BATCH_SIZE)
    parser.add_argument("--device", default=None, help="cuda | cpu (default: auto)")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    try:
        run(
            dataset_path=args.dataset_path,
            split_path=args.split_path,
            output_dir=args.output_dir,
            groups_csv=args.groups_csv,
            batch_size=args.batch_size,
            device=args.device,
            num_workers=args.num_workers,
            seed=args.seed,
        )
    except (
        ingest.IngestError,
        grouping.GroupingError,
        splitting.SplitError,
        reduce.ReductionError,
    ) as error:
        print(f"\nFAILED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
