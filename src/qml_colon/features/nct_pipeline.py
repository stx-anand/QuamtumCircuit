"""Feature stage for the NCT-CRC external validation set.

Reuses `features.extract` and `features.reduce` **unchanged** — the same frozen
ResNet18, the same PCA to 8 components, the same MinMax scaling to `[0, pi]`.
Only the data layer differs, which is the point: if the representation pipeline
were altered for the second dataset, the comparison would not be like for like.

Emits into `artifacts/nct/` so the LC25000 artifacts are never overwritten.

    python -m qml_colon.features.nct_pipeline
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from qml_colon.data import nct_crc
from qml_colon.data.splitting import SplitError, SplitManifest
from qml_colon.features import extract, reduce
from qml_colon.manifest.store import Manifest, default_manifest_path, repo_root

STAGE = "features.nct_pipeline"
STAGE_VERSION = "1"


def run(
    root: Path | None = None,
    split_path: Path | None = None,
    output_dir: Path | None = None,
    batch_size: int = extract.DEFAULT_BATCH_SIZE,
    device: str | None = None,
    num_workers: int | None = None,
    seed: int = 0,
) -> reduce.ReductionResult:
    project = repo_root()
    root = Path(root or project / nct_crc.DEFAULT_ROOT)
    output_dir = Path(output_dir or project / "artifacts" / "nct")
    split_path = Path(split_path or output_dir / "split.json")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] ingesting TUM vs NORM from {root}")
    working = nct_crc.ingest(root)
    records = sorted(working.train_pool + working.test, key=lambda r: r.key)
    print(f"      {len(records)} images")

    if not split_path.is_file():
        raise SplitError(
            f"no split manifest at {split_path}; run qml_colon.data.nct_crc first"
        )
    split = SplitManifest.load(split_path)

    # Refuse a stale split before spending GPU time, exactly as the LC25000
    # pipeline does.
    assignment = nct_crc.assign_groups(records)
    from qml_colon.manifest.store import hash_json

    expected = hash_json([[r.key, r.label_code, assignment[r.key]] for r in records])
    if split.working_set_hash != expected:
        raise SplitError(
            f"stale split manifest at {split_path}: built for working set "
            f"{split.working_set_hash[:12]}... but the current set is "
            f"{expected[:12]}.... Re-run qml_colon.data.nct_crc."
        )
    print(f"      split verified: {split.image_counts()}")

    print("[2/4] extracting ResNet18 features")
    embeddings, keys, info = extract.extract_embedding_matrix(
        records, batch_size=batch_size, device=device, num_workers=num_workers
    )
    print(f"      {embeddings.shape} on {info['device']}")

    print("[3/4] reducing to 8 components and scaling to [0, pi]")
    split_of = {key: name for name, ks in split.images.items() for key in ks}
    result = reduce.reduce_and_scale(
        embeddings,
        keys,
        train_keys=set(split.images["train"]),   # fitted on train rows only
        split_of=split_of,
        seed=seed,
    )
    evidence = result.evidence()
    print(
        f"      explained variance {evidence['explained_variance_total']:.4f} "
        f"(fit on {result.n_fit_samples} train samples)"
    )
    print(
        f"      range [{evidence['observed_min']:.6f}, {evidence['observed_max']:.6f}]  "
        f"clipped {evidence['clipped_total']} {evidence['clipped_by_split']}"
    )

    print("[4/4] writing artifacts")
    label_of = {r.key: r.label_code for r in records}
    paths = {
        "features": output_dir / "quantum_features.npy",
        "labels": output_dir / "quantum_labels.npy",
        "groups": output_dir / "quantum_groups.npy",
        "keys": output_dir / "quantum_keys.npy",
    }
    np.save(paths["features"], result.features)
    np.save(paths["labels"], np.array([label_of[k] for k in result.keys], dtype=np.int8))
    np.save(
        paths["groups"],
        np.array([assignment[k] for k in result.keys], dtype=object),
        allow_pickle=True,
    )
    np.save(paths["keys"], np.array(result.keys, dtype=object), allow_pickle=True)

    manifest = Manifest(default_manifest_path(project), root=project)
    manifest.record_entry("nct_feature_extraction", info)
    manifest.record_entry("nct_feature_reduction", evidence)
    upstream = ["nct_split_manifest"] if "nct_split_manifest" in manifest.artifacts else []
    for name, path in paths.items():
        manifest.record_artifact(
            f"nct_quantum_{name}",
            path,
            stage=STAGE,
            stage_version=STAGE_VERSION,
            seed=seed,
            upstream=upstream,
            extra={"split_hash": split.content_hash()},
        )
    manifest.save()

    print(f"      features {result.features.shape} -> {paths['features']}")
    print(f"      provenance recorded in {manifest.path}")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--split-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=extract.DEFAULT_BATCH_SIZE)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    try:
        run(
            root=args.root,
            split_path=args.split_path,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
            device=args.device,
            num_workers=args.num_workers,
            seed=args.seed,
        )
    except (nct_crc.NCTError, SplitError, reduce.ReductionError) as error:
        print(f"\nFAILED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
