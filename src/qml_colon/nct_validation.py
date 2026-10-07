"""One-command driver for the NCT-CRC external validation arm.

Chains fetch -> ingest -> features -> gate -> (quantum training), and treats the
Day-1 gate as a hard stop rather than a suggestion: if the classical arms cannot
clear the pre-declared threshold on the patient-disjoint holdout, this exits
without training the quantum model.

Each stage is skipped when its output already exists, so the command is safe to
re-run after an interruption.

    python -m qml_colon.nct_validation              # stop at the gate
    python -m qml_colon.nct_validation --train      # continue if the gate passes
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from qml_colon.analysis import nct_gate
from qml_colon.data import fetch, nct_crc
from qml_colon.features import nct_pipeline

STAGE = "nct_validation"

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_GATE_STOPPED = 2


def banner(text: str) -> None:
    print()
    print("=" * 70)
    print(f"  {text}")
    print("=" * 70)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=None, help="archive directory")
    parser.add_argument(
        "--artifacts", type=Path, default=None, help="output directory"
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="train the quantum arm if the gate passes",
    )
    parser.add_argument(
        "--skip-fetch",
        action="store_true",
        help="assume the archives are already present",
    )
    parser.add_argument("--segments", type=int, default=fetch.DEFAULT_SEGMENTS)
    parser.add_argument("--seed", type=int, default=nct_crc.DEFAULT_SEED)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args(argv)

    from qml_colon.manifest.store import repo_root

    project = repo_root()
    root = Path(args.root or project / nct_crc.DEFAULT_ROOT)
    artifacts = Path(args.artifacts or project / "artifacts" / "nct")

    try:
        if not args.skip_fetch:
            banner("STAGE 1/4  fetch")
            for name in fetch.CHECKSUMS:
                fetch.download(name, root=root, segments=args.segments)

        banner("STAGE 2/4  ingest and split")
        if (artifacts / "split.json").is_file():
            print(f"split already present at {artifacts / 'split.json'} -- reusing")
        else:
            nct_crc.run(root=root, output_dir=artifacts, seed=args.seed)

        banner("STAGE 3/4  features")
        if (artifacts / "quantum_features.npy").is_file():
            print("features already present -- reusing")
        else:
            nct_pipeline.run(root=root, output_dir=artifacts)

        banner("STAGE 4/4  Day-1 gate")
        decision = nct_gate.run(features_dir=artifacts)

        if not decision["passed"]:
            print(
                "Stopping here by the pre-declared rule. The quantum arm is NOT\n"
                "trained on this dataset; write the result up as a negative\n"
                f"external-validation finding (see {artifacts / 'gate.json'})."
            )
            return EXIT_GATE_STOPPED

        if not args.train:
            print(
                "Gate passed. Re-run with --train to train the quantum arm, or run\n"
                "  python -m qml_colon.training.pipeline "
                f"--features-dir {artifacts} --artifact-prefix nct_"
            )
            return EXIT_OK

        banner("STAGE 5  quantum arm")
        from qml_colon.training import pipeline as training_pipeline

        training_pipeline.run(
            epochs=args.epochs,
            output_dir=artifacts / "training",
            features_dir=artifacts,
            split_path=artifacts / "split.json",
            artifact_prefix=nct_gate.ARTIFACT_PREFIX,
            # Reproduces round 1, whose readout saw components 0-2 only.
            allow_incomplete_coverage=True,
        )
        print("\nQuantum arm trained. Re-run the gate's baselines table to compare.")
        return EXIT_OK

    except (
        fetch.FetchError,
        nct_crc.NCTError,
        nct_gate.GateError,
    ) as error:
        print(f"\nFAILED: {error}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
