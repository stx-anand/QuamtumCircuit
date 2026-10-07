"""Run the declared secondary arm on NCT-CRC: class-weighted loss.

Design decision D13. Configuration fixed before any test number was computed:

  class_weighted   = True                 inverse-frequency, normalised to mean 1
  selection_metric = "balanced_accuracy"  promoting on raw accuracy under 62/38
                                          would partly undo the weighting
  everything else  = unchanged from the pre-declared arm

Writes to its own output directory and its own manifest namespace, so the
pre-declared arm's artifacts are preserved for comparison rather than replaced.

    python scripts/nct_weighted_arm.py
"""

from __future__ import annotations

import sys

from qml_colon.manifest.store import repo_root
from qml_colon.training import pipeline

ARTIFACT_PREFIX = "nct_weighted_"
OUTPUT_SUBDIR = "training_weighted"


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    project = repo_root()
    artifacts = project / "artifacts" / "nct"
    output_dir = artifacts / OUTPUT_SUBDIR

    pre_declared = artifacts / "training" / "quantum_weights.npy"
    if not pre_declared.is_file():
        print(
            f"refusing to run: the pre-declared arm has not finished "
            f"({pre_declared} is missing). Its result is the baseline this arm "
            "is compared against.",
            file=sys.stderr,
        )
        return 1

    if (output_dir / "quantum_weights.npy").is_file() and "--force" not in argv:
        print(f"already complete: {output_dir}. Pass --force to re-run.")
        return 0

    print("=" * 70)
    print("  NCT-CRC SECONDARY ARM  --  class-weighted loss (D13)")
    print("=" * 70)
    print(f"  output        : {output_dir}")
    print(f"  manifest names: {ARTIFACT_PREFIX}*")
    print("  class_weighted   = True")
    print("  selection_metric = balanced_accuracy")
    print("  all other hyperparameters unchanged from the pre-declared arm")
    print("=" * 70)

    pipeline.run(
        output_dir=output_dir,
        features_dir=artifacts,
        split_path=artifacts / "split.json",
        artifact_prefix=ARTIFACT_PREFIX,
        class_weighted=True,
        selection_metric="balanced_accuracy",
        # Reproduces round 1's D13 arm, whose readout saw components 0-2 only.
        allow_incomplete_coverage=True,
    )
    print("\nsecondary arm complete. Evaluate with:")
    print(
        "  python -m qml_colon.analysis.nct_evaluate "
        f"--weights-path {output_dir / 'quantum_weights.npy'} "
        f"--output-path {artifacts / 'quantum_evaluation_weighted.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
