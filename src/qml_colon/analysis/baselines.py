"""Classical control arms.

Three classifiers on the **identical** 8-dimensional scaled features and the
**identical** prototype-group split the quantum model uses. Without matched
controls the quantum result has nothing to be measured against, and the
`evaluation` spec requires them in every comparison table -- including when they
win, which on this dataset is the expected outcome.

Input identity is asserted at run time against recorded hashes, not assumed: a
baseline trained on differently-scaled features would look like a modelling
result rather than the plumbing error it is.

    python -m qml_colon.analysis.baselines
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from qml_colon.analysis.metrics import MetricSet, evaluate, results_table, to_rows
from qml_colon.manifest.store import Manifest, default_manifest_path, hash_file, repo_root
from qml_colon.training.data import TrainingData

STAGE = "analysis.baselines"
STAGE_VERSION = "1"

DEFAULT_SEED = 20260816


class BaselineError(RuntimeError):
    """Raised when baseline inputs do not match the quantum model's inputs."""


def build_baselines(seed: int = DEFAULT_SEED) -> dict:
    """The three control arms.

    Deliberately conventional and lightly tuned: their job is to establish what
    the 8 PCA components support, not to win a competition.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC

    return {
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=seed),
        # decision_function, not probability=True: SVC(probability=True) is
        # deprecated in sklearn 1.9, and ROC-AUC only needs a ranking score.
        "svm_rbf": SVC(kernel="rbf", random_state=seed),
        "mlp": MLPClassifier(
            hidden_layer_sizes=(32, 16), max_iter=1000, random_state=seed
        ),
    }


def assert_matching_inputs(
    manifest: Manifest,
    features_path: Path,
    split_hash: str,
    artifact_prefix: str = "",
) -> dict:
    """Confirm the baselines consume the same artifacts as the quantum model.

    The `evaluation` spec requires each baseline to consume the same feature
    artifact hash and split manifest hash. Verified, not assumed.
    """
    features_name = f"{artifact_prefix}quantum_features"
    observed = hash_file(features_path)
    recorded = manifest.artifacts.get(features_name)
    if recorded is None:
        raise BaselineError(
            f"{features_name} is not in the manifest; run the feature pipeline first"
        )
    if recorded.sha256 != observed:
        raise BaselineError(
            f"feature artifact hash mismatch: manifest records {recorded.sha256[:12]}... "
            f"but {features_path.name} hashes to {observed[:12]}.... The baselines would "
            "be trained on different inputs from the quantum model."
        )

    recorded_split = (recorded.extra or {}).get("split_hash")
    if recorded_split and recorded_split != split_hash:
        raise BaselineError(
            f"split manifest hash mismatch: features were built against "
            f"{recorded_split[:12]}... but the current split is {split_hash[:12]}..."
        )

    return {"features_sha256": observed, "split_hash": split_hash}


def run(
    features_dir: Path | None = None,
    split_path: Path | None = None,
    seed: int = DEFAULT_SEED,
    n_boot: int = 2000,
    output_path: Path | None = None,
    artifact_prefix: str = "",
    manifest_path: Path | None = None,
) -> list[MetricSet]:
    root = repo_root()
    features_dir = Path(features_dir or root / "artifacts" / "features")
    split_path = Path(split_path or root / "artifacts" / "data" / "split.json")

    data = TrainingData.load(features_dir=features_dir, split_path=split_path)
    manifest = Manifest(manifest_path or default_manifest_path(root), root=root)
    weights_name = f"{artifact_prefix}quantum_weights"
    features_name = f"{artifact_prefix}quantum_features"

    provenance = assert_matching_inputs(
        manifest,
        features_dir / "quantum_features.npy",
        data.split.content_hash(),
        artifact_prefix=artifact_prefix,
    )
    print(f"inputs verified: features {provenance['features_sha256'][:12]}  "
          f"split {provenance['split_hash'][:12]}")

    train_x, train_y, _ = data.access("train")
    # The test split is sealed during training; evaluation is where it opens.
    test_x, test_y, test_groups = data.unsealed("test")
    print(f"train {len(train_x)}  test {len(test_x)} over "
          f"{len(np.unique(test_groups))} prototype groups\n")

    metric_sets: list[MetricSet] = []
    for name, model in build_baselines(seed).items():
        model.fit(train_x, train_y)
        predictions = model.predict(test_x)
        scores = (
            model.predict_proba(test_x)[:, 1]
            if hasattr(model, "predict_proba")
            else model.decision_function(test_x)
        )
        metric_sets.append(
            evaluate(
                arm=name,
                y_true=test_y,
                y_pred=predictions,
                groups=test_groups,
                scores=scores,
                n_boot=n_boot,
                seed=seed,
            )
        )
        print(f"  {name:<22} accuracy {metric_sets[-1].accuracy:.4f}")

    print()
    print(results_table(metric_sets))

    # The quantum arm joins this table once training has run (task 6.8). Its
    # absence is stated rather than silently omitted.
    if weights_name not in manifest.artifacts:
        print("\nNOTE: the quantum arm is absent -- the model has not been trained yet")
        print("      (task 6.8). This table is baselines only and is not the")
        print("      headline comparison the evaluation spec requires.")

    output_path = Path(output_path or root / "artifacts" / "analysis" / "baselines.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            {
                "provenance": provenance,
                "seed": seed,
                "n_bootstrap": n_boot,
                "quantum_arm_present": weights_name in manifest.artifacts,
                "arms": to_rows(metric_sets),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    manifest.record_entry(
        f"{artifact_prefix}classical_baselines",
        {
            "seed": seed,
            "n_bootstrap": n_boot,
            "arms": {m.arm: round(m.accuracy, 6) for m in metric_sets},
            "n_test_samples": metric_sets[0].n_samples if metric_sets else 0,
            "n_test_groups": metric_sets[0].n_groups if metric_sets else 0,
        },
    )
    manifest.record_artifact(
        f"{artifact_prefix}baseline_results",
        output_path,
        stage=STAGE,
        stage_version=STAGE_VERSION,
        seed=seed,
        upstream=[features_name] if features_name in manifest.artifacts else [],
    )
    manifest.save()
    print(f"\nwritten to {output_path}")
    return metric_sets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", type=Path, default=None)
    parser.add_argument("--split-path", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        run(
            features_dir=args.features_dir,
            split_path=args.split_path,
            seed=args.seed,
            n_boot=args.n_boot,
            output_path=args.output,
        )
    except BaselineError as error:
        print(f"\nFAILED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
