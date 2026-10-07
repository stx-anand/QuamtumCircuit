"""Full training run: train to completion and record the zero-noise baseline.

Task 6.8. Trains the quantum weights against the exact statevector estimator and
persists the best-validation weights as a provenance-tracked artifact, together
with the validation accuracy that becomes the *ideal* arm every hardware
comparison is measured against (design D5).

The test split is never read here. It opens only in the evaluation stage.

    python -m qml_colon.training.pipeline
    python -m qml_colon.training.pipeline --epochs 20 --epoch-samples 2000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from qml_colon.manifest.store import Manifest, default_manifest_path, repo_root
from qml_colon.quantum import coverage as coverage_module
from qml_colon.quantum.model import ModelConfig
from qml_colon.quantum.provenance import config_to_dict, write_sidecar
from qml_colon.training.data import TrainingData
from qml_colon.training.loop import BudgetExceeded, TrainConfig, train

STAGE = "training.pipeline"
STAGE_VERSION = "1"


def best_config_from_sweep(path: Path | None = None) -> ModelConfig | None:
    """Adopt the reps the recorded sweep selected (task 6.7)."""
    path = Path(path or repo_root() / "artifacts" / "analysis" / "reps_sweep.json")
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    best = payload.get("best")
    if not best:
        return None
    # A sweep run under a different encoding cannot rank reps for this one.
    recorded = payload.get("feature_map")
    if recorded is not None and recorded != ModelConfig().feature_map:
        print(
            f"  ignoring reps sweep: it was run under feature_map={recorded!r}, "
            f"current default is {ModelConfig().feature_map!r}"
        )
        return None
    return ModelConfig(
        feature_map_reps=int(best["feature_map_reps"]),
        ansatz_reps=int(best["ansatz_reps"]),
    )


def run(
    epochs: int | None = None,
    epoch_samples: int | None = None,
    learning_rate: float | None = None,
    batch_size: int | None = None,
    budget_hours: float | None = None,
    seed: int | None = None,
    model_config: ModelConfig | None = None,
    output_dir: Path | None = None,
    features_dir: Path | None = None,
    split_path: Path | None = None,
    artifact_prefix: str = "",
    class_weighted: bool | None = None,
    selection_metric: str | None = None,
    allow_incomplete_coverage: bool = False,
    resume: bool = False,
) -> dict:
    root = repo_root()
    output_dir = Path(output_dir or root / "artifacts" / "training")
    output_dir.mkdir(parents=True, exist_ok=True)
    features_name = f"{artifact_prefix}quantum_features"

    model_config = model_config or best_config_from_sweep() or ModelConfig()

    defaults = TrainConfig()
    config = TrainConfig(
        epochs=epochs if epochs is not None else defaults.epochs,
        epoch_samples=(
            epoch_samples if epoch_samples is not None else defaults.epoch_samples
        ),
        batch_size=batch_size if batch_size is not None else defaults.batch_size,
        learning_rate=(
            learning_rate if learning_rate is not None else defaults.learning_rate
        ),
        budget_hours=budget_hours if budget_hours is not None else defaults.budget_hours,
        seed=seed if seed is not None else defaults.seed,
        class_weighted=(
            class_weighted if class_weighted is not None else defaults.class_weighted
        ),
        selection_metric=(
            selection_metric
            if selection_metric is not None
            else defaults.selection_metric
        ),
    )

    # Readout coverage before anything is spent (design R10). Round 1's readout
    # could see 3 of its 8 inputs and nothing reported it; this refuses that
    # unless it is being reproduced on purpose, and records the analysis either
    # way.
    coverage = coverage_module.analyse(model_config)
    coverage_record = {**coverage.describe(), "allowed_incomplete": allow_incomplete_coverage}
    manifest = Manifest(default_manifest_path(root), root=root)
    manifest.record_entry(f"{artifact_prefix}readout_coverage", coverage_record)
    manifest.save()
    coverage_module.require_complete(coverage, allow_incomplete_coverage)

    data = TrainingData.load(features_dir=features_dir, split_path=split_path)
    print(
        f"model : feature_map_reps={model_config.feature_map_reps} "
        f"ansatz_reps={model_config.ansatz_reps} "
        f"entanglement={model_config.entanglement} "
        f"readout=Z{model_config.observable_qubit}"
    )
    print(
        f"cover : features {list(coverage.features_seen)} of {coverage.n_features}, "
        f"{len(coverage.live_weights)}/{coverage.n_weights} weights live, "
        f"{len(coverage.live_two_qubit)}/{coverage.n_two_qubit} two-qubit gates live"
        + ("" if coverage.complete else "  [INCOMPLETE -- permitted for reproduction]")
    )
    print(
        f"train : {config.epochs} epochs x {config.epoch_samples} samples "
        f"(batch {config.batch_size}, lr {config.learning_rate}, seed {config.seed})"
    )
    print(f"data  : train {data.size('train')}  validation {data.size('validation')}\n")

    result = train(
        data,
        model_config=model_config,
        config=config,
        checkpoint_path=output_dir / "checkpoint.pt",
        metrics_path=output_dir / "metrics.json",
        manifest_path=default_manifest_path(root),
        artifact_prefix=artifact_prefix,
        resume=resume,
        progress=True,
    )

    weights_path = output_dir / "quantum_weights.npy"
    np.save(weights_path, np.array(result.best_weights, dtype=np.float64))
    # The circuit these angles belong to, next to them (weights-provenance).
    config_path = write_sidecar(
        weights_path, model_config, extra={"readout_coverage": coverage_record}
    )

    summary = {
        **result.summary(),
        "model": model_config.describe(),
        "model_config": config_to_dict(model_config),
        "readout_coverage": coverage_record,
        "train_config": config.describe(),
        "validation_accuracy_ideal": result.best_validation_accuracy,
        "test_reads_during_training": data.reads_of("test"),
    }

    manifest = Manifest(default_manifest_path(root), root=root)
    manifest.record_entry(f"{artifact_prefix}training_run", summary)
    upstream = [features_name] if features_name in manifest.artifacts else []
    manifest.record_artifact(
        f"{artifact_prefix}quantum_weights",
        weights_path,
        stage=STAGE,
        stage_version=STAGE_VERSION,
        seed=config.seed,
        upstream=upstream,
        extra={
            "best_epoch": result.best_epoch,
            "validation_accuracy": result.best_validation_accuracy,
            "selection_metric": config.selection_metric,
            "model_config": config_to_dict(model_config),
        },
    )
    manifest.record_artifact(
        f"{artifact_prefix}quantum_weights_config",
        config_path,
        stage=STAGE,
        stage_version=STAGE_VERSION,
        seed=config.seed,
        upstream=[f"{artifact_prefix}quantum_weights"],
    )
    manifest.record_artifact(
        f"{artifact_prefix}training_metrics",
        output_dir / "metrics.json",
        stage=STAGE,
        stage_version=STAGE_VERSION,
        seed=config.seed,
        upstream=[f"{artifact_prefix}quantum_weights"],
    )
    checkpoint = output_dir / "checkpoint.pt"
    if checkpoint.is_file():
        manifest.record_artifact(
            f"{artifact_prefix}training_checkpoint",
            checkpoint,
            stage=STAGE,
            stage_version=STAGE_VERSION,
            seed=config.seed,
            upstream=[f"{artifact_prefix}quantum_weights"],
            extra={"resumable": True, "best_epoch": result.best_epoch},
        )
    manifest.save()

    print(f"\nbest epoch          : {result.best_epoch}")
    print(f"validation accuracy : {result.best_validation_accuracy:.4f}  (ideal, zero-noise)")
    print(f"stop reason         : {result.stop_reason}")
    print(f"test reads          : {data.reads_of('test')}")
    print(f"weights             : {weights_path}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--epoch-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--budget-hours", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--allow-incomplete-coverage",
        action="store_true",
        help="permit a readout that cannot see every input (reproducing round 1)",
    )
    args = parser.parse_args(argv)

    try:
        run(
            epochs=args.epochs,
            epoch_samples=args.epoch_samples,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            budget_hours=args.budget_hours,
            seed=args.seed,
            output_dir=args.output_dir,
            allow_incomplete_coverage=args.allow_incomplete_coverage,
        )
    except coverage_module.CoverageError as error:
        print(f"\nREFUSED: {error}", file=sys.stderr)
        return 1
    except BudgetExceeded as error:
        print(f"\nHALTED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
