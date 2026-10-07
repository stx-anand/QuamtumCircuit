"""Ansatz and feature-map depth sweep (task 6.7, assumption A4).

Sweeps `ZZFeatureMap` and `RealAmplitudes` reps within the compute budget and
records the whole sweep, not just the winner -- the losing configurations are
evidence for the Methods section, and hiding them would turn a search into an
unreported degree of freedom.

Entanglement topology is **not** swept here: it was resolved to linear on
measured routing evidence (design D10). Only reps are open.

Cost scales with the weight count, since parameter-shift needs two evaluations
per weight: RealAmplitudes(8, reps=r) has 8(r+1) weights, so reps=3 costs twice
reps=1. Each configuration is scored on validation accuracy at equal sample
budget so the comparison is fair rather than favouring the cheapest.

    python -m qml_colon.training.tuning
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from qml_colon.manifest.store import Manifest, default_manifest_path, repo_root
from qml_colon.quantum.model import ModelConfig, build_model
from qml_colon.training.data import TrainingData
from qml_colon.training.loop import TrainConfig, train

STAGE = "training.tuning"
STAGE_VERSION = "1"

# Kept small: the sweep exists to rank configurations, not to train them to
# convergence. The winner is then trained properly in task 6.8.
DEFAULT_GRID = ((1, 1), (1, 2), (2, 1), (2, 2), (2, 3))
DEFAULT_EPOCHS = 3
DEFAULT_SAMPLES = 96
DEFAULT_SEED = 20260816


@dataclass
class SweepEntry:
    feature_map_reps: int
    ansatz_reps: int
    n_weights: int
    depth: int
    two_qubit_gates: int
    param_shift_evals: int
    best_validation_accuracy: float
    final_train_loss: float
    seconds: float

    def as_row(self) -> dict:
        return asdict(self)


def run(
    grid=DEFAULT_GRID,
    epochs: int = DEFAULT_EPOCHS,
    epoch_samples: int = DEFAULT_SAMPLES,
    seed: int = DEFAULT_SEED,
    output_path: Path | None = None,
) -> list[SweepEntry]:
    root = repo_root()
    data = TrainingData.load()

    print(f"sweep: {len(grid)} configurations, {epochs} epochs x {epoch_samples} samples")
    print("entanglement fixed to linear (design D10); only reps are swept\n")
    print(f"{'fm':>3} {'ans':>4} {'wts':>4} {'depth':>6} {'2q':>4} "
          f"{'evals':>6} {'val_acc':>8} {'loss':>8} {'sec':>7}")

    entries: list[SweepEntry] = []
    for fm_reps, ansatz_reps in grid:
        model_config = ModelConfig(feature_map_reps=fm_reps, ansatz_reps=ansatz_reps)
        model = build_model(model_config)

        started = time.perf_counter()
        result = train(
            data,
            model_config=model_config,
            config=TrainConfig(
                epochs=epochs,
                epoch_samples=epoch_samples,
                batch_size=32,
                seed=seed,
                budget_hours=2.0,
            ),
            progress=False,
        )
        elapsed = time.perf_counter() - started

        entry = SweepEntry(
            feature_map_reps=fm_reps,
            ansatz_reps=ansatz_reps,
            n_weights=model.num_weights,
            depth=model.metrics["depth"],
            two_qubit_gates=model.metrics["two_qubit_gates"],
            param_shift_evals=model.metrics["param_shift_evals_weights"],
            best_validation_accuracy=result.best_validation_accuracy,
            final_train_loss=result.history[-1].train_loss if result.history else float("nan"),
            seconds=elapsed,
        )
        entries.append(entry)
        print(
            f"{fm_reps:>3} {ansatz_reps:>4} {entry.n_weights:>4} {entry.depth:>6} "
            f"{entry.two_qubit_gates:>4} {entry.param_shift_evals:>6} "
            f"{entry.best_validation_accuracy:>8.4f} {entry.final_train_loss:>8.4f} "
            f"{elapsed:>7.1f}"
        )

    best = max(entries, key=lambda e: e.best_validation_accuracy)
    print(
        f"\nbest: feature_map_reps={best.feature_map_reps} "
        f"ansatz_reps={best.ansatz_reps} "
        f"(val {best.best_validation_accuracy:.4f}, {best.two_qubit_gates} two-qubit gates)"
    )
    print(
        "NOTE: scored at a small sample budget to rank configurations only. "
        "The winner is trained properly in task 6.8."
    )

    output_path = Path(output_path or root / "artifacts" / "analysis" / "reps_sweep.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "grid": [list(g) for g in grid],
        "epochs": epochs,
        "epoch_samples": epoch_samples,
        "seed": seed,
        "entanglement": "linear",
        "feature_map": ModelConfig().feature_map,
        "entries": [e.as_row() for e in entries],
        "best": best.as_row(),
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    manifest = Manifest(default_manifest_path(root), root=root)
    manifest.record_entry("reps_sweep", payload)
    manifest.record_artifact(
        "reps_sweep", output_path, stage=STAGE, stage_version=STAGE_VERSION, seed=seed
    )
    manifest.save()
    print(f"\nwritten to {output_path}")
    return entries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    run(
        epochs=args.epochs,
        epoch_samples=args.samples,
        seed=args.seed,
        output_path=args.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
