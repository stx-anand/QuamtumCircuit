"""Hybrid training loop.

The quantum layer is bound into a PyTorch graph via TorchConnector, so a single
backward call updates the quantum weights.

Measured cost on this machine (linear entanglement, 24 weights): forward
~2.6 ms/sample, backward ~146 ms/sample, flat from batch 32 to 256. Backward is
48 parameter-shift evaluations at roughly the forward price, so **wider batches
buy nothing** -- batching is already saturated inside the primitive. The only
levers are fewer samples per epoch and fewer parameters. Batch size is therefore
a memory/convenience choice, not a speed one.

At 146 ms/sample: 2,000 samples x 20 epochs is about 1.6 hours.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from qml_colon.manifest.store import Manifest, default_manifest_path, repo_root
from qml_colon.quantum.model import ModelConfig, build_model, build_qnn
from qml_colon.training.data import TrainingData, subsample

if TYPE_CHECKING:  # torch is imported lazily inside the functions that need it
    import torch

STAGE = "training.loop"
STAGE_VERSION = "1"

DEFAULT_EPOCHS = 20
DEFAULT_EPOCH_SAMPLES = 2000  # design D3
DEFAULT_BATCH_SIZE = 32  # saturated; larger buys nothing
# 0.05 was too small to move a bounded expectation value in a practical number
# of steps: a diagnostic at lr=0.05 left the output near the origin (MSE ~1.0
# against +/-1 targets), while lr=0.3 drove loss 1.18 -> 0.72 in 40 steps on 32
# samples. 0.2 keeps that progress without the oscillation seen at 0.3.
DEFAULT_LEARNING_RATE = 0.2
DEFAULT_BUDGET_HOURS = 12.0

# Steps timed before projecting total runtime. Enough to average out warm-up
# without spending a meaningful slice of the budget discovering the budget.
PROJECTION_WINDOW_STEPS = 3

# Design D2: CPU is the default simulator path. The GPU path is refused
# unless a recorded benchmark shows it beating CPU on this circuit and batch
# shape -- at 8 qubits (a 256-amplitude state) it is expected to lose.
SIMULATOR_BACKEND = "cpu:StatevectorEstimator"

STOP_CONVERGED = "completed_all_epochs"
STOP_BUDGET = "wall_clock_budget_exhausted"
STOP_PROJECTION = "halted_before_training_projection_exceeded_budget"


class BudgetExceeded(RuntimeError):
    """Raised before training when the projected runtime exceeds the budget."""


@dataclass
class TrainConfig:
    epochs: int = DEFAULT_EPOCHS
    epoch_samples: int = DEFAULT_EPOCH_SAMPLES
    batch_size: int = DEFAULT_BATCH_SIZE
    learning_rate: float = DEFAULT_LEARNING_RATE
    budget_hours: float = DEFAULT_BUDGET_HOURS
    seed: int = 20260816
    # Design D3: nothing upstream is trainable (ResNet18 frozen, PCA/scaler are
    # fitted transforms), so input gradients would be computed and discarded at
    # ~25% of the evaluation cost. The model still supports them; this is a
    # training-config choice, not a capability removal.
    input_gradients: bool = False
    # The pre-flight projection (5.8) and the mid-run budget stop (5.9) are
    # separate guarantees. Disabling the projection exercises the second in
    # isolation; production runs leave it on.
    enforce_projection: bool = True
    # Per-class loss weights, inverse to class frequency in the training split.
    # Default OFF: LC25000 is within 2.6 pp of balanced, so weighting there
    # would change a published result for no reason. NCT-CRC is 62.5/37.5, where
    # unweighted MSE against targets in {-1, +1} has its constant-predictor
    # optimum at +0.25 rather than 0 -- it pulls every output toward the
    # majority class before any feature is considered.
    class_weighted: bool = False
    # Which validation metric promotes a checkpoint. "accuracy" is the
    # pre-declared LC25000 choice and remains the default. On an imbalanced
    # split raw accuracy rewards majority-class prediction, so a run that
    # weights its loss for imbalance should select on the same footing --
    # otherwise selection quietly undoes what the weighting corrected.
    selection_metric: str = "accuracy"

    def describe(self) -> dict:
        return asdict(self)


@dataclass
class EpochMetrics:
    epoch: int
    train_loss: float
    train_accuracy: float
    validation_accuracy: float
    seconds: float
    # Recorded every epoch regardless of which metric promotes. Balanced
    # accuracy and AUC cost nothing here -- the validation outputs are already
    # computed -- and AUC is the only one of the three that is independent of
    # both the decision threshold and the class balance.
    validation_balanced_accuracy: float = 0.0
    validation_roc_auc: float = 0.0

    def as_row(self) -> dict:
        return asdict(self)


@dataclass
class TrainResult:
    history: list[EpochMetrics] = field(default_factory=list)
    best_epoch: int = -1
    best_validation_accuracy: float = -1.0
    best_weights: list[float] = field(default_factory=list)
    stop_reason: str = STOP_CONVERGED
    seconds: float = 0.0
    projected_seconds: float | None = None

    def summary(self) -> dict:
        return {
            "epochs_run": len(self.history),
            "best_epoch": self.best_epoch,
            "best_validation_accuracy": self.best_validation_accuracy,
            "stop_reason": self.stop_reason,
            "seconds": round(self.seconds, 2),
            "projected_seconds": (
                round(self.projected_seconds, 2) if self.projected_seconds else None
            ),
        }


def seed_everything(seed: int) -> dict:
    """Seed every stochastic source and return what was set, for the manifest."""
    import random

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return {
        "python_random": seed,
        "numpy": seed,
        "torch": seed,
        "data_order": seed,
        "weight_init": seed,
    }


def _rng_state() -> dict:
    import random

    import torch

    return {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }


def _restore_rng(state: dict) -> None:
    import random

    import torch

    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def save_checkpoint(path: Path, layer, optimizer, epoch: int, result: TrainResult) -> None:
    """Persist everything needed to resume exactly (spec: checkpoint per epoch)."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state": layer.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "rng_state": _rng_state(),
            "history": [m.as_row() for m in result.history],
            "best_epoch": result.best_epoch,
            "best_validation_accuracy": result.best_validation_accuracy,
            "best_weights": result.best_weights,
            "stage_version": STAGE_VERSION,
        },
        path,
    )


def load_checkpoint(path: Path, layer, optimizer) -> tuple[int, TrainResult]:
    import torch

    payload = torch.load(path, weights_only=False)
    layer.load_state_dict(payload["model_state"])
    optimizer.load_state_dict(payload["optimizer_state"])
    _restore_rng(payload["rng_state"])

    result = TrainResult(
        history=[EpochMetrics(**row) for row in payload["history"]],
        best_epoch=payload["best_epoch"],
        best_validation_accuracy=payload["best_validation_accuracy"],
        best_weights=list(payload["best_weights"]),
    )
    return payload["epoch"], result


def class_weights_for(labels: np.ndarray) -> torch.Tensor:
    """Inverse-frequency weights, normalised to mean 1.

    Normalising keeps the loss scale -- and therefore the effective learning
    rate -- comparable with an unweighted run, so a weighted arm is not also
    secretly a different-learning-rate arm.

    With targets in {-1, +1}, unweighted MSE drives a constant predictor to
    `2p - 1` for majority fraction `p`; these weights move that optimum to 0,
    which is where the decision threshold sits.
    """
    import torch

    counts = np.bincount(np.asarray(labels, dtype=int), minlength=2)
    if counts.min() == 0:
        raise ValueError(
            "class_weighted requires both classes in the training split; "
            f"counts are {counts.tolist()}"
        )
    raw = counts.sum() / (2.0 * counts)
    return torch.tensor(raw / raw.mean(), dtype=torch.float64)


def _accuracy(outputs: np.ndarray, labels: np.ndarray, threshold: float) -> float:
    predicted = (np.asarray(outputs).reshape(-1) > threshold).astype(np.int8)
    return float((predicted == np.asarray(labels).reshape(-1)).mean())


def _balanced_accuracy(
    outputs: np.ndarray, labels: np.ndarray, threshold: float
) -> float:
    """Mean per-class recall. Scores a constant predictor at 0.5."""
    predicted = (np.asarray(outputs).reshape(-1) > threshold).astype(np.int8)
    truth = np.asarray(labels).reshape(-1)
    recalls = [
        float((predicted[truth == cls] == cls).mean())
        for cls in (0, 1)
        if (truth == cls).any()
    ]
    return float(np.mean(recalls)) if recalls else 0.0


def _roc_auc(outputs: np.ndarray, labels: np.ndarray) -> float:
    """Threshold-free ranking quality. 0.0 when only one class is present."""
    truth = np.asarray(labels).reshape(-1)
    if len(np.unique(truth)) < 2:
        return 0.0
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(truth, np.asarray(outputs).reshape(-1)))


def train(
    data: TrainingData,
    model_config: ModelConfig | None = None,
    config: TrainConfig | None = None,
    checkpoint_path: Path | None = None,
    resume: bool = False,
    metrics_path: Path | None = None,
    manifest_path: Path | None = None,
    artifact_prefix: str = "",
    progress: bool = True,
) -> TrainResult:
    """Train the quantum weights, honouring the wall-clock budget."""
    import torch
    from qiskit_machine_learning.connectors import TorchConnector

    config = config or TrainConfig()
    model_config = model_config or ModelConfig()
    threshold = model_config.threshold

    seeds = seed_everything(config.seed)

    model = build_model(model_config)
    qnn = build_qnn(model, input_gradients=config.input_gradients)
    layer = TorchConnector(qnn)
    optimizer = torch.optim.Adam(layer.parameters(), lr=config.learning_rate)
    loss_fn = torch.nn.MSELoss()
    class_weights = None

    start_epoch, result = 0, TrainResult()
    if resume and checkpoint_path and Path(checkpoint_path).is_file():
        start_epoch, result = load_checkpoint(Path(checkpoint_path), layer, optimizer)
        if progress:
            print(f"      resumed from epoch {start_epoch}")

    train_x, train_y, _ = data.access("train")
    val_x, val_y, _ = data.access("validation")
    val_tensor = torch.tensor(val_x, dtype=torch.float64)

    if config.class_weighted:
        class_weights = class_weights_for(train_y)
        if progress:
            counts = np.bincount(np.asarray(train_y, dtype=int), minlength=2)
            print(
                f"      class-weighted loss: counts {counts.tolist()}, "
                f"weights [{class_weights[0]:.4f}, {class_weights[1]:.4f}]"
            )

    if manifest_path is not None:
        root = repo_root()
        manifest = Manifest(manifest_path or default_manifest_path(root), root=root)
        manifest.record_entry(f"{artifact_prefix}training_simulator", {
            "backend": SIMULATOR_BACKEND,
            "device": "cpu",
            "rationale": "CPU default; GPU is benchmark-gated (design D2)",
            "default_precision": 0.0,
            "forward_ms_per_sample": 2.6,
            "backward_ms_per_sample": 146.0,
            "batching_saturated_at": 32,
        })
        manifest.record_entry(f"{artifact_prefix}training_seeds", seeds)
        manifest.record_entry(
            f"{artifact_prefix}training_config", config.describe()
        )
        manifest.save()

    budget_seconds = config.budget_hours * 3600.0
    started = time.perf_counter()
    projected: float | None = None

    for epoch in range(start_epoch, config.epochs):
        epoch_started = time.perf_counter()
        epoch_x, epoch_y = subsample(
            train_x, train_y, _, config.epoch_samples, config.seed, epoch
        )

        # Labels map to the observable's range: class 0 -> -1, class 1 -> +1.
        targets = torch.tensor(epoch_y.astype(np.float64) * 2.0 - 1.0, dtype=torch.float64)
        inputs = torch.tensor(epoch_x, dtype=torch.float64)

        order = torch.randperm(len(inputs))
        losses, outputs_all, labels_all = [], [], []

        # Clamp the window to the number of steps this epoch actually has.
        # Without this, an epoch shorter than the window never triggers the
        # projection and the budget guard silently does nothing.
        total_steps = max(1, -(-len(order) // config.batch_size))
        projection_step = min(PROJECTION_WINDOW_STEPS, total_steps)

        for step, begin in enumerate(range(0, len(order), config.batch_size)):
            rows = order[begin : begin + config.batch_size]
            optimizer.zero_grad()
            output = layer(inputs[rows])
            if class_weights is None:
                loss = loss_fn(output.reshape(-1), targets[rows])
            else:
                # Same squared error, weighted per sample by its class.
                w = class_weights[
                    torch.as_tensor(epoch_y[rows.numpy()], dtype=torch.long)
                ]
                loss = (w * (output.reshape(-1) - targets[rows]) ** 2).mean()
            loss.backward()
            optimizer.step()

            losses.append(float(loss.item()))
            outputs_all.append(output.detach().numpy().reshape(-1))
            labels_all.append(epoch_y[rows.numpy()])

            # Project total runtime from the first few steps and halt before
            # committing to a run that cannot finish inside the budget.
            if epoch == start_epoch and step + 1 == projection_step:
                elapsed = time.perf_counter() - epoch_started
                per_sample = elapsed / max(1, begin + len(rows))
                remaining_epochs = config.epochs - start_epoch
                projected = per_sample * len(inputs) * remaining_epochs
                result.projected_seconds = projected
                if progress:
                    print(
                        f"      projected {projected / 3600:.2f} h for "
                        f"{remaining_epochs} epochs (budget {config.budget_hours:.2f} h)"
                    )
                if projected > budget_seconds and config.enforce_projection:
                    result.stop_reason = STOP_PROJECTION
                    raise BudgetExceeded(
                        f"projected runtime {projected / 3600:.2f} h exceeds the "
                        f"{config.budget_hours:.2f} h budget "
                        f"({per_sample * 1000:.1f} ms/sample x {len(inputs)} samples "
                        f"x {remaining_epochs} epochs). Reduce epoch_samples or epochs, "
                        "or raise the budget deliberately."
                    )

        train_accuracy = _accuracy(
            np.concatenate(outputs_all), np.concatenate(labels_all), threshold
        )
        with torch.no_grad():
            val_out = layer(val_tensor).numpy()
        validation_accuracy = _accuracy(val_out, val_y, threshold)
        validation_balanced = _balanced_accuracy(val_out, val_y, threshold)
        validation_auc = _roc_auc(val_out, val_y)

        metrics = EpochMetrics(
            epoch=epoch,
            train_loss=float(np.mean(losses)),
            train_accuracy=train_accuracy,
            validation_accuracy=validation_accuracy,
            seconds=time.perf_counter() - epoch_started,
            validation_balanced_accuracy=validation_balanced,
            validation_roc_auc=validation_auc,
        )
        result.history.append(metrics)

        # Promote on the configured metric. `best_validation_accuracy` keeps
        # its name for checkpoint compatibility, but holds whichever metric
        # `selection_metric` names -- `training_config` records which.
        selection_value = {
            "accuracy": validation_accuracy,
            "balanced_accuracy": validation_balanced,
            "roc_auc": validation_auc,
        }.get(config.selection_metric)
        if selection_value is None:
            raise ValueError(
                f"unknown selection_metric {config.selection_metric!r}; "
                "expected 'accuracy', 'balanced_accuracy' or 'roc_auc'"
            )
        if selection_value > result.best_validation_accuracy:
            result.best_validation_accuracy = selection_value
            result.best_epoch = epoch
            result.best_weights = [float(v) for v in layer.weight.detach().numpy().reshape(-1)]

        if progress:
            print(
                f"      epoch {epoch:3d}  loss {metrics.train_loss:.5f}  "
                f"train {train_accuracy:.4f}  val {validation_accuracy:.4f}  "
                f"bal {validation_balanced:.4f}  auc {validation_auc:.4f}  "
                f"{metrics.seconds:.1f}s"
            )

        if checkpoint_path:
            save_checkpoint(Path(checkpoint_path), layer, optimizer, epoch + 1, result)
        if metrics_path:
            _write_metrics(Path(metrics_path), result)

        if time.perf_counter() - started > budget_seconds:
            result.stop_reason = STOP_BUDGET
            break

    result.seconds = time.perf_counter() - started
    if metrics_path:
        _write_metrics(Path(metrics_path), result)
    return result


def _write_metrics(path: Path, result: TrainResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"summary": result.summary(), "epochs": [m.as_row() for m in result.history]},
            indent=2,
        ),
        encoding="utf-8",
    )
