"""Hybrid training tests: binding, determinism, checkpointing, budget, guards.

Configs are deliberately tiny. Backward costs ~146 ms/sample regardless of batch
size, so a realistic epoch would make the suite unusable.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from qml_colon.data.splitting import SplitManifest
from qml_colon.training import loop as tl
from qml_colon.training.data import DataAccessError, TrainingData, subsample
from qml_colon.training.loop import BudgetExceeded, TrainConfig, train

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def make_data(n_per_split: int = 12) -> TrainingData:
    """Synthetic, separable, in the encoding range the pipeline emits."""
    rng = np.random.default_rng(0)
    splits = {"train": n_per_split, "validation": n_per_split, "test": n_per_split}

    keys, labels, groups, rows, images = [], [], [], [], {}
    index = 0
    for name, count in splits.items():
        member = []
        for i in range(count):
            key = f"{name}_{i}"
            label = i % 2
            centre = 0.8 if label else 2.4
            rows.append(rng.normal(centre, 0.25, size=8).clip(0.0, np.pi))
            keys.append(key)
            labels.append(label)
            groups.append(f"{name}:g{i // 2}")
            member.append(key)
            index += 1
        images[name] = sorted(member)

    split = SplitManifest(
        seed=0,
        fractions={"train": 0.34, "validation": 0.33, "test": 0.33},
        groups={k: sorted({f"{k}:g{i // 2}" for i in range(v)}) for k, v in splits.items()},
        images=images,
    )
    return TrainingData(
        features=np.array(rows),
        labels=np.array(labels, dtype=np.int8),
        groups=np.array(groups, dtype=object),
        keys=np.array(keys, dtype=object),
        split=split,
    )


def tiny(**overrides) -> TrainConfig:
    base = {
        "epochs": 2,
        "epoch_samples": 6,
        "batch_size": 3,
        "budget_hours": 1.0,
        "seed": 5,
    }
    base.update(overrides)
    return TrainConfig(**base)


# --- data access and the test-split guard (task 5.11) -------------------------


def test_test_split_is_sealed():
    data = make_data()
    with pytest.raises(DataAccessError, match="sealed"):
        data.access("test")


def test_training_never_reads_the_test_split():
    data = make_data()
    train(data, config=tiny(), progress=False)
    assert data.reads_of("test") == 0


def test_unsealed_read_is_available_for_evaluation():
    data = make_data()
    x, y, g = data.unsealed("test")
    assert len(x) == len(y) == len(g)
    assert data.reads_of("test") == 1


def test_unknown_split_rejected():
    with pytest.raises(DataAccessError, match="unknown split"):
        make_data().access("nope")


# --- subsampling (task 5.3) ---------------------------------------------------


def test_subsample_is_seeded_and_epoch_dependent():
    x = np.arange(100).reshape(100, 1).astype(float)
    y = np.arange(100)
    g = np.array([f"g{i}" for i in range(100)], dtype=object)

    a, _ = subsample(x, y, g, 10, seed=1, epoch=0)
    b, _ = subsample(x, y, g, 10, seed=1, epoch=0)
    c, _ = subsample(x, y, g, 10, seed=1, epoch=1)

    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c), "each epoch must draw a fresh subsample"
    assert len(a) == 10


def test_subsample_returns_everything_when_n_covers_split():
    x = np.arange(10).reshape(10, 1).astype(float)
    y = np.arange(10)
    g = np.array([f"g{i}" for i in range(10)], dtype=object)
    out, _ = subsample(x, y, g, 999, seed=1, epoch=0)
    assert len(out) == 10


# --- torch binding (task 5.1) -------------------------------------------------


def test_weights_receive_gradients_and_join_optimizer():
    import torch
    from qiskit_machine_learning.connectors import TorchConnector

    from qml_colon.quantum.model import build_model, build_qnn

    layer = TorchConnector(build_qnn(build_model(), input_gradients=False))
    optimizer = torch.optim.Adam(layer.parameters(), lr=0.05)

    assert any(p is layer.weight for group in optimizer.param_groups for p in group["params"])

    x = torch.tensor(
        np.random.default_rng(0).uniform(0, np.pi, size=(4, 8)), dtype=torch.float64
    )
    before = layer.weight.detach().numpy().copy()
    optimizer.zero_grad()
    loss = layer(x).sum()
    loss.backward()

    assert layer.weight.grad is not None
    assert float(layer.weight.grad.norm()) > 0

    optimizer.step()
    assert not np.allclose(before, layer.weight.detach().numpy())


def test_primary_config_disables_input_gradients():
    """Design D3: nothing upstream is trainable, so they cost ~25% for nothing."""
    assert TrainConfig().input_gradients is False


# --- seeding and determinism (tasks 5.5, 5.13) --------------------------------


def test_seed_everything_reports_what_it_set():
    recorded = tl.seed_everything(11)
    assert set(recorded) >= {"python_random", "numpy", "torch", "data_order", "weight_init"}
    assert all(v == 11 for v in recorded.values())


def test_same_seed_reproduces_metric_sequence():
    first = train(make_data(), config=tiny(), progress=False)
    second = train(make_data(), config=tiny(), progress=False)

    assert [m.train_loss for m in first.history] == [m.train_loss for m in second.history]
    assert [m.validation_accuracy for m in first.history] == [
        m.validation_accuracy for m in second.history
    ]
    assert first.best_epoch == second.best_epoch


def test_different_seed_changes_the_run():
    a = train(make_data(), config=tiny(seed=1), progress=False)
    b = train(make_data(), config=tiny(seed=2), progress=False)
    assert [m.train_loss for m in a.history] != [m.train_loss for m in b.history]


# --- checkpointing and resumption (tasks 5.6, 5.7) ----------------------------


def test_checkpoint_written_each_epoch(tmp_path):
    import torch

    path = tmp_path / "ckpt.pt"
    result = train(make_data(), config=tiny(), checkpoint_path=path, progress=False)

    assert path.is_file()
    payload = torch.load(path, weights_only=False)
    assert payload["epoch"] == len(result.history)
    for key in ("model_state", "optimizer_state", "rng_state", "history", "best_epoch"):
        assert key in payload


def test_resume_matches_uninterrupted_run(tmp_path):
    uninterrupted = train(make_data(), config=tiny(epochs=4), progress=False)

    path = tmp_path / "ckpt.pt"
    train(make_data(), config=tiny(epochs=2), checkpoint_path=path, progress=False)
    resumed = train(
        make_data(), config=tiny(epochs=4), checkpoint_path=path, resume=True, progress=False
    )

    assert len(resumed.history) == 4
    assert [m.epoch for m in resumed.history] == [0, 1, 2, 3]
    np.testing.assert_allclose(
        [m.validation_accuracy for m in resumed.history],
        [m.validation_accuracy for m in uninterrupted.history],
        atol=1e-9,
    )


# --- budget guard (tasks 5.8, 5.9) --------------------------------------------


def test_projection_is_recorded():
    result = train(make_data(), config=tiny(), progress=False)
    assert result.projected_seconds is not None
    assert result.projected_seconds > 0


def test_halts_before_training_when_projection_exceeds_budget():
    with pytest.raises(BudgetExceeded) as excinfo:
        train(make_data(), config=tiny(budget_hours=1e-9), progress=False)
    message = str(excinfo.value)
    assert "exceeds" in message
    assert "ms/sample" in message, "the per-step cost breakdown must be reported"


def test_stop_reason_distinguishes_budget_from_convergence():
    completed = train(make_data(), config=tiny(), progress=False)
    assert completed.stop_reason == tl.STOP_CONVERGED

    # A budget large enough to start but too small to finish all epochs.
    stopped = train(
        make_data(),
        config=tiny(epochs=6, budget_hours=4e-4, enforce_projection=False),
        progress=False,
    )
    assert stopped.stop_reason == tl.STOP_BUDGET
    assert len(stopped.history) < 6


def test_final_checkpoint_written_on_budget_stop(tmp_path):
    path = tmp_path / "ckpt.pt"
    result = train(
        make_data(),
        config=tiny(epochs=6, budget_hours=4e-4, enforce_projection=False),
        checkpoint_path=path,
        progress=False,
    )
    assert path.is_file()
    assert result.stop_reason == tl.STOP_BUDGET


# --- metrics and model selection (tasks 5.10, 5.12) ---------------------------


def test_metrics_logged_per_epoch(tmp_path):
    path = tmp_path / "metrics.json"
    result = train(make_data(), config=tiny(), metrics_path=path, progress=False)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert len(payload["epochs"]) == len(result.history)
    for row in payload["epochs"]:
        for field in ("epoch", "train_loss", "train_accuracy", "validation_accuracy"):
            assert field in row
    assert payload["summary"]["stop_reason"] == tl.STOP_CONVERGED


def test_best_validation_epoch_is_promoted_not_the_last():
    result = train(make_data(), config=tiny(epochs=3), progress=False)
    accuracies = [m.validation_accuracy for m in result.history]
    assert result.best_validation_accuracy == max(accuracies)
    assert result.best_epoch == accuracies.index(max(accuracies))
    assert len(result.best_weights) == 24


def test_summary_is_manifest_serialisable():
    json.dumps(train(make_data(), config=tiny(), progress=False).summary())
