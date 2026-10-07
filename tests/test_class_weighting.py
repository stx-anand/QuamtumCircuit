"""Opt-in class weighting for the training loss.

NCT-CRC is 62.5/37.5 TUM/NORM. With targets in {-1, +1}, unweighted MSE drives a
constant predictor to +0.25 rather than 0 -- it biases every output toward the
majority class before any feature is considered. These tests pin the correction
and, more importantly, pin that it is **off by default** so the published
LC25000 result is untouched.
"""

from __future__ import annotations

import numpy as np
import pytest

from qml_colon.training.loop import TrainConfig, class_weights_for


def labels(n_zero: int, n_one: int) -> np.ndarray:
    return np.array([0] * n_zero + [1] * n_one, dtype=np.int8)


# --- the default must not change anything ------------------------------------


def test_weighting_is_off_by_default():
    """LC25000 is within 2.6 pp of balanced; weighting it would move a result."""
    assert TrainConfig().class_weighted is False


def test_describe_reports_the_flag():
    """A run's recorded config must say which loss it used."""
    assert TrainConfig().describe()["class_weighted"] is False
    assert TrainConfig(class_weighted=True).describe()["class_weighted"] is True


# --- the weights themselves --------------------------------------------------


def test_balanced_labels_give_unit_weights():
    w = class_weights_for(labels(500, 500))
    assert float(w[0]) == pytest.approx(1.0)
    assert float(w[1]) == pytest.approx(1.0)


def test_nct_training_balance_gives_the_expected_weights():
    """The real NCT train split: 7,357 NORM / 12,261 TUM."""
    w = class_weights_for(labels(7_357, 12_261))
    assert float(w[0]) == pytest.approx(1.25, abs=1e-3)
    assert float(w[1]) == pytest.approx(0.75, abs=1e-3)


def test_the_minority_class_gets_the_larger_weight():
    w = class_weights_for(labels(100, 900))
    assert float(w[0]) > float(w[1])


@pytest.mark.parametrize(
    "n_zero,n_one", [(1, 99), (100, 900), (375, 625), (500, 500), (900, 100)]
)
def test_weights_always_normalise_to_mean_one(n_zero, n_one):
    """Keeps the loss scale -- and the effective learning rate -- comparable.

    Without this, a weighted arm would also secretly be a different-learning-
    rate arm, and the comparison between arms would be confounded.
    """
    w = class_weights_for(labels(n_zero, n_one))
    assert float(w.mean()) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("n_zero,n_one", [(375, 625), (100, 900), (1, 99)])
def test_weighting_moves_the_constant_optimum_to_zero(n_zero, n_one):
    """The whole point: the loss-optimal constant must sit at the threshold.

    Unweighted MSE against targets in {-1, +1} puts it at `2p - 1`; the decision
    threshold is 0, so an unweighted run starts out biased by `2p - 1`.
    """
    w = class_weights_for(labels(n_zero, n_one)).numpy()
    n = n_zero + n_one
    p = np.array([n_zero / n, n_one / n])
    targets = np.array([-1.0, 1.0])

    unweighted = float((p * targets).sum())
    weighted = float((w * p * targets).sum() / (w * p).sum())

    assert unweighted == pytest.approx(2 * p[1] - 1, abs=1e-9)
    assert unweighted != pytest.approx(0.0, abs=1e-3)
    assert weighted == pytest.approx(0.0, abs=1e-9)


# --- guards -------------------------------------------------------------------


def test_a_single_class_split_is_rejected():
    with pytest.raises(ValueError, match="requires both classes"):
        class_weights_for(np.ones(10, dtype=np.int8))


def test_an_empty_split_is_rejected():
    with pytest.raises(ValueError, match="requires both classes"):
        class_weights_for(np.array([], dtype=np.int8))


def test_weights_are_float64():
    """The circuit and its gradients run in float64; a float32 weight would
    silently downcast the loss."""
    import torch

    assert class_weights_for(labels(100, 200)).dtype == torch.float64


def test_label_order_does_not_matter():
    rng = np.random.default_rng(0)
    y = labels(300, 700)
    shuffled = y.copy()
    rng.shuffle(shuffled)
    a = class_weights_for(y).numpy()
    b = class_weights_for(shuffled).numpy()
    assert np.allclose(a, b)
