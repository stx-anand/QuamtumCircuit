"""Threshold calibration for the quantum arm on an imbalanced holdout.

The calibration decides where the decision boundary sits, so its correctness and
— more importantly — the fact that it is fitted on validation and not on test,
are worth pinning.
"""

from __future__ import annotations

import numpy as np
import pytest

from qml_colon.analysis.nct_evaluate import (
    EvaluationError,
    balanced_accuracy_at,
    calibrate_threshold,
)

# --- balanced accuracy -------------------------------------------------------


def test_perfect_separation_scores_one():
    y = np.array([0, 0, 1, 1])
    s = np.array([-1.0, -0.5, 0.5, 1.0])
    assert balanced_accuracy_at(s, y, 0.0) == pytest.approx(1.0)


def test_a_constant_majority_prediction_scores_half():
    """The whole reason balanced accuracy is used instead of accuracy."""
    y = np.array([1] * 62 + [0] * 38)
    s = np.full(100, 0.5)  # every sample predicted class 1
    assert balanced_accuracy_at(s, y, 0.0) == pytest.approx(0.5)
    # Raw accuracy on the same predictions would look respectable:
    assert ((s > 0.0).astype(np.int8) == y).mean() == pytest.approx(0.62)


def test_inverted_separation_scores_zero():
    y = np.array([0, 0, 1, 1])
    s = np.array([1.0, 0.5, -0.5, -1.0])
    assert balanced_accuracy_at(s, y, 0.0) == pytest.approx(0.0)


def test_both_classes_weigh_equally_despite_imbalance():
    # 90 of class 1 all correct, 10 of class 0 all wrong -> (1.0 + 0.0) / 2
    y = np.array([1] * 90 + [0] * 10)
    s = np.concatenate([np.full(90, 1.0), np.full(10, 1.0)])
    assert balanced_accuracy_at(s, y, 0.0) == pytest.approx(0.5)


def test_a_single_class_does_not_crash():
    y = np.ones(10, dtype=np.int8)
    assert balanced_accuracy_at(np.full(10, 0.5), y, 0.0) == pytest.approx(1.0)


# --- calibration -------------------------------------------------------------


def test_calibration_finds_a_badly_placed_boundary():
    """Scores entirely above zero: the default rule predicts one class."""
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.625).astype(np.int8)
    s = np.where(y == 1, rng.normal(0.6, 0.25, 2000), rng.normal(0.2, 0.25, 2000))

    at_zero = balanced_accuracy_at(s, y, 0.0)
    threshold, value = calibrate_threshold(s, y)

    assert at_zero < 0.65
    assert value > 0.75
    assert 0.0 < threshold < 1.0


def test_calibration_never_does_worse_than_the_default():
    rng = np.random.default_rng(1)
    for shift in (-2.0, -0.5, 0.0, 0.5, 2.0):
        y = (rng.random(500) < 0.5).astype(np.int8)
        s = np.where(y == 1, rng.normal(0.5, 0.3, 500), rng.normal(-0.5, 0.3, 500))
        s = s + shift
        _, value = calibrate_threshold(s, y)
        assert value >= balanced_accuracy_at(s, y, 0.0) - 1e-9


def test_calibration_recovers_perfect_separation():
    y = np.array([0] * 50 + [1] * 50)
    s = np.concatenate([np.full(50, 0.1), np.full(50, 0.9)])
    threshold, value = calibrate_threshold(s, y)
    assert value == pytest.approx(1.0)
    assert 0.1 <= threshold < 0.9


def test_calibration_is_deterministic():
    rng = np.random.default_rng(7)
    y = (rng.random(300) < 0.6).astype(np.int8)
    s = rng.normal(0, 1, 300)
    assert calibrate_threshold(s, y) == calibrate_threshold(s, y)


def test_calibration_on_pure_noise_lands_near_chance():
    """No signal must not produce a flattering threshold."""
    rng = np.random.default_rng(3)
    y = (rng.random(4000) < 0.625).astype(np.int8)
    s = rng.normal(0, 1, 4000)  # independent of y
    _, value = calibrate_threshold(s, y)
    assert value < 0.58


def test_empty_scores_are_an_error():
    with pytest.raises(EvaluationError, match="no scores"):
        calibrate_threshold(np.array([]), np.array([]))


def test_a_single_unique_score_is_handled():
    y = np.array([0, 1, 1])
    threshold, value = calibrate_threshold(np.full(3, 0.5), y)
    assert np.isfinite(threshold)
    assert 0.0 <= value <= 1.0


# --- the calibration must not see the test split -----------------------------


def test_threshold_from_validation_is_applied_not_refitted():
    """A threshold refitted on test would be fitting the rule to its own score.

    This test encodes the contract: calibrate on one array, evaluate on another,
    and the evaluated value is whatever that transferred threshold gives --
    not the test-optimal one.
    """
    rng = np.random.default_rng(11)
    y_val = (rng.random(1000) < 0.625).astype(np.int8)
    s_val = np.where(y_val == 1, rng.normal(0.6, 0.3, 1000), rng.normal(0.2, 0.3, 1000))
    y_test = (rng.random(1000) < 0.625).astype(np.int8)
    s_test = np.where(
        y_test == 1, rng.normal(0.6, 0.3, 1000), rng.normal(0.2, 0.3, 1000)
    )

    threshold, _ = calibrate_threshold(s_val, y_val)
    transferred = balanced_accuracy_at(s_test, y_test, threshold)
    _, test_optimal = calibrate_threshold(s_test, y_test)

    # The transferred threshold performs well but is not the test optimum.
    assert transferred > 0.70
    assert transferred <= test_optimal + 1e-9
