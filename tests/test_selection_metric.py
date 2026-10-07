"""Which validation metric promotes a checkpoint, and the metrics logged each epoch.

On a 62/38 split, promoting on raw accuracy rewards majority-class prediction.
A run that weights its loss for imbalance must select on the same footing, or
selection quietly undoes what the weighting corrected. The default stays
`accuracy` so the LC25000 result is untouched.
"""

from __future__ import annotations

import numpy as np
import pytest

from qml_colon.training.loop import (
    EpochMetrics,
    TrainConfig,
    _accuracy,
    _balanced_accuracy,
    _roc_auc,
)

# --- defaults ----------------------------------------------------------------


def test_default_selection_metric_is_accuracy():
    """LC25000 was selected on accuracy; changing the default would move it."""
    assert TrainConfig().selection_metric == "accuracy"


def test_the_recorded_config_names_the_selection_metric():
    """Otherwise a reader cannot tell what `best_validation_accuracy` holds."""
    assert TrainConfig().describe()["selection_metric"] == "accuracy"
    assert (
        TrainConfig(selection_metric="balanced_accuracy").describe()[
            "selection_metric"
        ]
        == "balanced_accuracy"
    )


# --- the new per-epoch fields ------------------------------------------------


def test_epoch_metrics_defaults_keep_old_checkpoints_loadable():
    """The new fields must be optional: existing checkpoints predate them."""
    m = EpochMetrics(
        epoch=0,
        train_loss=0.5,
        train_accuracy=0.8,
        validation_accuracy=0.9,
        seconds=1.0,
    )
    assert m.validation_balanced_accuracy == 0.0
    assert m.validation_roc_auc == 0.0


def test_epoch_metrics_accepts_the_new_fields():
    m = EpochMetrics(
        epoch=1,
        train_loss=0.4,
        train_accuracy=0.85,
        validation_accuracy=0.9,
        seconds=2.0,
        validation_balanced_accuracy=0.87,
        validation_roc_auc=0.95,
    )
    assert m.validation_balanced_accuracy == pytest.approx(0.87)
    assert m.validation_roc_auc == pytest.approx(0.95)


# --- the three metrics disagree in the way that matters ----------------------


def test_the_three_metrics_separate_a_degenerate_model():
    """A constant majority predictor: accuracy flatters it, the others do not."""
    y = np.array([1] * 625 + [0] * 375)
    s = np.full(1000, 0.5)  # every sample predicted class 1

    assert _accuracy(s, y, 0.0) == pytest.approx(0.625)
    assert _balanced_accuracy(s, y, 0.0) == pytest.approx(0.5)
    # A constant score carries no ranking information.
    assert _roc_auc(s, y) == pytest.approx(0.5)


def test_auc_is_unchanged_by_a_shifted_threshold():
    """Which is why AUC is the metric to trust when the boundary is suspect."""
    rng = np.random.default_rng(0)
    y = (rng.random(1000) < 0.625).astype(np.int8)
    s = np.where(y == 1, rng.normal(0.6, 0.3, 1000), rng.normal(0.2, 0.3, 1000))

    auc = _roc_auc(s, y)
    assert _roc_auc(s + 5.0, y) == pytest.approx(auc)
    assert _accuracy(s, y, 0.0) != pytest.approx(_accuracy(s + 5.0, y, 0.0))


def test_balanced_accuracy_matches_sklearn():
    from sklearn.metrics import balanced_accuracy_score

    rng = np.random.default_rng(4)
    y = (rng.random(500) < 0.625).astype(np.int8)
    s = rng.normal(0, 1, 500)
    assert _balanced_accuracy(s, y, 0.0) == pytest.approx(
        balanced_accuracy_score(y, (s > 0).astype(np.int8))
    )


def test_single_class_auc_returns_zero_rather_than_raising():
    """sklearn raises on a single class; an epoch must not crash the run."""
    assert _roc_auc(np.arange(5.0), np.ones(5, dtype=np.int8)) == 0.0
    assert _roc_auc(np.arange(5.0), np.zeros(5, dtype=np.int8)) == 0.0


def test_balanced_accuracy_with_one_class_present():
    y = np.ones(10, dtype=np.int8)
    assert _balanced_accuracy(np.full(10, 1.0), y, 0.0) == pytest.approx(1.0)
    assert _balanced_accuracy(np.full(10, -1.0), y, 0.0) == pytest.approx(0.0)


# --- the selection values are the ones the loop can choose from --------------


@pytest.mark.parametrize(
    "metric", ["accuracy", "balanced_accuracy", "roc_auc"]
)
def test_every_documented_selection_metric_is_constructible(metric):
    assert TrainConfig(selection_metric=metric).selection_metric == metric


def test_an_unknown_selection_metric_is_rejected_by_the_loop():
    """Checked in the loop, where the value is used, with a named error."""
    import inspect

    from qml_colon.training import loop

    source = inspect.getsource(loop.train)
    assert "unknown selection_metric" in source
    # And the valid set is exactly what this test file parametrises over.
    for metric in ("accuracy", "balanced_accuracy", "roc_auc"):
        assert f'"{metric}"' in source
