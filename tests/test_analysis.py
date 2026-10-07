"""Metrics, group-level bootstrap, and classical baseline tests."""

from __future__ import annotations

import json

import numpy as np
import pytest

from qml_colon.analysis.baselines import BaselineError, assert_matching_inputs, build_baselines
from qml_colon.analysis.metrics import evaluate, group_bootstrap, results_table
from qml_colon.manifest.store import Manifest


@pytest.fixture
def perfect():
    y = np.array([0, 1] * 50)
    groups = np.array([f"g{i // 5}" for i in range(100)], dtype=object)
    return y, y.copy(), groups


# --- metric set (task 7.3) ----------------------------------------------------


def test_metric_set_is_complete(perfect):
    y_true, y_pred, groups = perfect
    result = evaluate("arm", y_true, y_pred, groups, scores=y_pred.astype(float), n_boot=50)
    row = result.as_row()
    for field in (
        "accuracy", "balanced_accuracy", "precision", "recall", "f1",
        "roc_auc", "confusion_matrix", "n_samples", "n_groups", "intervals",
    ):
        assert field in row
    json.dumps(row)  # must be manifest-serialisable


def test_perfect_classifier_scores_one(perfect):
    y_true, y_pred, groups = perfect
    result = evaluate("arm", y_true, y_pred, groups, n_boot=50)
    assert result.accuracy == 1.0
    assert result.f1 == 1.0
    assert result.confusion_matrix[0][1] == 0


def test_confusion_matrix_shape_is_fixed_even_when_one_class_predicted():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.zeros(4, dtype=int)
    groups = np.array(["a", "a", "b", "b"], dtype=object)
    result = evaluate("arm", y_true, y_pred, groups, n_boot=20)
    assert np.array(result.confusion_matrix).shape == (2, 2)


def test_length_mismatch_rejected():
    with pytest.raises(ValueError, match="length mismatch"):
        evaluate("arm", np.array([0, 1]), np.array([0]), np.array(["a", "b"], dtype=object))


def test_auc_is_none_without_scores(perfect):
    y_true, y_pred, groups = perfect
    assert evaluate("arm", y_true, y_pred, groups, n_boot=20).roc_auc is None


# --- small-sample flag (task 7.5) ---------------------------------------------


def test_small_sample_is_flagged():
    y = np.array([0, 1] * 10)  # 20 samples, below the threshold
    groups = np.array([f"g{i // 2}" for i in range(20)], dtype=object)
    result = evaluate("tiny", y, y.copy(), groups, n_boot=20)
    assert result.small_sample is True
    assert "small_sample_note" in result.as_row()
    assert "*" in results_table([result])


def test_large_sample_not_flagged(perfect):
    y_true, y_pred, groups = perfect
    assert evaluate("arm", y_true, y_pred, groups, n_boot=20).small_sample is False


# --- group-level bootstrap (task 7.4, design D7) ------------------------------


def test_bootstrap_resamples_groups_not_images():
    """The whole point of D7: correlated siblings must move as a unit.

    With 20 images per group, a per-image bootstrap reports intervals roughly
    sqrt(20) times too narrow. Resampling groups must therefore produce a
    materially wider interval than resampling images.
    """
    rng = np.random.default_rng(0)
    n_groups, per_group = 20, 20
    y_true, y_pred, groups = [], [], []
    for g in range(n_groups):
        # Whole groups are right or wrong together -- the correlation that a
        # per-image bootstrap wrongly treats as independent evidence.
        correct = rng.random() < 0.8
        for _ in range(per_group):
            label = int(rng.integers(0, 2))
            y_true.append(label)
            y_pred.append(label if correct else 1 - label)
            groups.append(f"g{g}")

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    groups = np.array(groups, dtype=object)

    grouped = group_bootstrap(y_true, y_pred, groups, n_boot=400, seed=1)["accuracy"]
    per_image = group_bootstrap(
        y_true, y_pred, np.array([f"i{i}" for i in range(len(y_true))], dtype=object),
        n_boot=400, seed=1,
    )["accuracy"]

    grouped_width = grouped.high - grouped.low
    per_image_width = per_image.high - per_image.low
    assert grouped_width > per_image_width * 2, (
        f"group interval {grouped_width:.4f} should be far wider than "
        f"per-image {per_image_width:.4f}"
    )


def test_bootstrap_is_seeded(perfect):
    y_true, y_pred, groups = perfect
    noisy = y_pred.copy()
    noisy[:10] = 1 - noisy[:10]
    a = group_bootstrap(y_true, noisy, groups, n_boot=200, seed=3)["accuracy"]
    b = group_bootstrap(y_true, noisy, groups, n_boot=200, seed=3)["accuracy"]
    assert (a.low, a.high) == (b.low, b.high)


def test_interval_brackets_the_point_estimate():
    rng = np.random.default_rng(2)
    y_true = rng.integers(0, 2, size=200)
    y_pred = y_true.copy()
    y_pred[:40] = 1 - y_pred[:40]
    groups = np.array([f"g{i // 10}" for i in range(200)], dtype=object)

    result = evaluate("arm", y_true, y_pred, groups, n_boot=400, seed=1)
    interval = result.intervals["accuracy"]
    assert interval.low <= result.accuracy <= interval.high


def test_group_count_is_reported(perfect):
    y_true, y_pred, groups = perfect
    assert evaluate("arm", y_true, y_pred, groups, n_boot=20).n_groups == 20


# --- baselines (tasks 7.1, 7.2, 7.6) ------------------------------------------


def test_three_baseline_arms_exist():
    built = build_baselines()
    assert set(built) == {"logistic_regression", "svm_rbf", "mlp"}


def test_baselines_are_seeded():
    for model in build_baselines(seed=42).values():
        assert getattr(model, "random_state", None) == 42


def test_input_hash_mismatch_is_rejected(tmp_path):
    features = tmp_path / "quantum_features.npy"
    np.save(features, np.zeros((4, 8)))

    manifest = Manifest(tmp_path / "manifest.json", root=tmp_path)
    manifest.record_artifact(
        "quantum_features", features, stage="features", stage_version="1",
        extra={"split_hash": "abc123"},
    )
    # Content changes after recording: the baselines would train on different
    # inputs from the quantum model.
    np.save(features, np.ones((4, 8)))

    with pytest.raises(BaselineError, match="feature artifact hash mismatch"):
        assert_matching_inputs(manifest, features, "abc123")


def test_split_hash_mismatch_is_rejected(tmp_path):
    features = tmp_path / "quantum_features.npy"
    np.save(features, np.zeros((4, 8)))
    manifest = Manifest(tmp_path / "manifest.json", root=tmp_path)
    manifest.record_artifact(
        "quantum_features", features, stage="features", stage_version="1",
        extra={"split_hash": "abc123"},
    )
    with pytest.raises(BaselineError, match="split manifest hash mismatch"):
        assert_matching_inputs(manifest, features, "different")


def test_missing_features_artifact_is_rejected(tmp_path):
    features = tmp_path / "quantum_features.npy"
    np.save(features, np.zeros((4, 8)))
    manifest = Manifest(tmp_path / "manifest.json", root=tmp_path)
    with pytest.raises(BaselineError, match="not in the manifest"):
        assert_matching_inputs(manifest, features, "abc")


def test_matching_inputs_pass(tmp_path):
    features = tmp_path / "quantum_features.npy"
    np.save(features, np.zeros((4, 8)))
    manifest = Manifest(tmp_path / "manifest.json", root=tmp_path)
    manifest.record_artifact(
        "quantum_features", features, stage="features", stage_version="1",
        extra={"split_hash": "abc123"},
    )
    provenance = assert_matching_inputs(manifest, features, "abc123")
    assert provenance["split_hash"] == "abc123"


# --- table (task 7.6) ---------------------------------------------------------


def test_results_table_lists_every_arm(perfect):
    y_true, y_pred, groups = perfect
    sets = [evaluate(name, y_true, y_pred, groups, n_boot=20) for name in ("a", "b", "c")]
    table = results_table(sets)
    for name in ("a", "b", "c"):
        assert name in table
    assert "GROUPS" in table, "the table must state that intervals are group-level"


def test_results_table_reports_a_losing_quantum_arm(perfect):
    """The spec requires a baseline win to be reported plainly, not omitted."""
    y_true, _, groups = perfect
    strong = evaluate("svm_rbf", y_true, y_true.copy(), groups, n_boot=20)

    weak_pred = y_true.copy()
    weak_pred[:40] = 1 - weak_pred[:40]
    weak = evaluate("quantum", y_true, weak_pred, groups, n_boot=20)

    table = results_table([strong, weak])
    assert "quantum" in table
    assert weak.accuracy < strong.accuracy


@pytest.mark.needs_dataset
def test_real_baselines_beat_chance():
    """The recorded baseline run must show the PCA features are separable."""
    from pathlib import Path

    path = Path("artifacts/analysis/baselines.json")
    if not path.is_file():
        pytest.skip("baselines have not been run")

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert len(payload["arms"]) == 3
    for arm in payload["arms"]:
        assert arm["accuracy"] > 0.5, f"{arm['arm']} is at or below chance"
        assert arm["n_groups"] > 50
