"""Feature pipeline tests: reduction, encoding range, and fit isolation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from qml_colon.features import reduce
from qml_colon.features.reduce import ReductionError, reduce_and_scale


@pytest.fixture
def embeddings():
    rng = np.random.default_rng(0)
    n, d = 400, 64
    keys = [f"img{i}" for i in range(n)]
    # Two separated blobs, so the principal components carry real structure.
    matrix = rng.normal(size=(n, d)).astype(np.float32)
    matrix[: n // 2] += 3.0
    return matrix, keys


@pytest.fixture
def splits(embeddings):
    _, keys = embeddings
    train = set(keys[:120] + keys[200:320])
    validation = set(keys[120:160] + keys[320:360])
    test = set(keys[160:200] + keys[360:400])
    split_of = {}
    for name, group in (("train", train), ("validation", validation), ("test", test)):
        for key in group:
            split_of[key] = name
    return train, validation, test, split_of


# --- Scenario: all values in range (task 3.6) ---------------------------------


def test_all_features_within_encoding_range(embeddings, splits):
    matrix, keys = embeddings
    train, _, _, split_of = splits
    result = reduce_and_scale(matrix, keys, train_keys=train, split_of=split_of)

    assert result.features.min() >= reduce.ENCODING_MIN
    assert result.features.max() <= reduce.ENCODING_MAX
    assert result.features.max() <= math.pi


def test_output_shape_is_eight_components(embeddings, splits):
    matrix, keys = embeddings
    train, _, _, _ = splits
    result = reduce_and_scale(matrix, keys, train_keys=train)
    assert result.features.shape == (len(keys), reduce.N_COMPONENTS)
    assert len(result.keys) == len(keys)


def test_features_are_finite(embeddings, splits):
    matrix, keys = embeddings
    train, _, _, _ = splits
    result = reduce_and_scale(matrix, keys, train_keys=train)
    assert np.isfinite(result.features).all()


# --- Scenario: out-of-range value from unseen data ----------------------------


def test_out_of_range_values_are_clipped_and_counted(embeddings, splits):
    """An extreme unseen sample must clip to the boundary, not wrap."""
    matrix, keys = embeddings
    train, _, _, split_of = splits

    # Push one test-split sample far outside the training manifold.
    outlier_key = next(k for k, s in split_of.items() if s == "test")
    matrix = matrix.copy()
    matrix[keys.index(outlier_key)] += 500.0

    result = reduce_and_scale(matrix, keys, train_keys=train, split_of=split_of)

    assert result.features.max() <= reduce.ENCODING_MAX
    assert result.features.min() >= reduce.ENCODING_MIN
    assert result.clipped_below + result.clipped_above > 0
    assert result.clipped_by_split.get("test", 0) > 0
    assert result.evidence()["clipped_total"] > 0


def test_overshoot_magnitude_is_recorded(embeddings, splits):
    """Counts cannot separate float noise from real extrapolation; magnitude can."""
    matrix, keys = embeddings
    train, _, _, split_of = splits
    outlier_key = next(k for k, s in split_of.items() if s == "test")
    matrix = matrix.copy()
    matrix[keys.index(outlier_key)] += 500.0

    result = reduce_and_scale(matrix, keys, train_keys=train, split_of=split_of)
    recorded = result.evidence()["max_overshoot_by_split"]
    assert recorded.get("test", 0) > 0.01


def test_training_data_needs_no_meaningful_clipping(embeddings, splits):
    """Training data lands in range by construction, up to float rounding."""
    matrix, keys = embeddings
    train, _, _, split_of = splits
    result = reduce_and_scale(matrix, keys, train_keys=train, split_of=split_of)
    assert result.max_overshoot_by_split.get("train", 0.0) < 1e-5


# --- Scenario: reduction fitted without test contamination (task 3.7) ---------


def test_transforms_observe_only_training_rows(embeddings, splits, monkeypatch):
    """PCA and the scaler must never see a validation or test sample when fitting."""
    matrix, keys = embeddings
    train, validation, test, split_of = splits

    forbidden_rows = {keys.index(k) for k in (validation | test)}
    training_rows = {keys.index(k) for k in train}
    seen: list[set[int]] = []

    # Fingerprint each row so we can identify exactly which rows reach .fit().
    fingerprints = {tuple(np.round(matrix[i], 6)): i for i in range(len(keys))}

    from sklearn.decomposition import PCA
    from sklearn.preprocessing import MinMaxScaler

    original_pca_fit = PCA.fit
    original_scaler_fit = MinMaxScaler.fit

    def spy_pca_fit(self, X, y=None):
        seen.append({fingerprints[tuple(np.round(row, 6))] for row in X})
        return original_pca_fit(self, X, y)

    monkeypatch.setattr(PCA, "fit", spy_pca_fit)

    scaler_rows: list[int] = []

    def spy_scaler_fit(self, X, y=None):
        scaler_rows.append(X.shape[0])
        return original_scaler_fit(self, X, y)

    monkeypatch.setattr(MinMaxScaler, "fit", spy_scaler_fit)

    result = reduce_and_scale(matrix, keys, train_keys=train, split_of=split_of)

    assert seen, "PCA.fit was never called"
    fitted_rows = set().union(*seen)
    assert fitted_rows & forbidden_rows == set(), "a held-out sample reached PCA.fit"
    assert fitted_rows <= training_rows
    assert result.n_fit_samples == len(train)
    # The scaler is fitted on the same training rows, never the full set.
    assert scaler_rows == [len(train)]


def test_reported_fit_count_matches_training_split(embeddings, splits):
    matrix, keys = embeddings
    train, _, _, _ = splits
    result = reduce_and_scale(matrix, keys, train_keys=train)
    assert result.n_fit_samples == len(train)
    assert result.fit_split == "train"
    assert result.evidence()["n_fit_samples"] == len(train)


def test_explained_variance_is_recorded(embeddings, splits):
    matrix, keys = embeddings
    train, _, _, _ = splits
    result = reduce_and_scale(matrix, keys, train_keys=train)
    assert len(result.explained_variance_ratio) == reduce.N_COMPONENTS
    assert 0.0 < result.explained_variance_total <= 1.0
    assert all(v >= 0 for v in result.explained_variance_ratio)


# --- error handling -----------------------------------------------------------


def test_rejects_mismatched_keys(embeddings):
    matrix, keys = embeddings
    with pytest.raises(ReductionError, match="rows but"):
        reduce_and_scale(matrix, keys[:-1], train_keys={keys[0]})


def test_rejects_unknown_training_key(embeddings):
    matrix, keys = embeddings
    with pytest.raises(ReductionError, match="absent from the embedding set"):
        reduce_and_scale(matrix, keys, train_keys={"not-a-real-key"})


def test_rejects_empty_training_split(embeddings):
    matrix, keys = embeddings
    with pytest.raises(ReductionError, match="training split is empty"):
        reduce_and_scale(matrix, keys, train_keys=set())


def test_reduction_is_deterministic(embeddings, splits):
    matrix, keys = embeddings
    train, _, _, _ = splits
    first = reduce_and_scale(matrix, keys, train_keys=train, seed=3)
    second = reduce_and_scale(matrix, keys, train_keys=train, seed=3)
    np.testing.assert_array_equal(first.features, second.features)


# --- emitted artifacts --------------------------------------------------------


@pytest.mark.needs_dataset
def test_emitted_artifacts_are_well_formed():
    """The real emitted features must satisfy the encoding contract."""
    from pathlib import Path

    features_path = Path("artifacts/features/quantum_features.npy")
    if not features_path.is_file():
        pytest.skip("feature pipeline has not been run")

    features = np.load(features_path)
    labels = np.load("artifacts/features/quantum_labels.npy")
    groups = np.load("artifacts/features/quantum_groups.npy", allow_pickle=True)

    assert features.shape == (10_000, 8)
    assert labels.shape == (10_000,)
    assert groups.shape == (10_000,)
    assert features.min() >= 0.0
    assert features.max() <= math.pi
    assert np.isfinite(features).all()
    assert set(np.unique(labels)) == {0, 1}
    assert len(set(groups.tolist())) > 400
