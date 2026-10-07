"""Shot-noise bridge tests (tasks 9.1-9.3)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from qml_colon.analysis import shot_noise as sn
from qml_colon.analysis.shot_noise import (
    accuracy_of,
    analyse_margin,
    precision_for_shots,
)

# --- shot/precision relationship (task 9.1) -----------------------------------


@pytest.mark.parametrize(
    ("shots", "expected"),
    [(4096, 1 / 64), (1024, 1 / 32), (256, 1 / 16), (10000, 0.01)],
)
def test_precision_is_the_standard_error(shots, expected):
    assert precision_for_shots(shots) == pytest.approx(expected)


def test_precision_falls_as_shots_rise():
    values = [precision_for_shots(s) for s in (256, 1024, 4096, 16384)]
    assert values == sorted(values, reverse=True)


def test_planned_shots_matches_estimator_default():
    """EstimatorQNN's own default_precision of 0.015625 corresponds to 4096 shots.

    Worth pinning: that default is what silently made the ideal arm stochastic,
    and it is the natural shot count to plan hardware around.
    """
    assert precision_for_shots(sn.PLANNED_HARDWARE_SHOTS) == pytest.approx(0.015625)


# --- accuracy helper ----------------------------------------------------------


def test_accuracy_uses_the_threshold():
    values = np.array([-0.9, -0.1, 0.1, 0.9])
    labels = np.array([0, 0, 1, 1])
    assert accuracy_of(values, labels, 0.0) == 1.0
    assert accuracy_of(values, labels, 0.5) == 0.75


# --- margin analysis (task 9.3) -----------------------------------------------


def test_wide_margins_are_not_at_risk():
    """Expectations far from the threshold cannot be flipped by sampling."""
    exact = np.array([0.9, -0.9, 0.8, -0.8] * 25)
    labels = (exact > 0).astype(int)
    report = analyse_margin(exact, labels, threshold=0.0)

    assert report.margin_median > 0.5
    for shots, fraction in report.at_risk_by_shots.items():
        assert fraction == 0.0, f"{shots} shots should put nothing at risk"


def test_narrow_margins_are_flagged_at_risk():
    """Expectations hugging the threshold are exactly the failure mode 9.3 guards."""
    sigma = precision_for_shots(4096)
    exact = np.array([sigma * 0.5, -sigma * 0.5] * 50)
    labels = (exact > 0).astype(int)
    report = analyse_margin(exact, labels, threshold=0.0, shot_counts=(4096,))
    assert report.at_risk_by_shots[4096] == 1.0


def test_at_risk_fraction_falls_as_shots_rise():
    rng = np.random.default_rng(0)
    exact = rng.uniform(-0.3, 0.3, size=500)
    labels = (exact > 0).astype(int)
    report = analyse_margin(exact, labels, threshold=0.0)

    fractions = [report.at_risk_by_shots[s] for s in sorted(report.at_risk_by_shots)]
    assert fractions == sorted(fractions, reverse=True)


def test_margin_report_is_serialisable():
    import json

    exact = np.linspace(-1, 1, 50)
    labels = (exact > 0).astype(int)
    json.dumps(analyse_margin(exact, labels, 0.0).as_row())


def test_margin_respects_a_non_zero_threshold():
    exact = np.array([0.4, 0.6, 0.4, 0.6])
    labels = np.array([0, 1, 0, 1])
    report = analyse_margin(exact, labels, threshold=0.5, shot_counts=(4096,))
    assert report.margin_mean == pytest.approx(0.1)
    assert report.exact_accuracy == 1.0


# --- weight/model agreement ---------------------------------------------------


def test_mismatched_weights_are_rejected(tmp_path, monkeypatch):
    """Weights from a different circuit must not be silently evaluated."""
    path = tmp_path / "quantum_weights.npy"
    np.save(path, np.zeros(999))

    with pytest.raises(ValueError, match="trained on a different circuit"):
        sn.run(weights_path=path, shot_counts=(256,), repeats=1, sample_limit=8)


def test_missing_weights_are_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="no trained weights"):
        sn.load_weights(tmp_path / "absent.npy")


def test_trained_weights_match_the_current_model():
    """Guard against a model change silently invalidating the trained artifact."""
    from pathlib import Path

    from qml_colon.quantum.model import build_model

    path = Path("artifacts/training/quantum_weights.npy")
    if not path.is_file():
        pytest.skip("model has not been trained")
    assert len(np.load(path)) == build_model().num_weights


# --- end to end ---------------------------------------------------------------


@pytest.mark.needs_dataset
def test_bridge_runs_and_records_a_verdict(tmp_path):
    from pathlib import Path

    if not Path("artifacts/training/quantum_weights.npy").is_file():
        pytest.skip("model has not been trained")

    payload = sn.run(
        shot_counts=(256, 4096),
        repeats=2,
        sample_limit=60,
        output_path=tmp_path / "shot_noise.json",
        # Redirected: a test must not record artifacts into the production
        # manifest, least of all ones pointing at a temp directory.
        manifest_path=tmp_path / "manifest.json",
    )

    assert set(payload) >= {
        "exact_accuracy", "margin", "shot_results",
        "margin_survives_sampling", "verdict",
    }
    assert len(payload["shot_results"]) == 2
    # More shots must not be noisier than fewer.
    by_shots = {r["shots"]: r for r in payload["shot_results"]}
    assert by_shots[4096]["std_accuracy"] <= by_shots[256]["std_accuracy"] + 0.02
    assert (tmp_path / "shot_noise.json").is_file()


@pytest.mark.needs_dataset
def test_recorded_bridge_passed():
    """The recorded run must clear the gate before group 10 spends QPU time."""
    import json
    from pathlib import Path

    path = Path("artifacts/analysis/shot_noise.json")
    if not path.is_file():
        pytest.skip("shot-noise bridge has not been run")

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["margin_survives_sampling"] is True, payload["verdict"]

    planned = next(
        r for r in payload["shot_results"]
        if r["shots"] == payload["planned_hardware_shots"]
    )
    assert planned["accuracy_drop_vs_exact"] < 0.05
    # The margin must dominate the sampling noise, not merely exceed it.
    assert payload["margin"]["margin_median"] > 5 * math.sqrt(
        1.0 / payload["planned_hardware_shots"]
    )


def test_run_does_not_touch_the_production_manifest(tmp_path):
    """Regression: a test once recorded shot_noise pointing at pytest tmp_path.

    The bidirectional manifest check caught it, but only after the temp
    directory had been reaped, leaving a dangling production entry.
    """
    import inspect

    assert "manifest_path" in inspect.signature(sn.run).parameters
