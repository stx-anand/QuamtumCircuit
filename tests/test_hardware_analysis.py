"""Ideal-versus-hardware analysis tests (group 11)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from qml_colon.analysis.hardware_analysis import (
    AnalysisError,
    compare_arms,
    paired_group_test,
)
from qml_colon.hardware.plan import AnalysisPlan


@pytest.fixture
def plan():
    return AnalysisPlan()


def make_case(n_groups: int = 40, per_group: int = 3, seed: int = 0):
    rng = np.random.default_rng(seed)
    labels, groups = [], []
    for g in range(n_groups):
        for _ in range(per_group):
            labels.append(int(rng.integers(0, 2)))
            groups.append(f"g{g}")
    labels = np.array(labels)
    groups = np.array(groups, dtype=object)
    # Expectation values that classify correctly when signed by the label.
    values = np.where(labels == 1, 0.6, -0.6)
    return labels, values, groups


# --- paired test (task 11.5) --------------------------------------------------


def test_identical_arms_yield_zero_difference():
    labels, values, groups = make_case()
    difference, low, high, p_value, n_groups = paired_group_test(
        labels, values, values.copy(), groups, 0.0, n_boot=200, seed=1
    )
    assert difference == 0.0
    assert low == 0.0 and high == 0.0
    assert p_value == pytest.approx(1.0)
    assert n_groups == 40


def test_a_large_consistent_difference_is_detected():
    labels, good, groups = make_case()
    bad = -good  # every prediction inverted
    difference, low, high, p_value, _ = paired_group_test(
        labels, good, bad, groups, 0.0, n_boot=400, seed=1
    )
    assert difference == pytest.approx(-1.0)
    assert high < 0.0, "an all-wrong arm must not have an interval spanning zero"
    assert p_value < 0.05


def test_bootstrap_is_seeded():
    labels, values, groups = make_case()
    noisy = values.copy()
    noisy[:5] = -noisy[:5]
    a = paired_group_test(labels, values, noisy, groups, 0.0, n_boot=200, seed=7)
    b = paired_group_test(labels, values, noisy, groups, 0.0, n_boot=200, seed=7)
    assert a == b


def test_pairing_uses_the_same_group_draw():
    """A paired test must be tighter than treating the arms as independent.

    Both arms wrong on the *same* groups is a smaller real difference than the
    same marginal accuracies achieved on different groups.
    """
    labels, values, groups = make_case(n_groups=30, per_group=4)
    shared = values.copy()
    shared[:8] = -shared[:8]  # both arms fail on the same samples
    difference, low, high, _, _ = paired_group_test(
        labels, shared, shared, groups, 0.0, n_boot=300, seed=2
    )
    assert difference == 0.0
    assert high - low == 0.0, "identical arms must show no paired spread"


# --- verdict labelling (task 11.6) --------------------------------------------


def test_small_difference_is_labelled_inconclusive(plan):
    labels, values, groups = make_case(n_groups=30, per_group=3)
    nudged = values.copy()
    nudged[0] = -nudged[0]  # one sample differs

    comparison = compare_arms(
        "a", "b", labels, values, nudged, groups, plan, 0.0, n_boot=400, seed=3
    )
    assert comparison.conclusive is False
    assert "INCONCLUSIVE" in comparison.verdict
    assert "not distinguishable from zero" in comparison.verdict


def test_clear_difference_is_labelled_conclusive(plan):
    labels, good, groups = make_case()
    comparison = compare_arms(
        "good", "bad", labels, good, -good, groups, plan, 0.0, n_boot=400, seed=3
    )
    assert comparison.conclusive is True
    assert "INCONCLUSIVE" not in comparison.verdict
    assert "lower" in comparison.verdict


def test_comparison_row_is_serialisable(plan):
    labels, values, groups = make_case()
    row = compare_arms(
        "a", "b", labels, values, values.copy(), groups, plan, 0.0, n_boot=100
    ).as_row()
    json.dumps(row)
    for field in ("difference", "ci_low", "ci_high", "p_value", "n_groups", "conclusive"):
        assert field in row


def test_comparison_reports_group_count_not_sample_count(plan):
    """Design D7: the honest denominator is groups, not images."""
    labels, values, groups = make_case(n_groups=25, per_group=8)
    comparison = compare_arms(
        "a", "b", labels, values, values.copy(), groups, plan, 0.0, n_boot=100
    )
    assert comparison.n_groups == 25
    assert len(labels) == 200


# --- unpaired arms (task 11.4) ------------------------------------------------


def test_mismatched_arm_lengths_are_rejected(plan):
    labels, values, groups = make_case()
    with pytest.raises(AnalysisError, match="different sample counts"):
        compare_arms("a", "b", labels, values, values[:-5], groups, plan, 0.0)


# --- recorded analysis --------------------------------------------------------


@pytest.mark.needs_dataset
def test_recorded_analysis_is_complete():
    from pathlib import Path

    path = Path("artifacts/analysis/hardware_analysis.json")
    if not path.is_file():
        pytest.skip("hardware analysis has not been run")

    payload = json.loads(path.read_text(encoding="utf-8"))
    arms = {a["arm"] for a in payload["arms"]}
    assert {"ideal", "unmitigated", "mitigated"} <= arms

    # Every arm must carry a group-level interval, never a per-image one.
    for arm in payload["arms"]:
        assert "accuracy" in arm["intervals"]
        assert arm["n_groups"] < arm["n_samples"], (
            "groups must be fewer than samples, or the grouping is not doing anything"
        )

    # Per-sample table covers every evaluated sample with its deviation.
    assert len(payload["per_sample"]) == payload["arms"][0]["n_samples"]
    assert "unmitigated_deviation" in payload["per_sample"][0]

    # Transpilation is reported as single-arm, non-comparable (task 11.8).
    assert payload["transpilation"]["arms_with_hardware_data"] == ["conventional"]
    assert "cannot be compared" in payload["transpilation"]["note"]


@pytest.mark.needs_dataset
def test_recorded_comparisons_are_labelled():
    from pathlib import Path

    path = Path("artifacts/analysis/hardware_analysis.json")
    if not path.is_file():
        pytest.skip("hardware analysis has not been run")

    payload = json.loads(path.read_text(encoding="utf-8"))
    for row in payload["comparisons"]:
        assert "verdict" in row or "note" in row
        if "conclusive" in row and not row["conclusive"]:
            assert "INCONCLUSIVE" in row["verdict"]
