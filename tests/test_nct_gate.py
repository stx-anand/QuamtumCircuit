"""Day-1 gate decision logic.

The gate decides whether the NCT-CRC arm proceeds. Its rule is pre-declared, so
these tests pin both the rule and the fact that a failing gate reports cleanly
rather than raising.
"""

from __future__ import annotations

import json

import pytest

from qml_colon.analysis.metrics import Interval, MetricSet
from qml_colon.analysis.nct_gate import (
    GATE_METRIC,
    GATE_THRESHOLD,
    MAJORITY_RATE,
    GateError,
    report,
    verdict,
)


def arm(name: str, balanced: float, n: int = 1974) -> MetricSet:
    return MetricSet(
        arm=name,
        n_samples=n,
        n_groups=n,
        accuracy=balanced,
        balanced_accuracy=balanced,
        precision=balanced,
        recall=balanced,
        f1=balanced,
        roc_auc=balanced,
        confusion_matrix=[[700, 41], [100, 1133]],
        intervals={GATE_METRIC: Interval(balanced - 0.02, balanced + 0.02)},
    )


# --- the rule itself ---------------------------------------------------------


def test_the_rule_is_balanced_accuracy_not_accuracy():
    """Accuracy would let a 62% majority-class guesser look respectable."""
    assert GATE_METRIC == "balanced_accuracy"


def test_threshold_sits_well_above_the_majority_rate():
    assert GATE_THRESHOLD > MAJORITY_RATE + 0.2


def test_majority_rate_matches_the_holdout_class_balance():
    assert pytest.approx(1233 / 1974, abs=1e-9) == MAJORITY_RATE


# --- pass and fail -----------------------------------------------------------


def test_passes_when_any_arm_clears_the_bar():
    d = verdict([arm("logistic_regression", 0.91), arm("svm_rbf", 0.88)])
    assert d["passed"] is True
    assert d["best_arm"] == "logistic_regression"
    assert d["best_value"] == pytest.approx(0.91)


def test_stops_when_every_arm_is_below_the_bar():
    d = verdict([arm("logistic_regression", 0.80), arm("svm_rbf", 0.8499)])
    assert d["passed"] is False
    assert d["best_arm"] == "svm_rbf"


def test_exactly_at_the_threshold_passes():
    """The declared rule is >=, so the boundary must not silently fail."""
    assert verdict([arm("svm_rbf", GATE_THRESHOLD)])["passed"] is True


def test_just_below_the_threshold_stops():
    assert verdict([arm("svm_rbf", GATE_THRESHOLD - 1e-6)])["passed"] is False


def test_a_failing_gate_returns_rather_than_raising():
    """A STOP is a result to write up, not an exception to crash on."""
    d = verdict([arm("logistic_regression", 0.51)])
    assert d["passed"] is False
    assert "STOP" in report(d)


def test_no_arms_is_an_error_not_a_verdict():
    with pytest.raises(GateError, match="no baseline arms"):
        verdict([])


# --- degenerate classifiers --------------------------------------------------


def test_near_chance_arms_are_flagged():
    d = verdict([arm("logistic_regression", 0.93), arm("mlp", 0.50)])
    assert d["degenerate_arms"] == ["mlp"]
    # The pass still stands, but the warning must be visible.
    assert d["passed"] is True
    assert "near-chance" in report(d)


def test_healthy_arms_are_not_flagged():
    assert verdict([arm("svm_rbf", 0.9), arm("mlp", 0.88)])["degenerate_arms"] == []


# --- the decision record -----------------------------------------------------


def test_decision_records_the_rule_it_applied():
    """The artifact must be self-describing; a bare boolean is not auditable."""
    d = verdict([arm("svm_rbf", 0.9)])
    assert d["metric"] == GATE_METRIC
    assert d["threshold"] == GATE_THRESHOLD
    assert d["rationale"]
    assert d["n_test_samples"] == 1974


def test_decision_is_json_serialisable():
    json.dumps(verdict([arm("svm_rbf", 0.9), arm("mlp", 0.5)]))


def test_decision_reports_every_arm_not_only_the_winner():
    d = verdict([arm("logistic_regression", 0.9), arm("svm_rbf", 0.7), arm("mlp", 0.5)])
    assert set(d["arms"]) == {"logistic_regression", "svm_rbf", "mlp"}


def test_the_interval_is_rendered_not_crashed_on():
    """Interval is a dataclass, not a tuple -- it must be read by field."""
    text = report(verdict([arm("svm_rbf", 0.9379)]))
    assert "0.9179" in text and "0.9579" in text


def test_a_straddling_interval_is_called_out():
    """Point estimate above, lower bound below: say so rather than imply certainty."""
    text = report(verdict([arm("svm_rbf", GATE_THRESHOLD + 0.01)]))
    assert "straddles the threshold" in text


def test_a_clear_interval_is_not_hedged():
    text = report(verdict([arm("svm_rbf", 0.95)]))
    assert "straddles the threshold" not in text


def test_report_states_the_threshold_and_the_holdout_size():
    text = report(verdict([arm("svm_rbf", 0.9)]))
    assert "0.85" in text
    assert "1974" in text
    assert "PASS" in text
