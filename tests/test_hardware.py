"""Hardware campaign tests (tasks 10.3-10.14). Nothing here submits."""

from __future__ import annotations

import json

import numpy as np
import pytest

from qml_colon.data.splitting import SplitManifest
from qml_colon.hardware import cost as cm
from qml_colon.hardware.cost import BudgetError, CostLedger, estimate, estimate_campaign
from qml_colon.hardware.execution import (
    MITIGATED,
    UNMITIGATED,
    CampaignResult,
    JobRecord,
    mitigation_lift,
)
from qml_colon.hardware.plan import AnalysisPlan, PlanError, is_exploratory, require_predates
from qml_colon.hardware.subset import (
    EvaluationSubset,
    SubsetError,
    draw_subset,
    validate_subset,
)


@pytest.fixture
def test_pool():
    n = 200
    keys = np.array([f"t{i}" for i in range(n)], dtype=object)
    labels = np.array([i % 2 for i in range(n)])
    groups = np.array([f"test:g{i // 4}" for i in range(n)], dtype=object)
    return keys, labels, groups


@pytest.fixture
def split(test_pool):
    keys, _, groups = test_pool
    return SplitManifest(
        seed=0,
        fractions={"train": 0.7, "validation": 0.15, "test": 0.15},
        groups={
            "train": ["train:g0"],
            "validation": ["val:g0"],
            "test": sorted(set(groups.tolist())),
        },
        images={
            "train": ["a"],
            "validation": ["b"],
            "test": sorted(keys.tolist()),
        },
    )


# --- subset selection (tasks 10.5, 10.6) --------------------------------------


def test_subset_is_class_balanced(test_pool):
    keys, labels, groups = test_pool
    subset = draw_subset(keys, labels, groups, size=100, seed=1)
    assert subset.size == 100
    assert subset.class_balance == {"0": 50, "1": 50}


def test_subset_is_seeded(test_pool):
    keys, labels, groups = test_pool
    a = draw_subset(keys, labels, groups, size=40, seed=5)
    b = draw_subset(keys, labels, groups, size=40, seed=5)
    c = draw_subset(keys, labels, groups, size=40, seed=6)
    assert a.content_hash() == b.content_hash()
    assert a.content_hash() != c.content_hash()


def test_subset_larger_than_pool_is_rejected(test_pool):
    keys, labels, groups = test_pool
    with pytest.raises(SubsetError, match="holds only"):
        draw_subset(keys, labels, groups, size=9999)


def test_subset_validates_against_the_split(test_pool, split):
    keys, labels, groups = test_pool
    validate_subset(draw_subset(keys, labels, groups, size=40, seed=1), split)


def test_subset_outside_the_test_split_is_rejected(test_pool, split):
    keys, labels, groups = test_pool
    subset = draw_subset(keys, labels, groups, size=20, seed=1)
    subset.keys[0] = "not-a-test-key"
    with pytest.raises(SubsetError, match="not in the test split"):
        validate_subset(subset, split)


def test_group_shared_with_training_is_rejected(test_pool, split):
    """The leak the whole split protocol exists to prevent."""
    keys, labels, groups = test_pool
    subset = draw_subset(keys, labels, groups, size=20, seed=1)
    subset.groups[0] = "train:g0"
    with pytest.raises(SubsetError, match="would leak"):
        validate_subset(subset, split)


def test_imbalanced_subset_is_rejected(test_pool, split):
    keys, labels, groups = test_pool
    subset = draw_subset(keys, labels, groups, size=20, seed=1)
    subset.class_balance = {"0": 18, "1": 2}
    with pytest.raises(SubsetError, match="from balanced"):
        validate_subset(subset, split)


# --- freezing (task 10.7) -----------------------------------------------------


def test_frozen_subset_rejects_alteration(tmp_path, test_pool):
    keys, labels, groups = test_pool
    path = tmp_path / "subset.json"
    draw_subset(keys, labels, groups, size=20, seed=1).save(path)

    # Identical content is idempotent.
    draw_subset(keys, labels, groups, size=20, seed=1).save(path)

    with pytest.raises(SubsetError, match="refusing to overwrite"):
        draw_subset(keys, labels, groups, size=20, seed=99).save(path)


def test_subset_round_trips(tmp_path, test_pool):
    keys, labels, groups = test_pool
    path = tmp_path / "subset.json"
    original = draw_subset(keys, labels, groups, size=30, seed=2)
    original.save(path)
    assert EvaluationSubset.load(path).content_hash() == original.content_hash()


# --- cost model (tasks 10.11, 10.12) ------------------------------------------


def test_mitigated_arm_costs_more_than_unmitigated():
    """ZNE plus twirling is not 'the same experiment with a flag set'."""
    plain = estimate("unmitigated", 100, 4096, 0)
    mitigated = estimate("mitigated", 100, 4096, 2)
    assert mitigated.estimated_seconds > plain.estimated_seconds
    # Calibrated from the 2026-08-17 campaign (357s / 111s = 3.22x), not from
    # counting ZNE noise factors times twirling variants -- the provider shares
    # work across variants, so the naive 6.0x was wrong in the safe direction
    # but for the wrong reason.
    assert mitigated.multiplier == pytest.approx(cm.MEASURED_RESILIENCE_2_MULTIPLIER)
    assert mitigated.multiplier > 1.0


@pytest.mark.parametrize(
    ("arm", "level", "measured"),
    [("unmitigated", 0, 111.0), ("mitigated", 2, 357.0)],
)
def test_safety_factor_is_applied_once(arm, level, measured):
    """Each arm of the 2026-08-17 campaign is over-estimated by the factor, once.

    Version 1 compounded it for resilience 2 (1.69x): 606s for a 357s arm.
    """
    estimated = estimate(arm, 100, 4096, level).estimated_seconds
    assert estimated > measured
    assert estimated / measured == pytest.approx(cm.SAFETY_FACTOR, abs=0.03)


def test_a_mitigated_arm_fits_a_full_open_plan_allowance():
    """Under version 1 it could not: 606s against a 585s spendable ceiling."""
    from qml_colon.hardware.round2_campaign import SAFETY_SECONDS

    mitigated = estimate("mitigated", 100, 4096, 2).estimated_seconds
    assert mitigated <= cm.DEFAULT_CEILING_SECONDS - SAFETY_SECONDS


def test_cost_scales_with_shots_and_samples():
    small = estimate("a", 50, 1024, 0)
    more_shots = estimate("a", 50, 4096, 0)
    more_samples = estimate("a", 200, 1024, 0)
    assert more_shots.estimated_seconds > small.estimated_seconds
    assert more_samples.estimated_seconds > small.estimated_seconds


def test_unknown_resilience_level_rejected():
    with pytest.raises(BudgetError, match="unknown resilience level"):
        estimate("a", 10, 100, 7)


def test_ledger_withholds_a_breaching_submission():
    ledger = CostLedger(ceiling_seconds=10.0)
    with pytest.raises(BudgetError) as excinfo:
        ledger.check(estimate("mitigated", 1000, 8192, 2))
    message = str(excinfo.value)
    assert "withholding" in message
    assert "ceiling" in message
    assert "preserved" in message


def test_ledger_accumulates_and_tracks_remaining():
    ledger = CostLedger(ceiling_seconds=100.0)
    ledger.record("job-1", "unmitigated", 30.0)
    ledger.record("job-2", "mitigated", 45.0)
    assert ledger.consumed_seconds == 75.0
    assert ledger.remaining_seconds == 25.0
    assert len(ledger.entries) == 2
    assert ledger.entries[-1]["cumulative_seconds"] == 75.0


def test_ledger_round_trips(tmp_path):
    ledger = CostLedger(ceiling_seconds=600.0)
    ledger.record("job-1", "unmitigated", 12.5)
    ledger.save(tmp_path / "ledger.json")
    assert CostLedger.load(tmp_path / "ledger.json").consumed_seconds == 12.5


def test_missing_ledger_starts_empty(tmp_path):
    assert CostLedger.load(tmp_path / "absent.json").consumed_seconds == 0.0


def test_affordable_shots_flags_what_fits():
    # Chosen so the ceiling binds somewhere in the candidate range under the
    # calibrated model; the point is that the flag tracks the estimate.
    rows = cm.affordable_shots(100, ceiling_seconds=200.0)
    assert any(r["fits_budget"] for r in rows), "some option must fit"
    assert any(not r["fits_budget"] for r in rows), "the ceiling must bind somewhere"
    for row in rows:
        assert row["fits_budget"] == (row["estimated_seconds"] <= 200.0)


def test_campaign_estimate_sums_both_arms():
    estimates, total = estimate_campaign(100, 4096)
    assert len(estimates) == 2
    assert total == pytest.approx(sum(e.estimated_seconds for e in estimates))


# --- pre-declared plan (task 10.14) -------------------------------------------


def test_plan_records_arms_metric_and_threshold(tmp_path):
    plan = AnalysisPlan()
    path = plan.save(tmp_path / "plan.json")
    loaded = AnalysisPlan.load(path)
    assert loaded.primary_metric == "accuracy"
    assert loaded.significance_threshold == 0.05
    assert set(loaded.arms) >= {"ideal", "unmitigated", "mitigated"}
    assert loaded.declared_at


def test_plan_refuses_to_be_redeclared(tmp_path):
    path = tmp_path / "plan.json"
    AnalysisPlan().save(path)
    with pytest.raises(PlanError, match="already exists"):
        AnalysisPlan().save(path)


def test_missing_plan_is_reported(tmp_path):
    with pytest.raises(PlanError, match="no pre-declared analysis plan"):
        AnalysisPlan.load(tmp_path / "absent.json")


def test_plan_must_predate_results():
    plan = AnalysisPlan(declared_at="2026-08-17T12:00:00+00:00")
    require_predates(plan, "2026-08-17T13:00:00+00:00")  # fine
    require_predates(plan, None)  # no results yet

    with pytest.raises(PlanError, match="does not precede"):
        require_predates(plan, "2026-08-17T11:00:00+00:00")


def test_undeclared_analyses_are_exploratory():
    plan = AnalysisPlan()
    assert is_exploratory("some_post_hoc_metric", plan) is True
    assert is_exploratory(plan.primary_metric, plan) is False


# --- arm pairing (task 10.13) -------------------------------------------------


def _campaign(unmitigated=None, mitigated=None) -> CampaignResult:
    result = CampaignResult(backend="fake", shots=4096, n_samples=4)
    for arm, level, values in (
        (UNMITIGATED, 0, unmitigated),
        (MITIGATED, 2, mitigated),
    ):
        result.jobs.append(
            JobRecord(
                arm=arm, resilience_level=level,
                job_id="j" if values else None, backend="fake",
                shots=4096, n_samples=4,
                status="DONE" if values else "FAILED",
            )
        )
        if values:
            result.expectations[arm] = values
    return result


def test_paired_arms_yield_a_lift():
    labels = np.array([1, 1, 0, 0])
    result = _campaign(unmitigated=[0.1, -0.2, -0.3, 0.4], mitigated=[0.5, 0.6, -0.7, -0.8])
    report = mitigation_lift(result, labels, threshold=0.0)

    assert report["paired"] is True
    assert report["mitigated_accuracy"] == 1.0
    assert report["lift"] == pytest.approx(0.5)


def test_unpaired_arms_refuse_a_lift():
    """A surviving arm may be reported alone, never as a mitigation measurement."""
    labels = np.array([1, 1, 0, 0])
    result = _campaign(unmitigated=[0.1, 0.2, -0.3, -0.4], mitigated=None)
    report = mitigation_lift(result, labels, threshold=0.0)

    assert report["paired"] is False
    assert report["surviving_arms"] == [UNMITIGATED]
    assert "refusing" in report["note"]
    assert "lift" not in report


def test_campaign_reports_pairing_state():
    assert _campaign([0.1], [0.2]).paired() is True
    assert _campaign([0.1], None).paired() is False
    assert _campaign(None, None).paired() is False


def test_job_record_success_requires_both_status_and_id():
    assert JobRecord(
        arm="a", resilience_level=0, job_id="x", backend="b", shots=1, n_samples=1,
        status="DONE",
    ).succeeded is True
    assert JobRecord(
        arm="a", resilience_level=0, job_id=None, backend="b", shots=1, n_samples=1,
        status="DONE",
    ).succeeded is False


# --- recorded dry run ---------------------------------------------------------


@pytest.mark.needs_dataset
def test_recorded_dry_run_spent_nothing():
    from pathlib import Path

    path = Path("artifacts/hardware/campaign.json")
    if not path.is_file():
        pytest.skip("campaign has not been planned")

    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["submitted"]:
        pytest.skip("campaign has been submitted; this test covers the dry run")

    assert all(job["status"] == "planned" for job in payload["jobs"])
    assert all(job["job_id"] is None for job in payload["jobs"])
    assert payload["estimates"], "a dry run must still produce cost estimates"

    ledger = Path("artifacts/hardware/cost_ledger.json")
    if ledger.is_file():
        assert json.loads(ledger.read_text(encoding="utf-8"))["consumed_seconds"] == 0.0


def test_cost_model_is_calibrated_not_guessed():
    """Regression guard on a 13.3x underestimate that nearly blew the budget.

    The first campaign was estimated at 35.1s and consumed 468s. A cost gate
    that underestimates is worse than no gate: it grants false confidence.
    The model must now over-estimate that same campaign.
    """
    _, total = estimate_campaign(100, 4096)
    assert total > 468.0, "the model must not under-predict the measured campaign"
    assert cm.SAFETY_FACTOR > 1.0
