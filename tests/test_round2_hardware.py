"""Round-2 hardware: priority, plan, live ceiling, deviation measures.

Submission itself needs IBM and spends QPU time, so it is not exercised here;
everything that decides what is submitted, and how results are read, is.
"""

from __future__ import annotations

import numpy as np
import pytest

from qml_colon.analysis.round2_hardware import deviation_summary
from qml_colon.hardware import round2_campaign as rc
from qml_colon.hardware.execution import ARMS


def test_priority_is_design_r11_as_amended():
    assert rc.PRIORITY == (
        ("lc25000", "unmitigated"),
        ("nct-crc", "unmitigated"),
        ("lc25000", "mitigated"),
        ("nct-crc", "mitigated"),
    )


def test_each_account_has_its_own_ledger(tmp_path):
    """Allowances are per account; one ledger per account keeps them unpooled."""
    assert rc.ledger_path(tmp_path, None).name == "cost_ledger.json"
    assert rc.ledger_path(tmp_path, "default").name == "cost_ledger.json"
    assert rc.ledger_path(tmp_path, "teammate").name == "cost_ledger_teammate.json"
    assert rc.ledger_artifact("teammate") != rc.ledger_artifact(None)


def test_mitigation_plan_states_its_hypotheses_before_results():
    plan = rc.make_mitigation_plan()
    assert plan.arms == ["unmitigated", "mitigated"]
    assert any("0.0282 -> 0.0182" in h for h in plan.hypotheses)
    assert any("confound" in n for n in plan.notes)


def test_mitigation_plan_is_declared_once(tmp_path, monkeypatch):
    from qml_colon.hardware.plan import PlanError

    monkeypatch.setattr(rc, "Manifest", lambda *a, **k: _NullManifest())
    first = rc.declare_mitigation_plan(tmp_path)
    assert rc.declare_mitigation_plan(tmp_path).declared_at == first.declared_at
    with pytest.raises(PlanError):
        rc.make_mitigation_plan().save(rc.hardware_dir(tmp_path) / rc.MITIGATION_PLAN)


class _NullManifest:
    def record_artifact(self, *a, **k):
        pass

    def save(self):
        pass


def test_a_dry_run_cannot_touch_a_submitted_record():
    """A dry run once deleted the record of a withheld submission (2026-10-08)."""
    real = rc.campaign_name("lc", "mitigated", submit=True)
    dry = rc.campaign_name("lc", "mitigated", submit=False)
    assert real == ("campaign_lc_mitigated.json", "r2_lc_hardware_mitigated")
    assert dry[0] != real[0] and dry[1] != real[1]


def test_a_paired_control_never_replaces_its_arm():
    arm = rc.campaign_name("nct", "unmitigated", submit=True)
    control = rc.campaign_name("nct", "unmitigated", submit=True, control=True)
    assert control == ("control_nct_unmitigated.json", "r2_nct_hardware_unmitigated_control")
    assert control[0] != arm[0] and not control[0].startswith("campaign_")
    assert rc.campaign_name("nct", "unmitigated", submit=False, control=True)[0].endswith(
        ".dryrun.json")


def test_a_control_takes_the_mitigated_arms_qubits(tmp_path):
    import json as _json

    out = rc.hardware_dir(tmp_path)
    out.mkdir(parents=True)
    with pytest.raises(rc.Round2HardwareError, match="no recorded layout"):
        rc.paired_layout(tmp_path, "nct")
    (out / "campaign_nct_mitigated.json").write_text(_json.dumps({"layout": [5, 6, 7]}))
    assert rc.paired_layout(tmp_path, "nct") == [5, 6, 7]


def test_physical_layout_reads_the_transpiled_placement():
    from qiskit import QuantumCircuit, transpile
    from qiskit.providers.fake_provider import GenericBackendV2

    circuit = QuantumCircuit(3)
    circuit.cx(0, 1)
    circuit.cx(1, 2)
    backend = GenericBackendV2(num_qubits=5, coupling_map=[[0, 1], [1, 2], [2, 3], [3, 4]],
                               seed=1)
    placed = transpile(circuit, backend=backend, initial_layout=[4, 3, 2], seed_transpiler=1)
    assert rc.physical_layout(placed) == [4, 3, 2]
    assert rc.physical_layout(circuit) is None


def test_run_arm_takes_an_account_and_a_pinned_device():
    import inspect

    params = inspect.signature(rc.run_arm).parameters
    assert params["account"].default is None
    assert params["backend_name"].default is None
    assert params["initial_layout"].default is None
    assert params["control"].default is False


def test_lc25000_reuses_round_1_frozen_subset():
    """Same samples as round 1, so the two rounds compare directly."""
    assert rc.DATASETS["lc25000"]["subset"] == "artifacts/analysis/evaluation_subset.json"


def test_nct_subset_is_round_2_specific():
    assert rc.DATASETS["nct-crc"]["subset"].startswith("artifacts/round2/")


def test_every_priority_arm_exists():
    known = {arm for arm, _ in ARMS}
    assert {arm for _, arm in rc.PRIORITY} <= known


def test_plan_states_the_light_cone_hypothesis():
    plan = rc.make_plan()
    assert plan.arms == ["ideal", "unmitigated", "mitigated"]
    assert any("light cone" in h for h in plan.hypotheses)


def test_plan_is_timestamped_when_built_not_when_imported():
    import time

    first = rc.make_plan().declared_at
    time.sleep(1.1)
    assert rc.make_plan().declared_at != first


def test_live_ceiling_cannot_exceed_what_ibm_reports(monkeypatch, tmp_path):
    """The ceiling is consumed-so-far plus live remaining, less a margin."""
    from qml_colon.hardware.cost import CostLedger

    ledger = CostLedger(ceiling_seconds=600.0)
    remaining = 100.0
    ledger.ceiling_seconds = ledger.consumed_seconds + max(0.0, remaining - rc.SAFETY_SECONDS)
    assert ledger.remaining_seconds == pytest.approx(remaining - rc.SAFETY_SECONDS)


def test_run_campaign_runs_only_the_requested_arm():
    """The arms parameter is what makes R11's priority order possible."""
    import inspect

    from qml_colon.hardware import execution

    params = inspect.signature(execution.run_campaign).parameters
    assert "arms" in params and params["arms"].default == ARMS


# --- deviation measures -----------------------------------------------------------------


def test_identical_values_deviate_by_nothing():
    v = np.array([0.4, -0.3, 0.2, -0.1])
    d = deviation_summary(v, v, 0.0)
    assert d["signal_retention"] == pytest.approx(1.0)
    assert d["mean_abs_deviation"] == 0.0
    assert d["disagreements"] == 0
    assert d["correlation_with_ideal"] == pytest.approx(1.0)


def test_a_threshold_crossing_is_a_disagreement():
    ideal = np.array([0.4, -0.3, 0.1, -0.05])
    hardware = np.array([0.38, -0.25, -0.02, -0.06])
    d = deviation_summary(ideal, hardware, 0.0)
    assert d["disagreements"] == 1
    assert d["max_abs_deviation"] == pytest.approx(0.12)


def test_shrinkage_without_crossing_is_not_a_disagreement():
    """Noise pulls values toward zero; that alone changes no prediction."""
    ideal = np.array([0.8, -0.8, 0.6, -0.6])
    d = deviation_summary(ideal, ideal * 0.5, 0.0)
    assert d["signal_retention"] == pytest.approx(0.5)
    assert d["disagreements"] == 0
    assert d["mean_abs_deviation"] > 0


def test_an_offset_moves_decisions_one_way_only():
    """Decay toward |0> adds to <Z>: values near the threshold cross upward, never down."""
    ideal = np.array([0.6, -0.6, -0.05, -0.04, 0.5, -0.5])
    hardware = 0.5 * ideal + 0.06
    d = deviation_summary(ideal, hardware, 0.0)
    assert d["fit_slope"] == pytest.approx(0.5)
    assert d["fit_offset"] == pytest.approx(0.06)
    assert (d["flips_up"], d["flips_down"]) == (2, 0)
    assert d["disagreements"] == 2


def test_calibrated_accuracy_uses_the_given_threshold():
    from qml_colon.analysis.round2_hardware import calibrated_accuracy

    labels = np.array([1, 0, 1, 0])
    values = {"ideal": np.array([-0.05, -0.2, 0.3, -0.3])}
    assert calibrated_accuracy(values, labels, 0.0)["ideal"] == 0.75
    assert calibrated_accuracy(values, labels, -0.1)["ideal"] == 1.0


def test_mitigation_summary_reports_the_reduction():
    from qml_colon.analysis.round2_hardware import mitigation_summary

    ideal = np.array([0.6, -0.6, 0.5, -0.5, 0.4, -0.4])
    labels = np.array([1, 0, 1, 0, 1, 0])
    groups = np.array(["a", "b", "c", "d", "e", "f"], dtype=object)
    unmitigated = ideal * 0.8  # shrunk toward zero by noise
    mitigated = ideal * 0.95
    m = mitigation_summary(ideal, unmitigated, mitigated, labels, groups, 0.0)
    assert m["mean_abs_deviation_unmitigated"] == pytest.approx(0.1)
    assert m["mean_abs_deviation_mitigated"] == pytest.approx(0.025)
    assert m["relative_reduction"] == pytest.approx(0.75)
    assert m["accuracy_difference"] == 0.0
    assert m["conclusive"] is False


def test_a_planned_control_is_preferred_to_an_exploratory_one(tmp_path):
    import json as _json

    from qml_colon.analysis.round2_hardware import same_qubit_control

    out = rc.hardware_dir(tmp_path)
    out.mkdir(parents=True)
    assert same_qubit_control(tmp_path, "nct") is None
    (out / "diagnostic_nct_layout_control.json").write_text(_json.dumps({"k": "diag"}))
    assert same_qubit_control(tmp_path, "nct") == ({"k": "diag"}, True)
    (out / "control_nct_unmitigated.json").write_text(_json.dumps({"k": "planned"}))
    assert same_qubit_control(tmp_path, "nct") == ({"k": "planned"}, False)


def test_arm_provenance_defaults_to_the_primary_account():
    from qml_colon.analysis.round2_hardware import arm_provenance

    payload = {"backend": "ibm_kingston",
               "jobs": [{"arm": "unmitigated", "job_id": "j1", "submitted_at": "t0",
                         "completed_at": "t1", "qpu_seconds": 110.0}]}
    row = arm_provenance(payload, "unmitigated")
    assert row["account_profile"] == "default"
    assert row["job_id"] == "j1" and row["qpu_seconds"] == 110.0


# --- QPU usage accounting -------------------------------------------------------------


class _Job:
    """Stand-in with the accessor shapes qiskit-ibm-runtime 0.45 returned."""

    def __init__(self, usage=None, metrics=None, usage_raises=False):
        self._usage, self._metrics, self._raises = usage, metrics, usage_raises

    def usage(self):
        if self._raises:
            raise RuntimeError("not available")
        return self._usage

    def metrics(self):
        return self._metrics

    @property
    def usage_estimation(self):  # a property, as in 0.45 -- calling it raises
        return {"quantum_seconds": 999}


def test_usage_read_from_job_usage():
    from qml_colon.hardware.execution import _usage_seconds

    assert _usage_seconds(_Job(usage=110)) == 110.0


def test_usage_read_from_nested_metrics_when_usage_fails():
    """The exact payload shape IBM returned for the round-2 jobs."""
    from qml_colon.hardware.execution import _usage_seconds

    metrics = {"bss": {"seconds": 110},
               "usage": {"quantum_seconds": 110, "seconds": 110, "status": "complete"}}
    assert _usage_seconds(_Job(metrics=metrics, usage_raises=True)) == 110.0


def test_usage_is_none_when_nothing_reports_it():
    from qml_colon.hardware.execution import _usage_seconds

    assert _usage_seconds(_Job(metrics={"caller": "x"}, usage_raises=True)) is None
