"""The circuit drawings are read from the circuit, and agree with the coverage analysis."""

from __future__ import annotations

import pytest

from qml_colon.analysis import figures_round2 as fr
from qml_colon.quantum import coverage
from qml_colon.quantum.provenance import ROUND1_CONFIG

ROUND2 = ROUND1_CONFIG.__class__(**{**ROUND1_CONFIG.__dict__, "observable_qubit": 7,
                                    "ansatz_reps": 3})


@pytest.mark.parametrize(("config", "inputs", "weights", "cx", "columns"),
                         [(ROUND1_CONFIG, 8, 24, 14, 1 + 2 * 8 + 1),
                          (ROUND2, 8, 32, 21, 1 + 3 * 8 + 1)])
def test_every_gate_of_the_circuit_is_drawn(config, inputs, weights, cx, columns):
    gates, n_qubits, n_columns = fr.circuit_gates(config)
    kinds = [g["kind"] for g in gates]
    assert (kinds.count("input"), kinds.count("weight"), kinds.count("cx")) == (inputs, weights, cx)
    assert n_qubits == 8 and n_columns == columns


def test_the_ladder_is_drawn_as_a_staircase():
    gates, _, _ = fr.circuit_gates(ROUND1_CONFIG)
    ladder = [g for g in gates if g["kind"] == "cx"][:7]
    assert [g["qubits"] for g in ladder] == [[i, i + 1] for i in range(7)]
    assert [g["col"] for g in ladder] == list(range(ladder[0]["col"], ladder[0]["col"] + 7))


@pytest.mark.parametrize("config", [ROUND1_CONFIG, ROUND2])
def test_greyed_gates_are_exactly_those_outside_the_light_cone(config):
    cov = coverage.analyse(config)
    gates = fr.mark_live(fr.circuit_gates(config)[0], cov)
    live = {k: sum(g["live"] for g in gates if g["kind"] == k) for k in ("input", "weight", "cx")}
    assert live == {"input": len(cov.features_seen), "weight": len(cov.live_weights),
                    "cx": len(cov.live_two_qubit)}


def test_round_one_sees_three_inputs_round_two_all_eight():
    one = fr.mark_live(fr.circuit_gates(ROUND1_CONFIG)[0], coverage.analyse(ROUND1_CONFIG))
    two = fr.mark_live(fr.circuit_gates(ROUND2)[0], coverage.analyse(ROUND2))
    assert sorted(g["index"] for g in one if g["kind"] == "input" and g["live"]) == [0, 1, 2]
    assert all(g["live"] for g in two if g["kind"] in ("input", "cx"))


def _run(job, when, arm="unmitigated", layout=(0, 1, 2), retention=0.5):
    return ({"job_id": job, "submitted_at": when, "layout": list(layout),
             "account_profile": "default"},
            {"signal_retention": retention, "mean_abs_deviation": 0.1})


def test_hardware_runs_are_in_submission_order_and_never_counted_twice():
    p1, d1 = _run("a", "2026-10-07T21:31:00", layout=(55, 59, 94), retention=0.85)
    p2, d2 = _run("b", "2026-10-08T12:47:00", retention=0.43)
    p3, d3 = _run("c", "2026-10-08T12:32:00", arm="mitigated", retention=0.5)
    analysis = {"round2": [{
        "dataset": "lc25000",
        "deviations": {"unmitigated": d1, "mitigated": d3},
        "arm_provenance": {"unmitigated": p1, "mitigated": p3},
        "same_qubit_control": {"exploratory": True, "provenance": p2, "deviation": d2},
        "diagnostics": [{"question": "mitigation-or-qubits", "provenance": p2, "deviation": d2}],
    }]}
    runs = fr.hardware_runs(analysis)
    assert [r["job_id"] for r in runs] == ["a", "c", "b"]
    assert runs[0]["chain"] == "qubits 55–94"


@pytest.mark.parametrize(("retention", "fragment"),
                         [(0.85, "qubits a circuit lands on"), (0.45, "worse day"),
                          (0.65, "where the circuit lands")])
def test_the_hardware_lesson_follows_the_declared_rule(retention, fragment):
    runs = [{"extra": "qubits-or-day check", "retention": retention}]
    assert fragment in fr._hardware_lesson(runs)


def test_without_the_check_the_lesson_claims_neither():
    assert "where the circuit lands" in fr._hardware_lesson([])
