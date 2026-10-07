"""Round-2 protocol: selection rule, declared rules, candidate sets.

The selection rule decides which configuration gets the single test evaluation,
so it is tested as a pure function against every tie-break in design R3.
"""

from __future__ import annotations

import json

import pytest

from qml_colon import round2
from qml_colon.round2 import (
    STAGE_A,
    STAGE_B,
    TIE_BAND,
    Candidate,
    Round2Error,
    all_candidates,
    declare_rules,
    select_configuration,
    trig_basis,
)


def row(tag, score, two_qubit=14, weights=24, fm=1):
    return {"tag": tag, "score": score, "two_qubit": two_qubit, "weights": weights,
            "feature_map_reps": fm}


# --- R3 ------------------------------------------------------------------------------


def test_clear_winner_is_chosen():
    d = select_configuration([row("a", 0.90), row("b", 0.95), row("c", 0.80)])
    assert d["chosen"] == "b"
    assert d["tied"] == ["b"]


def test_tie_band_is_the_declared_one():
    assert TIE_BAND == 0.005


def test_within_the_band_the_cheaper_circuit_wins():
    rows = [row("deep", 0.950, two_qubit=28), row("shallow", 0.947, two_qubit=7)]
    assert select_configuration(rows)["chosen"] == "shallow"


def test_just_outside_the_band_the_better_score_wins():
    rows = [row("deep", 0.950, two_qubit=28), row("shallow", 0.944, two_qubit=7)]
    assert select_configuration(rows)["chosen"] == "deep"


def test_then_fewest_weights():
    rows = [row("a", 0.95, two_qubit=14, weights=32), row("b", 0.95, two_qubit=14, weights=16)]
    assert select_configuration(rows)["chosen"] == "b"


def test_then_lower_feature_map_reps():
    rows = [row("a", 0.95, fm=2), row("b", 0.95, fm=1)]
    assert select_configuration(rows)["chosen"] == "b"


def test_selection_is_order_independent():
    rows = [row("a", 0.91), row("b", 0.93, two_qubit=7), row("c", 0.932, two_qubit=21)]
    assert select_configuration(rows)["chosen"] == select_configuration(rows[::-1])["chosen"]


def test_no_rows_is_an_error():
    with pytest.raises(Round2Error):
        select_configuration([])


# --- candidates ----------------------------------------------------------------------


def test_stage_a_is_every_readout_at_round_1_reps():
    assert [c.observable_qubit for c in STAGE_A] == list(range(8))
    assert {(c.feature_map_reps, c.ansatz_reps) for c in STAGE_A} == {(1, 2)}


def test_stage_b_is_qubit_7_over_the_reps_grid():
    assert {c.observable_qubit for c in STAGE_B} == {7}
    assert {(c.feature_map_reps, c.ansatz_reps) for c in STAGE_B} == {
        (1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)
    }


def test_shared_candidate_is_screened_once():
    tags = [c.tag for c in all_candidates()]
    assert len(tags) == len(set(tags)) == 13


def test_every_stage_b_candidate_has_complete_coverage():
    """R1: selection only ever considers readouts that see every input."""
    from qml_colon.quantum.coverage import analyse

    for c in STAGE_B:
        assert analyse(c.config(), include_gates=False).complete, c.tag


def test_candidate_tag_round_trips_its_config():
    c = Candidate(2, 3, 7)
    assert c.tag == "fm2a3q7"
    assert (c.config().feature_map_reps, c.config().ansatz_reps,
            c.config().observable_qubit) == (2, 3, 7)


# --- the rules record --------------------------------------------------------------------


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    (tmp_path / "artifacts").mkdir()
    monkeypatch.setattr(round2, "default_manifest_path",
                        lambda root: tmp_path / "artifacts" / "manifest" / "manifest.json")
    return tmp_path


def test_rules_are_declared_once_with_a_timestamp(sandbox):
    first = declare_rules(root=sandbox)
    second = declare_rules(root=sandbox)
    assert first["declared_at"] == second["declared_at"]
    assert first["stage_b"] == [c.tag for c in STAGE_B]
    assert first["test_reads_allowed_before_final_evaluation"] == 0


def test_changed_rules_are_refused_not_overwritten(sandbox, monkeypatch):
    declare_rules(root=sandbox)
    monkeypatch.setattr(round2, "TIE_BAND", 0.05)
    with pytest.raises(Round2Error, match="tie_band"):
        declare_rules(root=sandbox)


def test_editing_the_design_prose_does_not_block_a_resume(sandbox):
    declare_rules(root=sandbox)
    path = sandbox / "artifacts" / "round2" / "selection_rules.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["design_sha256"] = "something-else"
    path.write_text(json.dumps(record), encoding="utf-8")
    declare_rules(root=sandbox)  # does not raise


# --- R8 basis ----------------------------------------------------------------------------


def test_trig_basis_is_the_27_function_class():
    import numpy as np

    x = np.random.default_rng(0).uniform(0, np.pi, (5, 8))
    b = trig_basis(x)
    assert b.shape == (5, 27)
    assert np.allclose(b[:, 0], 1.0)  # the all-identity product
    assert np.allclose(b[:, 1], np.sin(x[:, 2]))  # (1, 1, sin x2)
    assert np.allclose(b[:, 2], np.cos(x[:, 2]))  # (1, 1, cos x2)
