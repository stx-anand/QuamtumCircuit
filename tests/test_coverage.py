"""Readout coverage: which inputs, weights and gates can reach the observable.

Pinned against the hand derivation for round 1's readout — Z on qubit 0 under a
linear CX ladder sees qubits 0-2 only — and against full coverage for qubit 7.
"""

from __future__ import annotations

import pytest

from qml_colon.quantum.coverage import (
    Coverage,
    CoverageError,
    analyse,
    require_complete,
)
from qml_colon.quantum.model import ModelConfig


@pytest.fixture(scope="module")
def round1():
    return analyse(ModelConfig(observable_qubit=0))


@pytest.fixture(scope="module")
def qubit7():
    return analyse(ModelConfig(observable_qubit=7))


# --- the hand derivation ----------------------------------------------------------


def test_round_1_readout_sees_components_0_to_2_only(round1):
    assert round1.features_seen == (0, 1, 2)
    assert round1.features_unseen == (3, 4, 5, 6, 7)
    assert round1.complete is False


def test_round_1_has_6_of_24_live_weights(round1):
    # RY layer 1 on qubits 0,1,2; layer 2 on 0,1; layer 3 on 0.
    assert round1.n_weights == 24
    assert round1.live_weights == (0, 1, 2, 8, 9, 16)


def test_round_1_has_3_of_14_live_cx_gates(round1):
    assert round1.n_two_qubit == 14
    assert [q for _, q in round1.live_two_qubit] == [(0, 1), (1, 2), (0, 1)]


def test_qubit_7_sees_every_input(qubit7):
    assert qubit7.features_seen == tuple(range(8))
    assert qubit7.complete is True
    assert len(qubit7.live_weights) == 17
    assert len(qubit7.live_two_qubit) == 14


@pytest.mark.parametrize(
    "qubit,expected",
    [(0, 3), (1, 4), (2, 5), (3, 6), (4, 7), (5, 8), (6, 8), (7, 8)],
)
def test_coverage_grows_along_the_ladder(qubit, expected):
    c = analyse(ModelConfig(observable_qubit=qubit), include_gates=False)
    assert len(c.features_seen) == expected


# --- properties -----------------------------------------------------------------------


def test_analysis_is_deterministic(round1):
    again = analyse(ModelConfig(observable_qubit=0))
    assert again == round1


def test_analysis_reads_no_data(monkeypatch):
    """Coverage is a property of the circuit; loading a dataset would be a bug."""
    import qml_colon.training.data as data_module

    def refuse(*args, **kwargs):
        raise AssertionError("coverage analysis tried to load a dataset")

    monkeypatch.setattr(data_module.TrainingData, "load", classmethod(refuse))
    assert analyse(ModelConfig(observable_qubit=0), include_gates=False).features_seen == (0, 1, 2)


def test_describe_reports_totals_and_method(round1):
    d = round1.describe()
    assert d["live_weights"] == 6 and d["total_weights"] == 24
    assert d["live_two_qubit_gates"] == 3 and d["total_two_qubit_gates"] == 14
    assert d["features_unseen"] == [3, 4, 5, 6, 7]
    assert "no data read" in d["method"]


# --- the guard ------------------------------------------------------------------------


def test_incomplete_readout_is_refused_by_default(round1):
    with pytest.raises(CoverageError, match=r"cannot see input features \[3, 4, 5, 6, 7\]"):
        require_complete(round1, allow_incomplete=False)


def test_refusal_says_how_to_fix_it(round1):
    with pytest.raises(CoverageError, match="end of the\\s+entangling ladder"):
        require_complete(round1, allow_incomplete=False)


def test_incomplete_readout_permitted_for_reproduction(round1):
    require_complete(round1, allow_incomplete=True)  # does not raise


def test_complete_readout_always_passes(qubit7):
    require_complete(qubit7, allow_incomplete=False)


def test_coverage_value_object():
    c = Coverage(n_features=3, features_seen=(0, 2), n_weights=4, live_weights=(1,),
                 n_two_qubit=2)
    assert c.features_unseen == (1,)
    assert not c.complete


# --- the training stage enforces it ----------------------------------------------------


def test_training_stage_refuses_round_1_readout_without_opt_in(tmp_path, monkeypatch):
    from qml_colon.training import pipeline

    # Point the manifest at a temporary file so the refusal leaves no trace.
    monkeypatch.setattr(pipeline, "default_manifest_path", lambda root: tmp_path / "m.json")
    with pytest.raises(CoverageError):
        pipeline.run(
            model_config=ModelConfig(observable_qubit=0),
            output_dir=tmp_path / "out",
            epochs=1,
        )
    # Refused before any training output was written.
    assert not (tmp_path / "out" / "quantum_weights.npy").exists()
