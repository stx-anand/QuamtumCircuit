"""Stored weights are evaluated with the circuit that produced them.

Before this, every evaluator rebuilt the circuit from ``ModelConfig()`` defaults.
Two circuits with the same parameter count accept the same weight vector without
complaint, so changing a default — the readout qubit, say — would have re-scored
every stored model under a different circuit with no error raised.
"""

from __future__ import annotations

import json
from dataclasses import fields

import numpy as np
import pytest

from qml_colon.quantum.model import ModelConfig, build_model, build_qnn
from qml_colon.quantum.provenance import (
    ROUND1_CONFIG,
    ProvenanceError,
    config_from_dict,
    config_to_dict,
    load_model_for_weights,
    read_provenance,
    sidecar_path,
    write_sidecar,
)

QUBIT7 = ModelConfig(observable_qubit=7)


def save_weights(tmp_path, n=24, name="quantum_weights.npy", seed=0):
    path = tmp_path / name
    np.save(path, np.random.default_rng(seed).uniform(-np.pi, np.pi, n))
    return path


# --- the sidecar ----------------------------------------------------------------


def test_sidecar_sits_next_to_the_weights(tmp_path):
    assert sidecar_path(tmp_path / "quantum_weights.npy") == (
        tmp_path / "quantum_weights.config.json"
    )


def test_configuration_round_trips_exactly(tmp_path):
    path = save_weights(tmp_path)
    write_sidecar(path, QUBIT7)
    provenance = read_provenance(path)
    assert provenance.config == QUBIT7
    assert provenance.inferred is False


def test_every_field_is_recorded():
    """The prose describe() would not round-trip; the sidecar must."""
    recorded = config_to_dict(QUBIT7)
    assert set(recorded) == {f.name for f in fields(ModelConfig)}
    assert config_from_dict(recorded) == QUBIT7


def test_unknown_fields_are_refused():
    payload = {**config_to_dict(QUBIT7), "made_up": 1}
    with pytest.raises(ProvenanceError, match="does not know"):
        config_from_dict(payload)


def test_a_sidecar_for_other_weights_is_refused(tmp_path):
    path = save_weights(tmp_path)
    write_sidecar(path, QUBIT7)
    other = save_weights(tmp_path, name="other.npy")
    # Point other's sidecar at the first file's content.
    sidecar_path(other).write_text(
        sidecar_path(path).read_text(encoding="utf-8"), encoding="utf-8"
    )
    with pytest.raises(ProvenanceError, match="describes"):
        read_provenance(other)


# --- legacy weights ---------------------------------------------------------------


def test_weights_without_a_sidecar_are_inferred_as_round_1(tmp_path):
    provenance = read_provenance(save_weights(tmp_path))
    assert provenance.inferred is True
    assert provenance.config == ROUND1_CONFIG
    assert provenance.describe()["config_source"] == "inferred (round 1)"


def test_round_1_inference_is_pinned_to_literals():
    """If a default ever moves, old weights must not move with it."""
    assert ROUND1_CONFIG.observable_qubit == 0
    assert ROUND1_CONFIG.feature_map_reps == 1
    assert ROUND1_CONFIG.ansatz_reps == 2
    assert ROUND1_CONFIG.entanglement == "linear"
    assert ROUND1_CONFIG.feature_map == "angle"
    assert ROUND1_CONFIG.threshold == 0.0


def test_round_1_inference_matches_todays_defaults():
    """True today. If this fails, a default moved -- ROUND1_CONFIG must not."""
    assert ModelConfig() == ROUND1_CONFIG


# --- evaluation uses the recorded circuit -------------------------------------------


def test_recorded_configuration_is_the_one_evaluated(tmp_path):
    """The defect this module exists to prevent, shown directly."""
    path = save_weights(tmp_path)
    write_sidecar(path, QUBIT7)
    weights, model, provenance = load_model_for_weights(path)
    assert provenance.config.observable_qubit == 7

    x = np.random.default_rng(1).uniform(0, np.pi, (16, 8))

    def scores(config):
        m = build_model(config)
        return np.asarray(
            build_qnn(m, input_gradients=False, default_precision=0.0).forward(x, weights)
        ).reshape(-1)

    loaded = np.asarray(
        build_qnn(model, input_gradients=False, default_precision=0.0).forward(x, weights)
    ).reshape(-1)
    assert np.allclose(loaded, scores(QUBIT7))
    # Same weights under the default circuit give different answers -- which is
    # what every evaluator would have produced before this change.
    assert not np.allclose(loaded, scores(ModelConfig()))


def test_round_1_weights_evaluate_exactly_as_before(tmp_path):
    path = save_weights(tmp_path)
    weights, model, provenance = load_model_for_weights(path)
    x = np.random.default_rng(2).uniform(0, np.pi, (8, 8))
    before = build_qnn(build_model(ModelConfig()), input_gradients=False,
                       default_precision=0.0).forward(x, weights)
    after = build_qnn(model, input_gradients=False, default_precision=0.0).forward(x, weights)
    assert np.array_equal(np.asarray(before), np.asarray(after))


# --- mismatches -----------------------------------------------------------------------


def test_weight_count_mismatch_is_refused(tmp_path):
    path = save_weights(tmp_path, n=999)
    with pytest.raises(ProvenanceError, match="trained on a different circuit"):
        load_model_for_weights(path)


def test_mismatch_is_a_value_error_for_existing_callers(tmp_path):
    with pytest.raises(ValueError):
        load_model_for_weights(save_weights(tmp_path, n=5))


def test_recorded_config_with_wrong_count_names_it_as_recorded(tmp_path):
    path = save_weights(tmp_path, n=24)
    write_sidecar(path, ModelConfig(ansatz_reps=3))  # 32 parameters
    with pytest.raises(ProvenanceError, match="recorded configuration has 32"):
        load_model_for_weights(path)


def test_missing_weights_are_refused(tmp_path):
    with pytest.raises(ProvenanceError, match="no weights"):
        load_model_for_weights(tmp_path / "absent.npy")


def test_sidecar_is_plain_json(tmp_path):
    path = save_weights(tmp_path)
    written = write_sidecar(path, QUBIT7, extra={"note": "x"})
    payload = json.loads(written.read_text(encoding="utf-8"))
    assert payload["model_config"]["observable_qubit"] == 7
    assert payload["weights_file"] == "quantum_weights.npy"
    assert payload["extra"] == {"note": "x"}
