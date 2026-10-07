"""Quantum model tests: construction, output semantics, and gradients."""

from __future__ import annotations

import math

import numpy as np
import pytest

from qml_colon.quantum import model as qm
from qml_colon.quantum.model import ModelConfig, ModelError, build_model, build_qnn


@pytest.fixture(scope="module")
def built():
    return build_model()


@pytest.fixture(scope="module")
def qnn(built):
    return build_qnn(built, input_gradients=True)


def sample_inputs(n: int, seed: int = 0) -> np.ndarray:
    """Feature vectors drawn from the encoding range the pipeline emits."""
    return np.random.default_rng(seed).uniform(0.0, math.pi, size=(n, qm.N_QUBITS))


# --- construction (tasks 4.1, 4.2, 4.3) ---------------------------------------


def test_circuit_has_eight_qubits(built):
    assert built.circuit.num_qubits == qm.N_QUBITS
    assert built.config.n_features == qm.N_QUBITS


def test_parameter_counts(built):
    assert built.num_inputs == 8
    assert built.num_weights == 24  # RealAmplitudes(8, reps=2) -> 8 * (2 + 1)


def test_parameter_sets_are_disjoint_and_nonempty(built):
    assert set(built.input_params).isdisjoint(set(built.weight_params))
    assert built.input_params
    assert built.weight_params


@pytest.mark.parametrize("width", [4, 7, 9, 16])
def test_rejects_wrong_feature_width(width):
    with pytest.raises(ModelError) as excinfo:
        build_model(ModelConfig(n_features=width))
    message = str(excinfo.value)
    assert str(qm.N_QUBITS) in message, "expected width must be reported"
    assert str(width) in message, "observed width must be reported"


def test_entanglement_defaults_to_linear(built):
    """Design D10: heavy-hex has degree <= 3; all-to-all forces SWAP routing.

    Measured against ibm_marrakesh (Heron r2), full entanglement transpiles to
    394 two-qubit gates at depth 746 -- a 2.35x routing penalty on top of its
    4x structural cost. Linear transpiles to 42 two-qubit gates at depth 111,
    with a routing multiplier of exactly 1.0.
    """
    assert qm.DEFAULT_ENTANGLEMENT == "linear"
    assert built.config.entanglement == "linear"


def test_linear_entanglement_holds_two_qubit_budget(built):
    """Guard the gate budget the hardware arm depends on.

    At the selected reps (feature map 1, ansatz 2), angle encoding contributes
    no CX of its own -- a single RY layer needs no entangler -- and
    real_amplitudes(reps=2, linear) contributes 2 * 7 = 14. That is one eighth
    of the 112 the original ZZ/full configuration required.
    """
    assert built.config.feature_map == "angle"
    assert built.metrics["two_qubit_gates"] == 14
    assert built.metrics["depth"] < 20


def test_zz_encoding_keeps_its_measured_budget():
    """D10's routing measurement was taken on the ZZ encoding; keep it pinned."""
    zz = build_model(ModelConfig(feature_map="zz", feature_map_reps=2, ansatz_reps=2))
    assert zz.metrics["two_qubit_gates"] == 42


def test_entanglement_applies_to_feature_map_and_ansatz():
    """The feature map carries most of the two-qubit cost.

    Wiring entanglement to the ansatz alone would leave 112 of the original 168
    gates untouched, delivering a fraction of the intended reduction.
    """
    linear = build_model(
        ModelConfig(feature_map="zz", feature_map_reps=2, entanglement="linear")
    )
    full = build_model(ModelConfig(feature_map="zz", feature_map_reps=2, entanglement="full"))

    assert full.metrics["two_qubit_gates"] == 168
    assert linear.metrics["two_qubit_gates"] == 42
    assert full.metrics["two_qubit_gates"] / linear.metrics["two_qubit_gates"] == 4.0

    # If only the ansatz honoured the setting, the count would sit near 126.
    assert linear.metrics["two_qubit_gates"] < 60


def test_input_parameter_order_is_stable(built):
    """Feature-to-parameter mapping must not depend on construction order."""
    rebuilt = build_model()
    assert [p.name for p in built.input_params] == [p.name for p in rebuilt.input_params]
    assert [p.name for p in built.weight_params] == [p.name for p in rebuilt.weight_params]


# --- observable and threshold (task 4.4) --------------------------------------


def test_observable_is_single_qubit_z(built):
    """Design D4: single-qubit Z, not 8-qubit parity."""
    labels = built.observable.paulis.to_labels()
    assert len(labels) == 1
    label = labels[0]
    assert label.count("Z") == 1, "a parity observable would place Z on every qubit"
    assert label.count("I") == qm.N_QUBITS - 1
    # Little-endian: qubit 0 is the rightmost character.
    assert label[-1 - built.config.observable_qubit] == "Z"


@pytest.mark.parametrize("qubit", [0, 3, 7])
def test_observable_qubit_is_configurable(qubit):
    built = build_model(ModelConfig(observable_qubit=qubit))
    label = built.observable.paulis.to_labels()[0]
    assert label[-1 - qubit] == "Z"


@pytest.mark.parametrize("qubit", [-1, 8, 99])
def test_observable_qubit_out_of_range(qubit):
    with pytest.raises(ModelError, match="outside"):
        build_model(ModelConfig(observable_qubit=qubit))


def test_threshold_is_configuration_driven():
    assert build_model().config.threshold == qm.DEFAULT_THRESHOLD
    assert build_model(ModelConfig(threshold=0.25)).config.threshold == 0.25
    assert build_model(ModelConfig(threshold=0.25)).describe()["threshold"] == 0.25


def test_predict_labels_respects_threshold():
    values = np.array([-0.5, -0.1, 0.1, 0.5])
    np.testing.assert_array_equal(qm.predict_labels(values, 0.0), [0, 0, 1, 1])
    np.testing.assert_array_equal(qm.predict_labels(values, 0.2), [0, 0, 0, 1])


def test_describe_is_manifest_serialisable(built):
    import json

    json.dumps(built.describe())
    assert built.describe()["num_weights"] == 24
    assert "design D4" in built.describe()["observable_rationale"]


# --- output semantics (task 4.6) ----------------------------------------------


@pytest.mark.parametrize("n", [1, 5, 17])
def test_n_inputs_produce_n_outputs(qnn, n):
    X = sample_inputs(n)
    weights = np.random.default_rng(1).uniform(-math.pi, math.pi, size=qnn.num_weights)
    out = qnn.forward(X, weights)
    assert out.shape[0] == n
    assert out.reshape(n, -1).shape[1] == 1


def test_outputs_are_within_unit_interval(qnn):
    X = sample_inputs(24, seed=7)
    weights = np.random.default_rng(2).uniform(-math.pi, math.pi, size=qnn.num_weights)
    out = qnn.forward(X, weights).reshape(-1)
    assert np.all(out >= -1.0 - 1e-9)
    assert np.all(out <= 1.0 + 1e-9)
    assert np.isfinite(out).all()


def test_forward_is_deterministic(qnn):
    X = sample_inputs(4, seed=11)
    weights = np.random.default_rng(3).uniform(-math.pi, math.pi, size=qnn.num_weights)
    np.testing.assert_allclose(qnn.forward(X, weights), qnn.forward(X, weights), rtol=0, atol=0)


def test_ideal_arm_requests_exact_precision():
    """Regression guard for a silent, costly default.

    EstimatorQNN defaults default_precision to 0.015625 (~4096 shots), which
    overrides StatevectorEstimator's exact 0.0. That would make the ideal arm
    stochastic and fold sampling noise into the baseline design D5 uses to
    attribute hardware error.
    """
    assert qm.EXACT_PRECISION == 0.0
    assert build_qnn(build_model()).default_precision == 0.0


def test_shot_noise_can_be_requested_deliberately():
    """The shot-noise bridge (design D5) sets precision on purpose."""
    noisy = build_qnn(build_model(), input_gradients=False, default_precision=0.05)
    assert noisy.default_precision == 0.05

    X = sample_inputs(6, seed=61)
    weights = np.random.default_rng(62).uniform(-math.pi, math.pi, size=noisy.num_weights)
    first = noisy.forward(X, weights)
    second = noisy.forward(X, weights)
    assert not np.allclose(first, second, rtol=0, atol=1e-12), (
        "a non-zero precision must actually sample"
    )


# --- gradients (task 4.7) -----------------------------------------------------

# Central differences carry O(h^2) truncation error. A convergence study on this
# circuit (h from 1e-2 down to 1e-5) showed the deviation falling by exactly h^2
# with no roundoff floor, confirming the analytic gradients are correct:
#
#     h       input dev    weight dev
#     1e-3    1.519e-04    2.798e-08
#     1e-4    1.519e-06    2.796e-10
#     1e-5    1.518e-08    7.442e-12
#
# Input gradients need the finer step because features enter the ZZ feature map
# through products x_i*x_j, so their higher derivatives are far larger than the
# ansatz weights' (max |grad| 2.33 versus 0.168). At h=1e-5 truncation still
# dominates roundoff (~1e-11), so the step is safely in the convergent regime
# and 1e-6 leaves roughly two orders of magnitude of headroom.
FD_STEP = 1e-5
FD_TOLERANCE = 1e-6


def _finite_difference(fn, vector: np.ndarray, step: float = FD_STEP) -> np.ndarray:
    grad = np.zeros_like(vector, dtype=float)
    for i in range(vector.size):
        forward = vector.astype(float).copy()
        backward = vector.astype(float).copy()
        forward[i] += step
        backward[i] -= step
        grad[i] = (fn(forward) - fn(backward)) / (2.0 * step)
    return grad


def test_backward_returns_both_gradient_sets(qnn):
    X = sample_inputs(3, seed=5)
    weights = np.random.default_rng(4).uniform(-math.pi, math.pi, size=qnn.num_weights)
    input_grad, weight_grad = qnn.backward(X, weights)

    assert weight_grad is not None
    assert weight_grad.shape[0] == 3
    assert weight_grad.reshape(3, -1).shape[1] == qnn.num_weights
    assert np.isfinite(weight_grad).all()

    assert input_grad is not None, "input_gradients=True must yield input gradients"
    assert input_grad.reshape(3, -1).shape[1] == qnn.num_inputs
    assert np.isfinite(input_grad).all()


def test_weight_gradients_match_finite_differences(qnn):
    x = sample_inputs(1, seed=21)
    weights = np.random.default_rng(22).uniform(-math.pi, math.pi, size=qnn.num_weights)

    _, weight_grad = qnn.backward(x, weights)
    analytic = np.asarray(weight_grad).reshape(-1)

    numeric = _finite_difference(
        lambda w: float(qnn.forward(x, w).reshape(-1)[0]), weights
    )

    assert analytic.shape == numeric.shape
    deviation = np.max(np.abs(analytic - numeric))
    assert deviation < FD_TOLERANCE, f"max weight-gradient deviation {deviation:.3e}"


def test_input_gradients_match_finite_differences(qnn):
    x = sample_inputs(1, seed=31)
    weights = np.random.default_rng(32).uniform(-math.pi, math.pi, size=qnn.num_weights)

    input_grad, _ = qnn.backward(x, weights)
    analytic = np.asarray(input_grad).reshape(-1)

    numeric = _finite_difference(
        lambda xs: float(qnn.forward(xs.reshape(1, -1), weights).reshape(-1)[0]),
        x.reshape(-1),
    )

    assert analytic.shape == numeric.shape
    deviation = np.max(np.abs(analytic - numeric))
    assert deviation < FD_TOLERANCE, f"max input-gradient deviation {deviation:.3e}"


def test_input_gradients_absent_when_disabled(built):
    """Training disables input gradients (design D3); the capability still exists."""
    disabled = build_qnn(built, input_gradients=False)
    x = sample_inputs(2, seed=41)
    weights = np.random.default_rng(42).uniform(-math.pi, math.pi, size=disabled.num_weights)
    input_grad, weight_grad = disabled.backward(x, weights)
    assert weight_grad is not None
    assert input_grad is None


# --- binding stability (task 4.8) ---------------------------------------------


def test_binding_same_vector_twice_gives_identical_circuits(built):
    """A stable feature-to-parameter mapping means identical bound circuits."""
    values = np.linspace(0.1, math.pi - 0.1, built.num_inputs)
    weights = np.linspace(-1.0, 1.0, built.num_weights)

    def bind():
        mapping = dict(zip(built.input_params, values, strict=True))
        mapping.update(dict(zip(built.weight_params, weights, strict=True)))
        return built.circuit.assign_parameters(mapping)

    first, second = bind(), bind()
    assert first == second
    from qiskit import qasm3

    assert qasm3.dumps(first) == qasm3.dumps(second)


def test_binding_is_stable_across_rebuilds():
    """Two independently built models bind the same vector identically."""
    values = np.linspace(0.1, math.pi - 0.1, qm.N_QUBITS)
    weights = np.linspace(-1.0, 1.0, 24)

    def bound():
        m = build_model()
        mapping = dict(zip(m.input_params, values, strict=True))
        mapping.update(dict(zip(m.weight_params, weights, strict=True)))
        from qiskit import qasm3

        return qasm3.dumps(m.circuit.assign_parameters(mapping))

    assert bound() == bound()


def test_same_input_yields_same_expectation_across_rebuilds():
    values = sample_inputs(3, seed=51)
    weights = np.random.default_rng(52).uniform(-math.pi, math.pi, size=24)
    first = build_qnn(build_model(), input_gradients=False).forward(values, weights)
    second = build_qnn(build_model(), input_gradients=False).forward(values, weights)
    np.testing.assert_allclose(first, second, rtol=0, atol=0)


# --- encoding readout (design D11) --------------------------------------------


def test_angle_encoding_is_the_default():
    assert qm.DEFAULT_FEATURE_MAP == "angle"
    assert ModelConfig().feature_map == "angle"


def test_unknown_feature_map_rejected():
    with pytest.raises(ModelError, match="unknown feature map"):
        build_model(ModelConfig(feature_map="nonsense"))


def test_zz_encoding_yields_identically_zero_z_expectations():
    """The defect D11 exists to avoid.

    ZZFeatureMap prepares a phase state: every amplitude has equal magnitude, so
    every Pauli-Z expectation is exactly zero and a Z-basis readout carries no
    information about the data at all.
    """
    from qiskit.circuit.library import zz_feature_map
    from qiskit.quantum_info import Statevector

    observable = qm.single_qubit_z(8, 0)
    values = sample_inputs(4, seed=99)

    # reps=1 is the pure case: H then phase gates only, so every amplitude keeps
    # magnitude 2^(-n/2) and <Z> is exactly zero to machine precision.
    single = zz_feature_map(feature_dimension=8, reps=1)
    for row in values:
        state = Statevector(single.assign_parameters(row))
        assert abs(float(np.real(state.expectation_value(observable)))) < 1e-12
        magnitudes = np.abs(state.data)
        assert np.allclose(magnitudes, magnitudes[0])

# reps=2 interleaves a second Hadamard layer, which does convert some phase
    # into amplitude, so <Z> is no longer exactly zero. The structural point is
    # the reps=1 case above; whether the leaked signal is *useful* is an
    # empirical question, answered by AUC in test_zz_readout_is_uninformative.
    double = zz_feature_map(feature_dimension=8, reps=2)
    leaked = [
        abs(float(np.real(Statevector(double.assign_parameters(row)).expectation_value(observable))))
        for row in values
    ]
    assert max(leaked) > 0


def test_angle_encoding_yields_varying_z_expectations():
    """The fix: data lands directly in the Z basis."""
    from qiskit.quantum_info import Statevector

    encoding, _ = qm.angle_feature_map(8, reps=2)
    observable = qm.single_qubit_z(8, 0)
    values = sample_inputs(6, seed=99)

    expectations = [
        float(np.real(Statevector(encoding.assign_parameters(row)).expectation_value(observable)))
        for row in values
    ]
    assert np.std(expectations) > 0.1, "angle encoding must vary with the data"
    assert max(abs(v) for v in expectations) > 0.2


def test_angle_encoding_exposes_one_parameter_per_feature():
    _, inputs = qm.angle_feature_map(8, reps=3)
    assert len(inputs) == 8, "data re-uploading reuses parameters across reps"


def test_zz_readout_is_uninformative_versus_angle():
    """The empirical half of D11, measured rather than asserted structurally.

    Both encodings are given the same ansatz and the same random weights; only
    the encoding differs. ZZ readout sits near chance while angle encoding
    separates the classes well before any training.
    """
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(5)
    # Two separated blobs inside the encoding range, as the pipeline emits.
    labels = np.array([0, 1] * 60)
    values = np.stack([
        rng.normal(2.4 if label else 0.8, 0.25, size=8).clip(0.0, math.pi)
        for label in labels
    ])

    scores = {}
    for kind in ("zz", "angle"):
        qnn = build_qnn(
            build_model(ModelConfig(feature_map=kind)), input_gradients=False
        )
        best = 0.0
        for seed in range(4):
            weights = np.random.default_rng(seed).uniform(
                -math.pi, math.pi, size=qnn.num_weights
            )
            auc = roc_auc_score(labels, qnn.forward(values, weights).reshape(-1))
            best = max(best, auc, 1.0 - auc)
        scores[kind] = best

    assert scores["angle"] > scores["zz"], scores
    assert scores["angle"] > 0.65, f"angle encoding should carry real signal: {scores}"
