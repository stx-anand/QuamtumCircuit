"""8-qubit variational circuit and its EstimatorQNN.

One qubit per PCA component. Data is encoded with an RY angle feature map whose
parameters bind to the scaled features; a RealAmplitudes ansatz supplies the
trainable weights. The two parameter sets stay separately addressable so inputs
and weights can be bound independently.

Encoding choice (design D11): angle, not ZZFeatureMap. A ZZ feature map prepares
a phase state whose Pauli-Z expectations are identically zero, so a Z-basis
readout is provably blind to the data -- training against it could not converge
(validation 0.5716, loss flat at 1.0). Angle encoding reaches 0.9560.

Observable choice (design D4): a **single-qubit Pauli-Z**, not the 8-qubit
parity that tutorials default to. The expectation of an 8-fold parity decays
roughly as the product of all eight qubits' readout and gate fidelities, which
on real hardware drives the signal toward zero and swamps the classification
margin. Since the hardware comparison is this study's contribution, the
observable is chosen for hardware survivability. A single-qubit Z also happens
to sit on the right side of the cost-function-induced barren plateau result
(Cerezo et al. 2021), though at 8 qubits that is a bonus rather than a motive.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

STAGE = "quantum.model"
STAGE_VERSION = "1"

N_QUBITS = 8  # one per PCA component
# One encoding rep, selected by the task 6.7 sweep under the D11 angle
# encoding: val 0.9553 at 14 two-qubit gates, against 0.8667 at reps=2/21
# gates. More encoding depth costs fidelity and bought nothing here. The
# trained weights in artifacts/training were produced with this value, so
# changing it invalidates them.
DEFAULT_FEATURE_MAP_REPS = 1
DEFAULT_ANSATZ_REPS = 2
DEFAULT_OBSERVABLE_QUBIT = 0
DEFAULT_THRESHOLD = 0.0  # expectation values live in [-1, 1]

# Linear, not the qiskit default of "full" (design D10). All-to-all entanglement
# on an 8-qubit model demands 28 qubit pairs, but Heron is a heavy-hex lattice
# with degree <= 3, so the transpiler must insert SWAP chains to bring
# non-adjacent qubits together. Two-qubit gates dominate error on superconducting
# hardware, so that routing overhead compounds the very cost it is paying for.
# Applied to the feature map as well as the ansatz: the feature map contributes
# the majority of the two-qubit gates, so entangling only the ansatz leaves most
# of the cost in place.
DEFAULT_ENTANGLEMENT = "linear"

# Angle (RY) encoding, not ZZFeatureMap (design D11). ZZFeatureMap prepares a
# PHASE state: all 2^n amplitude magnitudes are exactly equal, so every
# Pauli-Z expectation is exactly 0 by construction and a Z-basis readout is
# provably blind to the data. Measured after the feature map alone,
# <Z_0> ~ 1e-17 for every sample. ZZFeatureMap was designed for quantum
# KERNEL estimation, where overlaps are phase-sensitive -- pairing it with an
# expectation-value readout is a method mismatch, not a tuning problem.
# RY encoding places the data directly in the Z basis: AUC 0.81 at random
# weights versus 0.52 for ZZFeatureMap.
DEFAULT_FEATURE_MAP = "angle"
FEATURE_MAPS = ("angle", "zz")


class ModelError(RuntimeError):
    """Raised when the model cannot be constructed as specified."""


@dataclass(frozen=True)
class ModelConfig:
    """Everything that defines the circuit, recorded in the run manifest."""

    n_features: int = N_QUBITS
    feature_map_reps: int = DEFAULT_FEATURE_MAP_REPS
    ansatz_reps: int = DEFAULT_ANSATZ_REPS
    observable_qubit: int = DEFAULT_OBSERVABLE_QUBIT
    # Read from configuration rather than hardcoded at the call site, so the
    # decision boundary is auditable alongside the results it produced.
    threshold: float = DEFAULT_THRESHOLD
    entanglement: str = DEFAULT_ENTANGLEMENT
    feature_map: str = DEFAULT_FEATURE_MAP

    def describe(self) -> dict:
        return {
            "n_features": self.n_features,
            "n_qubits": self.n_features,
            "feature_map": (
                f"AngleEncoding(RY, reps={self.feature_map_reps}, "
                f"entanglement={self.entanglement})"
                if self.feature_map == "angle"
                else f"ZZFeatureMap(reps={self.feature_map_reps}, "
                f"entanglement={self.entanglement})"
            ),
            "feature_map_kind": self.feature_map,
            "feature_map_rationale": (
                "RY angle encoding: data visible in the Z basis. ZZFeatureMap "
                "prepares a phase state whose Z expectations are identically "
                "zero (design D11)."
            ),
            "ansatz": f"RealAmplitudes(reps={self.ansatz_reps}, "
            f"entanglement={self.entanglement})",
            "entanglement": self.entanglement,
            "entanglement_rationale": (
                "linear to match Heron heavy-hex degree and avoid SWAP routing "
                "overhead (design D10)"
            ),
            "observable": f"Z on qubit {self.observable_qubit}",
            "observable_rationale": "single-qubit Z for hardware noise robustness (design D4)",
            "threshold": self.threshold,
        }


@dataclass
class QuantumModel:
    """A constructed circuit with its parameter views and observable."""

    circuit: object
    input_params: list
    weight_params: list
    observable: object
    config: ModelConfig
    metrics: dict = field(default_factory=dict)

    @property
    def num_inputs(self) -> int:
        return len(self.input_params)

    @property
    def num_weights(self) -> int:
        return len(self.weight_params)

    def describe(self) -> dict:
        return {
            **self.config.describe(),
            "num_inputs": self.num_inputs,
            "num_weights": self.num_weights,
            **self.metrics,
        }


def single_qubit_z(n_qubits: int, qubit: int):
    """Pauli-Z on `qubit`, identity elsewhere.

    Qiskit label strings are little-endian: index 0 is the rightmost character.
    """
    from qiskit.quantum_info import SparsePauliOp

    if not 0 <= qubit < n_qubits:
        raise ModelError(f"observable qubit {qubit} is outside 0..{n_qubits - 1}")
    label = ["I"] * n_qubits
    label[n_qubits - 1 - qubit] = "Z"
    return SparsePauliOp("".join(label))


def angle_feature_map(n_features: int, reps: int = 1, entanglement: str = "linear"):
    """RY angle encoding, with data re-uploading across reps.

    Each rep applies RY(x_i) to qubit i, so the data lands directly in the Z
    basis -- unlike a phase encoding, whose Z expectations are identically zero.
    Repeating the same parameters across reps is data re-uploading: it raises
    the expressivity of the encoded function without adding input parameters.
    A linear CX chain between reps entangles the qubits so the model is not a
    product state.
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector

    inputs = ParameterVector("x", n_features)
    circuit = QuantumCircuit(n_features, name="AngleEncoding")
    for rep in range(reps):
        for qubit in range(n_features):
            circuit.ry(inputs[qubit], qubit)
        if rep < reps - 1:
            if entanglement == "full":
                for a in range(n_features):
                    for b in range(a + 1, n_features):
                        circuit.cx(a, b)
            else:
                for qubit in range(n_features - 1):
                    circuit.cx(qubit, qubit + 1)
    return circuit, list(inputs)


def build_model(config: ModelConfig | None = None) -> QuantumModel:
    """Compose feature map and ansatz into a single parameterised circuit."""
    from qiskit.circuit.library import real_amplitudes, zz_feature_map
    from qiskit_machine_learning.circuit.library import qnn_circuit

    config = config or ModelConfig()

    if config.feature_map not in FEATURE_MAPS:
        raise ModelError(
            f"unknown feature map {config.feature_map!r}; expected one of {list(FEATURE_MAPS)}"
        )

    if config.n_features != N_QUBITS:
        raise ModelError(
            f"feature width mismatch: expected {N_QUBITS} features "
            f"(one per qubit), observed {config.n_features}. "
            "The circuit width is fixed by the PCA component count."
        )

    ansatz = real_amplitudes(
        num_qubits=config.n_features,
        reps=config.ansatz_reps,
        entanglement=config.entanglement,
    )

    if config.feature_map == "angle":
        feature_map, input_params = angle_feature_map(
            config.n_features, reps=config.feature_map_reps, entanglement=config.entanglement
        )
        circuit = feature_map.compose(ansatz)
        weight_params = list(ansatz.parameters)
    else:
        feature_map = zz_feature_map(
            feature_dimension=config.n_features,
            reps=config.feature_map_reps,
            entanglement=config.entanglement,
        )
        circuit, input_params, weight_params = qnn_circuit(
            num_qubits=config.n_features, feature_map=feature_map, ansatz=ansatz
        )

    input_params = list(input_params)
    weight_params = list(weight_params)

    if len(input_params) != config.n_features:
        raise ModelError(
            f"feature map exposes {len(input_params)} input parameters, "
            f"expected {config.n_features}"
        )
    if not weight_params:
        raise ModelError("ansatz exposes no trainable parameters")
    if not set(input_params).isdisjoint(set(weight_params)):
        raise ModelError("input and weight parameter sets overlap")

    observable = single_qubit_z(config.n_features, config.observable_qubit)

    two_qubit = sum(count for gate, count in circuit.count_ops().items() if gate in {"cx", "cz"})
    metrics = {
        "depth": circuit.depth(),
        "size": circuit.size(),
        "two_qubit_gates": two_qubit,
        # Design D3: parameter-shift needs 2 evaluations per parameter.
        "param_shift_evals_weights": 2 * len(weight_params),
        "param_shift_evals_inputs": 2 * len(input_params),
    }

    return QuantumModel(
        circuit=circuit,
        input_params=input_params,
        weight_params=weight_params,
        observable=observable,
        config=config,
        metrics=metrics,
    )


# EstimatorQNN defaults `default_precision` to 0.015625 -- roughly 4096 shots of
# sampling noise -- which silently overrides StatevectorEstimator's own exact
# default of 0.0. Left alone it makes the "ideal" arm non-deterministic and
# folds shot noise into the baseline that design D5 uses to attribute hardware
# error. Exactness must be requested explicitly.
EXACT_PRECISION = 0.0


def build_qnn(
    model: QuantumModel | None = None,
    config: ModelConfig | None = None,
    input_gradients: bool = True,
    estimator=None,
    default_precision: float = EXACT_PRECISION,
):
    """Wrap the circuit in an EstimatorQNN over an exact statevector estimator.

    `input_gradients` defaults to True because the `quantum-model` spec requires
    the capability and a test verifies it against finite differences. Training
    disables it (design D3): nothing upstream is trainable, so input gradients
    are computed and discarded at a cost of ~25% of the evaluations.

    `default_precision` is 0.0 (exact) here. The shot-noise bridge sets it
    deliberately to the value the hardware arm will run at, so sampling error is
    isolated from device error rather than smeared across both.
    """
    from qiskit.primitives import StatevectorEstimator
    from qiskit_machine_learning.neural_networks import EstimatorQNN

    model = model or build_model(config)
    return EstimatorQNN(
        circuit=model.circuit,
        estimator=estimator or StatevectorEstimator(),
        observables=model.observable,
        input_params=model.input_params,
        weight_params=model.weight_params,
        input_gradients=input_gradients,
        default_precision=default_precision,
    )


def predict_labels(expectations: np.ndarray, threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
    """Map expectation values to class labels at an explicit threshold."""
    return (np.asarray(expectations).reshape(-1) > threshold).astype(np.int8)
