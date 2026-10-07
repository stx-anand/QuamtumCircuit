"""Which inputs, weights and two-qubit gates can reach the measured observable.

A single-qubit observable has a light cone: only the gates in its causal past
can change its expectation value. Under ``RealAmplitudes(reps=2)`` with a linear
CX ladder, ``Z`` on qubit 0 — the head of the ladder — reaches qubits 0–2 only,
so round 1's classifier was a function of PCA components 0, 1 and 2, with 6 of
its 24 weights and 3 of its 14 CX gates live. Nothing in the circuit's
description revealed that, which is why this analysis now runs before training.

Method (design R10): perturbation under several independent random weight
draws. Structural zeros hold for every weight setting; non-zero dependence is
generic, so a dependence missed by all draws has probability zero. The analysis
reads no data — inputs are drawn uniformly from ``[0, pi]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from qml_colon.quantum.model import ModelConfig, QuantumModel, build_model, build_qnn

DEFAULT_DRAWS = 3
DEFAULT_SAMPLES = 24
TOLERANCE = 1e-9
TWO_QUBIT_GATES = frozenset({"cx", "cz", "ecr"})


class CoverageError(RuntimeError):
    """Raised when a readout cannot see every input and that was not permitted."""


@dataclass(frozen=True)
class Coverage:
    n_features: int
    features_seen: tuple[int, ...]
    n_weights: int
    live_weights: tuple[int, ...]
    n_two_qubit: int
    #: (position among the circuit's two-qubit gates, (qubit, qubit))
    live_two_qubit: tuple[tuple[int, tuple[int, int]], ...] = field(default=())

    @property
    def features_unseen(self) -> tuple[int, ...]:
        return tuple(i for i in range(self.n_features) if i not in self.features_seen)

    @property
    def complete(self) -> bool:
        return not self.features_unseen

    def describe(self) -> dict:
        return {
            "complete": self.complete,
            "features_seen": list(self.features_seen),
            "features_unseen": list(self.features_unseen),
            "live_weights": len(self.live_weights),
            "total_weights": self.n_weights,
            "live_two_qubit_gates": len(self.live_two_qubit),
            "total_two_qubit_gates": self.n_two_qubit,
            "live_two_qubit_detail": [
                {"position": p, "qubits": list(q)} for p, q in self.live_two_qubit
            ],
            "method": (
                f"perturbation under {DEFAULT_DRAWS} random weight draws, "
                f"tolerance {TOLERANCE:g}, no data read"
            ),
        }


def _expectations(model: QuantumModel, inputs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    qnn = build_qnn(model, input_gradients=False, default_precision=0.0)
    return np.asarray(qnn.forward(inputs, weights)).reshape(-1)


def _live_two_qubit(
    model: QuantumModel, inputs: np.ndarray, weights: np.ndarray, reference: np.ndarray
) -> set[int]:
    """Positions of two-qubit gates whose removal changes the output."""
    from qiskit.quantum_info import Statevector

    circuit = model.circuit
    params = list(model.input_params) + list(model.weight_params)
    positions = [
        k for k, inst in enumerate(circuit.data) if inst.operation.name in TWO_QUBIT_GATES
    ]
    live = set()
    for n, k in enumerate(positions):
        reduced = circuit.copy()
        del reduced.data[k]
        for row, x in enumerate(inputs):
            bound = reduced.assign_parameters(dict(zip(params, [*x, *weights], strict=True)))
            value = float(np.real(Statevector(bound).expectation_value(model.observable)))
            if abs(value - reference[row]) > TOLERANCE:
                live.add(n)
                break
    return live


def analyse(
    config: ModelConfig,
    draws: int = DEFAULT_DRAWS,
    n_samples: int = DEFAULT_SAMPLES,
    seed: int = 0,
    include_gates: bool = True,
) -> Coverage:
    """Exact, data-independent coverage of ``config``'s readout."""
    model = build_model(config)
    rng = np.random.default_rng(seed)
    n_features = len(model.input_params)
    n_weights = model.num_weights

    seen: set[int] = set()
    live_w: set[int] = set()
    live_g: set[int] = set()
    for _ in range(draws):
        x = rng.uniform(0.0, np.pi, (n_samples, n_features))
        w = rng.uniform(-np.pi, np.pi, n_weights)
        base = _expectations(model, x, w)
        for i in range(n_features):
            if i in seen:
                continue
            xp = x.copy()
            xp[:, i] = rng.uniform(0.0, np.pi, n_samples)
            if np.abs(_expectations(model, xp, w) - base).max() > TOLERANCE:
                seen.add(i)
        for j in range(n_weights):
            if j in live_w:
                continue
            wp = w.copy()
            wp[j] += rng.uniform(0.5, 2.5)
            if np.abs(_expectations(model, x, wp) - base).max() > TOLERANCE:
                live_w.add(j)
        if include_gates:
            # A handful of rows suffices: a live gate moves the output generically.
            live_g |= _live_two_qubit(model, x[:4], w, base[:4])

    two_qubit = [
        tuple(model.circuit.find_bit(q).index for q in inst.qubits)
        for inst in model.circuit.data
        if inst.operation.name in TWO_QUBIT_GATES
    ]
    return Coverage(
        n_features=n_features,
        features_seen=tuple(sorted(seen)),
        n_weights=n_weights,
        live_weights=tuple(sorted(live_w)),
        n_two_qubit=len(two_qubit),
        live_two_qubit=tuple((n, two_qubit[n]) for n in sorted(live_g)),
    )


def require_complete(coverage: Coverage, allow_incomplete: bool) -> None:
    """The training-stage guard of design R10."""
    if coverage.complete or allow_incomplete:
        return
    raise CoverageError(
        f"the readout cannot see input features {list(coverage.features_unseen)}: "
        f"its light cone covers {list(coverage.features_seen)} only "
        f"({len(coverage.live_weights)} of {coverage.n_weights} weights and "
        f"{len(coverage.live_two_qubit)} of {coverage.n_two_qubit} two-qubit gates "
        "can affect the output). Move the observable (a qubit at the end of the "
        "entangling ladder sees every input), or set allow_incomplete_coverage to "
        "reproduce an earlier result deliberately."
    )
