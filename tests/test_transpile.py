"""Transpilation arm tests (tasks 8.1-8.6).

A local fake Heron-like backend keeps these hermetic; the real-backend checks
are marked `needs_credentials`.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qml_colon.quantum import transpile as qt
from qml_colon.quantum.model import build_model
from qml_colon.quantum.transpile import (
    TranspilationError,
    count_two_qubit,
    measure,
    transpile_both,
    transpile_conventional,
    validate_against_backend,
)


@pytest.fixture(scope="module")
def backend():
    """A fake device with a restricted basis and sparse coupling."""
    from qiskit_ibm_runtime.fake_provider import FakeTorino

    return FakeTorino()


@pytest.fixture(scope="module")
def small_backend():
    """An 8-qubit device with a linear coupling map and restricted basis.

    Needed for the semantics check: a 133-qubit device would require a 2^133
    statevector. Eight qubits keeps the comparison exact and cheap.
    """
    from qiskit.providers.fake_provider import GenericBackendV2

    return GenericBackendV2(
        num_qubits=8,
        basis_gates=["cz", "rz", "sx", "x", "id"],
        coupling_map=[[i, i + 1] for i in range(7)],
        seed=7,
    )


@pytest.fixture(scope="module")
def circuit():
    return build_model().circuit


# --- conventional arm (task 8.1) ----------------------------------------------


def test_conventional_arm_produces_a_circuit(circuit, backend):
    out = transpile_conventional(circuit, backend)
    assert out.num_qubits >= circuit.num_qubits
    assert out.depth() > 0


def test_conventional_arm_is_seeded(circuit, backend):
    a = transpile_conventional(circuit, backend, seed=11)
    b = transpile_conventional(circuit, backend, seed=11)
    assert a.count_ops() == b.count_ops()
    assert a.depth() == b.depth()


def test_conventional_failure_is_reported(circuit):
    class Broken:
        name = "broken"

        def configuration(self):
            raise RuntimeError("no configuration")

    with pytest.raises(TranspilationError, match="conventional transpilation failed"):
        transpile_conventional(circuit, Broken())


# --- validity against the backend (task 8.5) ----------------------------------


def test_transpiled_circuit_is_valid_for_the_backend(circuit, backend):
    out = transpile_conventional(circuit, backend)
    assert validate_against_backend(out, backend) == []


def test_untranspiled_circuit_is_rejected(circuit, backend):
    """The validator must actually fire, or passing it proves nothing."""
    problems = validate_against_backend(circuit, backend)
    assert problems, "an untranspiled circuit should not satisfy the basis set"
    assert any("basis" in p for p in problems)


# --- metrics (task 8.3) -------------------------------------------------------


def test_metrics_capture_depth_and_gate_counts(circuit):
    metrics = measure(circuit, "untranspiled")
    row = metrics.as_row()
    for field in ("arm", "available", "depth", "size", "two_qubit_gates", "gate_counts"):
        assert field in row
    assert row["two_qubit_gates"] == count_two_qubit(circuit)
    assert row["depth"] > 0


def test_two_qubit_counter_recognises_hardware_gates():
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(3)
    qc.cz(0, 1)
    qc.cx(1, 2)
    qc.swap(0, 2)
    qc.h(0)
    assert count_two_qubit(qc) == 3


# --- graceful degradation (task 8.4) ------------------------------------------


def test_ai_arm_degrades_when_service_unavailable(circuit, backend, monkeypatch):
    def unreachable(*_args, **_kwargs):
        return None, "AI transpiler service failed: ConnectionError: unreachable"

    monkeypatch.setattr(qt, "transpile_ai", unreachable)
    circuits, metrics = transpile_both(circuit, backend)

    assert metrics["ai"]["available"] is False
    assert "unreachable" in metrics["ai"]["note"]
    assert circuits["ai"] is None
    # The control arm must still have run.
    assert metrics["conventional"]["available"] is True
    assert circuits["conventional"] is not None


def test_comparison_refuses_when_ai_arm_missing(circuit, backend, monkeypatch):
    monkeypatch.setattr(qt, "transpile_ai", lambda *a, **k: (None, "offline"))
    _, metrics = transpile_both(circuit, backend)
    comparison = metrics["comparison"]
    assert comparison["ai_available"] is False
    assert "non-comparable" in comparison["note"]
    assert "two_qubit_ratio_ai_vs_conventional" not in comparison


def test_ai_arm_without_named_backend_degrades(circuit):
    class Unnamed:
        name = None

    result, note = qt.transpile_ai(circuit, Unnamed())
    assert result is None
    assert "named backend" in note


def test_comparison_records_routing_multiplier(circuit, backend, monkeypatch):
    monkeypatch.setattr(qt, "transpile_ai", lambda *a, **k: (None, "offline"))
    _, metrics = transpile_both(circuit, backend)
    multiplier = metrics["comparison"]["routing_multiplier_conventional"]
    assert multiplier is not None
    assert multiplier > 0


# --- semantics preserved (task 8.6) -------------------------------------------


@pytest.mark.parametrize("seed", [3, 17])
def test_transpiled_circuit_preserves_expectation_value(small_backend, seed):
    """Transpilation must not change the ideal expectation value.

    Compared on the statevector rather than through the QNN, so the check
    isolates transpilation from estimator behaviour. The observable is mapped
    through the transpiler's layout, since transpilation permutes qubits.
    """
    from qiskit.quantum_info import Statevector

    model = build_model()
    rng = np.random.default_rng(seed)
    values = rng.uniform(0.0, math.pi, size=model.num_inputs)
    weights = rng.uniform(-math.pi, math.pi, size=model.num_weights)
    binding = dict(zip(model.input_params, values, strict=True))
    binding.update(dict(zip(model.weight_params, weights, strict=True)))

    bound = model.circuit.assign_parameters(binding)
    reference = complex(Statevector(bound).expectation_value(model.observable))

    transpiled = transpile_conventional(bound, small_backend)
    observable = model.observable.apply_layout(transpiled.layout)
    measured = complex(Statevector(transpiled).expectation_value(observable))

    assert abs(reference - measured) < 1e-8, (
        f"transpilation changed the expectation value: "
        f"{reference.real:.10f} -> {measured.real:.10f}"
    )


def test_transpiled_circuit_is_valid_for_the_small_backend(circuit, small_backend):
    out = transpile_conventional(circuit, small_backend)
    assert validate_against_backend(out, small_backend) == []


# --- real backend -------------------------------------------------------------


@pytest.mark.needs_credentials
@pytest.mark.needs_network
def test_both_arms_against_a_real_backend():
    from qml_colon.hardware.backends import _service, resolve_backend

    service = _service()
    info = resolve_backend(service)
    backend = service.backend(info.name)

    circuits, metrics = transpile_both(build_model().circuit, backend)
    assert metrics["conventional"]["available"] is True
    assert validate_against_backend(circuits["conventional"], backend) == []
    # The AI arm may legitimately be unavailable; only its recording is required.
    assert "available" in metrics["ai"]
