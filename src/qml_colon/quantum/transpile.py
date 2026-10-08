"""Circuit transpilation: conventional control arm and AI-assisted arm.

Two arms over the same circuit and the same backend, so the comparison in task
11.7 measures genuine optimisation rather than one arm being handed a harder
problem:

  * **conventional** -- qiskit's preset pass manager at optimization_level 3.
    This is the control and always runs.
  * **ai** -- the Qiskit Transpiler Service (`AIRouting`,
    `AIPauliNetworkSynthesis`), which is a hosted service and therefore may be
    unavailable.

The AI arm degrades to "unavailable" rather than failing the run: a network
outage must not destroy a hardware campaign, and the control arm alone is still
a valid experiment.

Since D10 (linear entanglement) the circuit routes onto heavy-hex with a
multiplier of 1.00, so the AI arm is optimising a already-clean circuit rather
than undoing SWAP damage we inflicted ourselves.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

STAGE = "quantum.transpile"
STAGE_VERSION = "1"

DEFAULT_OPTIMIZATION_LEVEL = 3
DEFAULT_SEED = 7

TWO_QUBIT_GATES = frozenset({"cx", "cz", "ecr", "swap", "iswap", "rzz", "rzx"})

CONVENTIONAL = "conventional"
AI = "ai"


class TranspilationError(RuntimeError):
    """Raised when the control arm cannot produce a valid circuit."""


@dataclass
class ArmMetrics:
    """Depth and gate counts for one transpilation arm."""

    arm: str
    available: bool
    depth: int | None = None
    size: int | None = None
    two_qubit_gates: int | None = None
    gate_counts: dict[str, int] = field(default_factory=dict)
    backend: str | None = None
    note: str = ""

    def as_row(self) -> dict:
        return asdict(self)


def count_two_qubit(circuit) -> int:
    return sum(n for gate, n in circuit.count_ops().items() if gate in TWO_QUBIT_GATES)


def measure(circuit, arm: str, backend_name: str | None = None, note: str = "") -> ArmMetrics:
    return ArmMetrics(
        arm=arm,
        available=True,
        depth=circuit.depth(),
        size=circuit.size(),
        two_qubit_gates=count_two_qubit(circuit),
        gate_counts={k: int(v) for k, v in sorted(circuit.count_ops().items())},
        backend=backend_name,
        note=note,
    )


def transpile_conventional(
    circuit,
    backend,
    optimization_level: int = DEFAULT_OPTIMIZATION_LEVEL,
    seed: int = DEFAULT_SEED,
    initial_layout: list[int] | None = None,
):
    """Control arm: qiskit's preset pass manager. Always runs (task 8.1).

    `initial_layout` pins virtual qubit i to physical qubit initial_layout[i].
    Without it the transpiler picks qubits from the day's calibration, and on
    2026-10-08 that choice alone halved the signal reaching the readout.
    """
    from qiskit import transpile

    try:
        return transpile(
            circuit,
            backend=backend,
            optimization_level=optimization_level,
            seed_transpiler=seed,
            initial_layout=initial_layout,
        )
    except Exception as error:  # noqa: BLE001 - surface provider errors verbatim
        raise TranspilationError(
            f"conventional transpilation failed against {getattr(backend, 'name', backend)}: "
            f"{type(error).__name__}: {error}"
        ) from error


def transpile_ai_local(
    circuit,
    backend,
    optimization_level: int = DEFAULT_OPTIMIZATION_LEVEL,
) -> tuple[object | None, str]:
    """AI arm using locally-run AI passes (task 8.2).

    IBM retired *cloud* AI transpilation ("AI transpilation on the cloud is
    currently not available"), so the local models are now the only AI path.
    They are fetched from HuggingFace on first use and cached.

    `AIRouting` replaces the preset pass manager's layout and routing stages;
    every other stage (basis translation, optimisation, scheduling) is shared
    with the control arm, so the comparison isolates the AI contribution rather
    than comparing two different pipelines.
    """
    try:
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
        from qiskit_ibm_transpiler.ai.routing import AIRouting
    except Exception as error:  # noqa: BLE001 - optional dependency
        return None, f"local AI passes unavailable: {type(error).__name__}: {error}"

    try:
        from qiskit.transpiler import PassManager

        manager = generate_preset_pass_manager(
            optimization_level=optimization_level, backend=backend
        )
        manager.layout = PassManager(
            [
                AIRouting(
                    backend=backend,
                    optimization_level=optimization_level,
                    local_mode=True,
                )
            ]
        )
        manager.routing = None  # AIRouting performs routing as part of layout
        return manager.run(circuit), "local AI passes (AIRouting)"
    except Exception as error:  # noqa: BLE001 - any failure degrades the arm
        return None, f"local AI transpilation failed: {type(error).__name__}: {error}"


def transpile_ai_cloud(
    circuit,
    backend,
    optimization_level: int = DEFAULT_OPTIMIZATION_LEVEL,
) -> tuple[object | None, str]:
    """AI arm via the hosted Qiskit Transpiler Service.

    Retained because the service may return; as of 2026-08 it reports
    "AI transpilation on the cloud is currently not available".
    """
    backend_name = getattr(backend, "name", None)
    if not isinstance(backend_name, str):
        return None, "AI arm needs a named backend; none was resolved"

    try:
        from qiskit_ibm_transpiler.transpiler_service import TranspilerService
    except Exception as error:  # noqa: BLE001 - import may fail on version drift
        return None, f"qiskit-ibm-transpiler unavailable: {type(error).__name__}: {error}"

    try:
        service = TranspilerService(
            backend_name=backend_name,
            ai="true",
            optimization_level=optimization_level,
        )
        return service.run(circuit), "cloud AI transpiler service"
    except Exception as error:  # noqa: BLE001 - hosted service; any failure degrades
        return None, f"cloud AI transpiler service failed: {type(error).__name__}: {error}"


def transpile_ai(
    circuit,
    backend,
    optimization_level: int = DEFAULT_OPTIMIZATION_LEVEL,
) -> tuple[object | None, str]:
    """AI arm: local passes first, hosted service as fallback (tasks 8.2, 8.4)."""
    result, note = transpile_ai_local(circuit, backend, optimization_level)
    if result is not None:
        return result, note

    cloud, cloud_note = transpile_ai_cloud(circuit, backend, optimization_level)
    if cloud is not None:
        return cloud, cloud_note
    return None, f"{note}; {cloud_note}"


def validate_against_backend(circuit, backend) -> list[str]:
    """Check the circuit is executable on this backend.

    Returns a list of problems; empty means valid. Covers the `quantum-model`
    spec scenario that each transpiled circuit is valid against the backend's
    coupling map and basis gates.
    """
    problems: list[str] = []

    try:
        configuration = backend.configuration()
        basis = set(configuration.basis_gates)
        coupling = configuration.coupling_map
    except Exception:  # noqa: BLE001 - newer providers expose these differently
        basis = set(getattr(backend, "basis_gates", []) or [])
        coupling = getattr(backend, "coupling_map", None)

    ignorable = {"barrier", "measure", "delay", "reset", "snapshot"}
    if basis:
        used = {name for name in circuit.count_ops() if name not in ignorable}
        outside = sorted(used - basis)
        if outside:
            problems.append(f"gates outside the basis set: {outside} (basis: {sorted(basis)})")

    if coupling is not None:
        edges = {tuple(edge) for edge in coupling}
        for instruction in circuit.data:
            qubits = instruction.qubits
            if len(qubits) != 2:
                continue
            if instruction.operation.name in ignorable:
                continue
            a = circuit.find_bit(qubits[0]).index
            b = circuit.find_bit(qubits[1]).index
            if (a, b) not in edges and (b, a) not in edges:
                problems.append(
                    f"two-qubit gate {instruction.operation.name} on ({a}, {b}) "
                    "is not an edge of the coupling map"
                )
                break  # one example is enough to fail

    return problems


def transpile_both(
    circuit,
    backend,
    optimization_level: int = DEFAULT_OPTIMIZATION_LEVEL,
    seed: int = DEFAULT_SEED,
    initial_layout: list[int] | None = None,
) -> tuple[dict, dict]:
    """Run both arms and measure all three circuits (tasks 8.1-8.4).

    `initial_layout` applies to the conventional arm, the one submitted.

    Returns (circuits, metrics). `circuits["ai"]` is None when the arm was
    unavailable; its metrics row records why.
    """
    backend_name = getattr(backend, "name", None)
    backend_name = backend_name if isinstance(backend_name, str) else str(backend_name)

    metrics = {"untranspiled": measure(circuit, "untranspiled").as_row()}
    circuits: dict[str, object | None] = {"untranspiled": circuit}

    control = transpile_conventional(circuit, backend, optimization_level, seed, initial_layout)
    circuits[CONVENTIONAL] = control
    note = f"preset pass manager, level {optimization_level}"
    if initial_layout is not None:
        note += f", layout pinned to {list(initial_layout)}"
    metrics[CONVENTIONAL] = measure(control, CONVENTIONAL, backend_name, note).as_row()

    ai_circuit, note = transpile_ai(circuit, backend, optimization_level)
    circuits[AI] = ai_circuit
    if ai_circuit is None:
        metrics[AI] = ArmMetrics(
            arm=AI, available=False, backend=backend_name, note=note
        ).as_row()
    else:
        metrics[AI] = measure(ai_circuit, AI, backend_name, note).as_row()

    metrics["comparison"] = _compare(metrics)
    return circuits, metrics


def _compare(metrics: dict) -> dict:
    """Relative change between arms, for the task 11.7 analysis."""
    raw = metrics["untranspiled"]
    control = metrics[CONVENTIONAL]
    ai = metrics[AI]

    comparison = {
        "routing_multiplier_conventional": (
            round(control["two_qubit_gates"] / raw["two_qubit_gates"], 4)
            if raw["two_qubit_gates"]
            else None
        ),
        "ai_available": ai["available"],
    }
    if ai["available"]:
        comparison["two_qubit_delta_ai_vs_conventional"] = (
            ai["two_qubit_gates"] - control["two_qubit_gates"]
        )
        comparison["two_qubit_ratio_ai_vs_conventional"] = (
            round(ai["two_qubit_gates"] / control["two_qubit_gates"], 4)
            if control["two_qubit_gates"]
            else None
        )
        comparison["depth_ratio_ai_vs_conventional"] = (
            round(ai["depth"] / control["depth"], 4) if control["depth"] else None
        )
    else:
        comparison["note"] = (
            "AI arm unavailable; no comparison possible. The control arm result "
            "stands alone and must be reported as non-comparable (task 11.8)."
        )
    return comparison
