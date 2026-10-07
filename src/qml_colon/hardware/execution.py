"""Hardware submission: PUBs, matched resilience arms, and job provenance.

Two arms over identical circuits, parameters, samples and shot counts:

  * **unmitigated** -- resilience level 0
  * **mitigated**   -- resilience level 2 (zero-noise extrapolation plus gate
    twirling)

Everything needed to trace a published number back to a specific execution is
persisted: provider job id, timestamps, backend, status, the calibration
snapshot for the physical qubits actually used, and the raw returned data.

Nothing here submits unless `submit=True` is passed explicitly. A dry run
produces the full plan, the cost estimate, and the transpiled circuits, so the
campaign can be inspected before it spends a metered budget.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from qml_colon.hardware.cost import CostLedger, estimate
from qml_colon.manifest.store import utc_now

STAGE = "hardware.execution"
STAGE_VERSION = "1"

UNMITIGATED = "unmitigated"
MITIGATED = "mitigated"

ARMS = ((UNMITIGATED, 0), (MITIGATED, 2))
DEFAULT_SHOTS = 4096


class ExecutionError(RuntimeError):
    """Raised when a hardware run cannot proceed safely."""


@dataclass
class JobRecord:
    """Everything needed to trace a result back to one execution (task 10.10)."""

    arm: str
    resilience_level: int
    job_id: str | None
    backend: str
    shots: int
    n_samples: int
    submitted_at: str | None = None
    completed_at: str | None = None
    status: str = "not_submitted"
    qpu_seconds: float | None = None
    error: str | None = None
    subset_hash: str = ""
    weights_hash: str = ""

    def as_row(self) -> dict:
        return asdict(self)

    @property
    def succeeded(self) -> bool:
        return self.status == "DONE" and self.job_id is not None


@dataclass
class CampaignResult:
    backend: str
    shots: int
    n_samples: int
    jobs: list[JobRecord] = field(default_factory=list)
    expectations: dict[str, list[float]] = field(default_factory=dict)
    calibration: dict = field(default_factory=dict)
    estimates: list[dict] = field(default_factory=list)
    submitted: bool = False

    def arm(self, name: str) -> JobRecord | None:
        return next((j for j in self.jobs if j.arm == name), None)

    def paired(self) -> bool:
        """Both arms must cover the same samples for a lift to be reportable."""
        a = self.expectations.get(UNMITIGATED)
        b = self.expectations.get(MITIGATED)
        return bool(a) and bool(b) and len(a) == len(b)

    def as_row(self) -> dict:
        return {
            "backend": self.backend,
            "shots": self.shots,
            "n_samples": self.n_samples,
            "submitted": self.submitted,
            "paired": self.paired(),
            "jobs": [j.as_row() for j in self.jobs],
            "expectations": self.expectations,
            "calibration": self.calibration,
            "estimates": self.estimates,
        }


# --- calibration (task 10.4) --------------------------------------------------


def capture_calibration(backend, transpiled) -> dict:
    """Snapshot error rates for the physical qubits the circuit actually uses.

    Records the gap explicitly when calibration is unavailable, so downstream
    analysis can mark those results as lacking fidelity context rather than
    silently assuming it was fine.
    """
    snapshot: dict = {"captured_at": utc_now(), "backend": getattr(backend, "name", None)}

    physical = sorted(_active_qubits(transpiled))
    snapshot["physical_qubits"] = physical

    try:
        properties = backend.properties()
    except Exception as error:  # noqa: BLE001 - provider-specific
        snapshot["available"] = False
        snapshot["reason"] = f"backend.properties() failed: {type(error).__name__}: {error}"
        return snapshot

    if properties is None:
        snapshot["available"] = False
        snapshot["reason"] = "backend reported no properties (simulator or fake backend)"
        return snapshot

    readout, t1, t2 = {}, {}, {}
    for qubit in physical:
        try:
            readout[str(qubit)] = float(properties.readout_error(qubit))
            t1[str(qubit)] = float(properties.t1(qubit))
            t2[str(qubit)] = float(properties.t2(qubit))
        except Exception:  # noqa: BLE001, PERF203 - per-qubit gaps are tolerable
            continue

    two_qubit_errors = {}
    for instruction in transpiled.data:
        if len(instruction.qubits) != 2:
            continue
        a = transpiled.find_bit(instruction.qubits[0]).index
        b = transpiled.find_bit(instruction.qubits[1]).index
        name = instruction.operation.name
        try:
            two_qubit_errors[f"{name}_{a}_{b}"] = float(
                properties.gate_error(name, [a, b])
            )
        except Exception:  # noqa: BLE001, PERF203
            continue

    snapshot.update(
        {
            "available": True,
            "readout_error": readout,
            "t1_seconds": t1,
            "t2_seconds": t2,
            "two_qubit_gate_error": two_qubit_errors,
            "mean_two_qubit_error": (
                float(np.mean(list(two_qubit_errors.values()))) if two_qubit_errors else None
            ),
        }
    )
    return snapshot


def _active_qubits(circuit) -> set[int]:
    active: set[int] = set()
    for instruction in circuit.data:
        if instruction.operation.name in {"barrier", "delay"}:
            continue
        for qubit in instruction.qubits:
            active.add(circuit.find_bit(qubit).index)
    return active


# --- PUB construction (task 10.8) ---------------------------------------------


def build_pub(transpiled, observable, features: np.ndarray, weights: np.ndarray):
    """One PUB carrying the whole evaluation subset by parameter broadcasting.

    EstimatorV2 accepts an array of parameter sets, so the entire subset travels
    as a single PUB rather than one job per sample.
    """
    layout_observable = observable.apply_layout(transpiled.layout)
    parameters = np.hstack(
        [np.asarray(features, dtype=float), np.tile(np.asarray(weights, dtype=float),
                                                    (len(features), 1))]
    )
    return (transpiled, layout_observable, parameters)


def _estimator_options(resilience_level: int, shots: int) -> dict:
    """Options for one arm. Level 2 is ZNE plus gate twirling."""
    options: dict = {
        "default_shots": shots,
        "resilience_level": resilience_level,
    }
    if resilience_level == 2:
        options["resilience"] = {
            "zne_mitigation": True,
            "measure_mitigation": True,
        }
        options["twirling"] = {"enable_gates": True, "enable_measure": True}
    return options


# --- campaign -----------------------------------------------------------------


def run_campaign(
    backend,
    transpiled,
    observable,
    features: np.ndarray,
    weights: np.ndarray,
    shots: int = DEFAULT_SHOTS,
    ledger: CostLedger | None = None,
    submit: bool = False,
    subset_hash: str = "",
    weights_hash: str = "",
    arms: tuple = ARMS,
) -> CampaignResult:
    """Plan and optionally execute both resilience arms.

    With `submit=False` (the default) this performs every step except the
    submission itself: cost estimation, budget checks, PUB construction and
    calibration capture. Nothing is spent.
    """
    backend_name = getattr(backend, "name", None) or str(backend)
    ledger = ledger or CostLedger()
    n_samples = len(features)

    result = CampaignResult(backend=backend_name, shots=shots, n_samples=n_samples)
    result.calibration = capture_calibration(backend, transpiled)

    pub = build_pub(transpiled, observable, features, weights)

    # Arms run in the order given and each is budget-checked after the previous
    # one's usage is recorded, so an order is a priority (round-2 design R11).
    for arm, level in arms:
        cost = estimate(arm, n_samples, shots, level)
        result.estimates.append(cost.as_row())

        record = JobRecord(
            arm=arm,
            resilience_level=level,
            job_id=None,
            backend=backend_name,
            shots=shots,
            n_samples=n_samples,
            subset_hash=subset_hash,
            weights_hash=weights_hash,
        )

        try:
            ledger.check(cost)
        except Exception as error:  # noqa: BLE001 - BudgetError and subclasses
            record.status = "withheld_budget"
            record.error = str(error)
            result.jobs.append(record)
            continue

        if not submit:
            record.status = "planned"
            result.jobs.append(record)
            continue

        try:
            from qiskit_ibm_runtime import EstimatorV2

            estimator = EstimatorV2(mode=backend, options=_estimator_options(level, shots))
            record.submitted_at = utc_now()
            job = estimator.run([pub])
            record.job_id = job.job_id()

            outcome = job.result()
            record.completed_at = utc_now()
            record.status = "DONE"

            values = np.asarray(outcome[0].data.evs, dtype=float).reshape(-1)
            result.expectations[arm] = [float(v) for v in values]

            usage = _usage_seconds(job)
            record.qpu_seconds = usage
            if usage is not None:
                ledger.record(record.job_id, arm, usage)
        except Exception as error:  # noqa: BLE001 - any provider failure
            record.status = "FAILED"
            record.error = f"{type(error).__name__}: {error}"
            record.completed_at = utc_now()

        result.jobs.append(record)

    result.submitted = submit
    return result


def _usage_seconds(job) -> float | None:
    """QPU seconds billed for a finished job, or None if no accessor reports it.

    Round 2 found this returning None for every job: on qiskit-ibm-runtime
    0.45, `usage_estimation` is a property (calling it raises) and `metrics()`
    nests the figure as `{"usage": {"quantum_seconds": ...}}`, while the code
    only looked at the top level. `job.usage()` returns the seconds directly
    and is tried first; the nested form is the fallback.
    """
    try:
        value = job.usage()
        if isinstance(value, (int, float)):
            return float(value)
    except Exception:  # noqa: BLE001 - accessor varies by version
        pass
    try:
        payload = job.metrics()
    except Exception:  # noqa: BLE001
        payload = None
    if isinstance(payload, dict):
        for container in (payload.get("usage"), payload.get("bss"), payload):
            if not isinstance(container, dict):
                continue
            for key in ("quantum_seconds", "seconds"):
                value = container.get(key)
                if isinstance(value, (int, float)):
                    return float(value)
    return None


def mitigation_lift(result: CampaignResult, labels: np.ndarray, threshold: float) -> dict:
    """Accuracy change attributable to mitigation.

    Refuses to state a lift when the arms are unpaired (task 10.13): a
    comparison across different sample sets is not a mitigation measurement.
    """
    if not result.paired():
        surviving = [arm for arm, values in result.expectations.items() if values]
        return {
            "paired": False,
            "surviving_arms": surviving,
            "note": (
                "arms are unpaired; refusing to report a mitigation lift. "
                "A surviving arm may be reported alone, marked unpaired."
            ),
        }

    labels = np.asarray(labels).reshape(-1)

    def accuracy(values):
        predicted = (np.asarray(values) > threshold).astype(np.int8)
        return float((predicted == labels).mean())

    unmitigated = accuracy(result.expectations[UNMITIGATED])
    mitigated = accuracy(result.expectations[MITIGATED])
    return {
        "paired": True,
        "unmitigated_accuracy": unmitigated,
        "mitigated_accuracy": mitigated,
        "lift": mitigated - unmitigated,
    }


def save_campaign(result: CampaignResult, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.as_row(), indent=2), encoding="utf-8")
    return path
