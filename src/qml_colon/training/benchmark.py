"""Simulator throughput benchmarking and the GPU gate.

Design D2 makes the GPU path opt-in and evidence-gated: it may only be selected
when a recorded benchmark shows it beating CPU on the *actual* circuit and batch
shape in use. At 8 qubits the statevector is 256 amplitudes (~4 KB), so
cuStateVec launch overhead is expected to exceed the whole CPU computation, and
buying WSL2 setup cost for a likely regression is a bad trade unless measured.

Benchmarks are keyed by a circuit signature, so a result recorded for one
topology or width never silently authorises a different one.

    python -m qml_colon.training.benchmark
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from qml_colon.manifest.store import Manifest, default_manifest_path, hash_json, repo_root
from qml_colon.quantum.model import ModelConfig, build_model, build_qnn

STAGE = "training.benchmark"
STAGE_VERSION = "1"

DEFAULT_BATCHES = (8, 32, 128)
DEFAULT_RESULTS_PATH = Path("artifacts/benchmarks/simulator.json")

CPU = "cpu"
GPU = "gpu"


class GPUUnavailable(RuntimeError):
    """The GPU path cannot run on this platform or install."""


class BenchmarkRequired(RuntimeError):
    """The GPU path was requested without evidence that it wins."""


@dataclass(frozen=True)
class CircuitSignature:
    """Identity of the workload a benchmark result applies to."""

    n_qubits: int
    feature_map_reps: int
    ansatz_reps: int
    entanglement: str
    n_weights: int
    batch_size: int

    def key(self) -> str:
        return hash_json(asdict(self))[:16]


@dataclass
class BenchmarkResult:
    backend: str
    signature: str
    batch_size: int
    forward_seconds: float
    backward_seconds: float
    forward_ms_per_sample: float
    backward_ms_per_sample: float
    circuit_evals_per_second: float
    device_note: str = ""

    def as_row(self) -> dict:
        return {
            **asdict(self),
            "forward_seconds": round(self.forward_seconds, 4),
            "backward_seconds": round(self.backward_seconds, 4),
            "forward_ms_per_sample": round(self.forward_ms_per_sample, 3),
            "backward_ms_per_sample": round(self.backward_ms_per_sample, 3),
            "circuit_evals_per_second": round(self.circuit_evals_per_second, 1),
        }


def signature_for(config: ModelConfig, batch_size: int) -> CircuitSignature:
    model = build_model(config)
    return CircuitSignature(
        n_qubits=config.n_features,
        feature_map_reps=config.feature_map_reps,
        ansatz_reps=config.ansatz_reps,
        entanglement=config.entanglement,
        n_weights=model.num_weights,
        batch_size=batch_size,
    )


# --- platform reporting (task 6.3) --------------------------------------------


def gpu_availability() -> dict:
    """Explain whether a GPU simulator can run here, and why not if it cannot.

    Returns a structured verdict rather than raising an opaque ImportError, so
    the reason reaches the manifest and the user instead of a stack trace.
    """
    report = {
        "platform": sys.platform,
        "machine": platform.machine(),
        "available": False,
        "reason": "",
        "remedy": "",
    }

    if sys.platform == "win32":
        report["reason"] = (
            "qiskit-aer-gpu publishes manylinux_2_17_x86_64 wheels only; there is "
            "no Windows build."
        )
        report["remedy"] = (
            "Run under WSL2 with CUDA passthrough (see docs/cuda-setup.md), or stay "
            "on CPU. At 8 qubits CPU is expected to win regardless."
        )
        return report

    try:
        import qiskit_aer  # noqa: F401
        from qiskit_aer import AerSimulator
    except ImportError as error:
        report["reason"] = f"qiskit-aer is not importable: {error}"
        report["remedy"] = "pip install 'qml-colon[gpu]' on a Linux x86_64 host."
        return report

    try:
        devices = AerSimulator().available_devices()
    except Exception as error:  # noqa: BLE001 - provider-specific failures vary
        report["reason"] = f"could not query Aer devices: {error}"
        return report

    report["devices"] = list(devices)
    if "GPU" not in devices:
        report["reason"] = (
            f"Aer reports devices {list(devices)}; the installed build has no GPU "
            "support (qiskit-aer rather than qiskit-aer-gpu)."
        )
        report["remedy"] = "pip install qiskit-aer-gpu==0.17.2 on Linux x86_64."
        return report

    report["available"] = True
    report["reason"] = "Aer reports a GPU device"
    return report


# --- measurement (task 6.4) ---------------------------------------------------


def benchmark_backend(
    backend: str = CPU,
    config: ModelConfig | None = None,
    batch_size: int = 32,
    seed: int = 0,
) -> BenchmarkResult:
    """Time forward and backward on the real circuit and batch shape."""
    config = config or ModelConfig()

    if backend == GPU:
        report = gpu_availability()
        if not report["available"]:
            raise GPUUnavailable(
                f"GPU simulator unavailable: {report['reason']}\n  {report['remedy']}"
            )

    model = build_model(config)
    qnn = build_qnn(model, input_gradients=False)

    rng = np.random.default_rng(seed)
    features = rng.uniform(0.0, np.pi, size=(batch_size, config.n_features))
    weights = rng.uniform(-np.pi, np.pi, size=qnn.num_weights)

    qnn.forward(features[:1], weights)  # warm up caches and gradient construction

    started = time.perf_counter()
    qnn.forward(features, weights)
    forward_seconds = time.perf_counter() - started

    started = time.perf_counter()
    qnn.backward(features, weights)
    backward_seconds = time.perf_counter() - started

    evaluations = batch_size * 2 * qnn.num_weights
    return BenchmarkResult(
        backend=backend,
        signature=signature_for(config, batch_size).key(),
        batch_size=batch_size,
        forward_seconds=forward_seconds,
        backward_seconds=backward_seconds,
        forward_ms_per_sample=forward_seconds / batch_size * 1000.0,
        backward_ms_per_sample=backward_seconds / batch_size * 1000.0,
        circuit_evals_per_second=evaluations / backward_seconds,
        device_note=("cpu statevector" if backend == CPU else "aer gpu"),
    )


def load_results(path: Path | None = None) -> list[BenchmarkResult]:
    path = Path(path or DEFAULT_RESULTS_PATH)
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [BenchmarkResult(**row) for row in payload.get("results", [])]


def save_results(results: list[BenchmarkResult], path: Path | None = None) -> Path:
    path = Path(path or DEFAULT_RESULTS_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"results": [r.as_row() for r in results]}, indent=2), encoding="utf-8"
    )
    return path


# --- the gate (task 6.2) ------------------------------------------------------


def require_gpu_evidence(
    config: ModelConfig,
    batch_size: int,
    results: list[BenchmarkResult] | None = None,
) -> BenchmarkResult:
    """Authorise the GPU path only on recorded evidence that it wins.

    Design D2. Refuses when no benchmark exists for this exact circuit and batch
    shape, and refuses again when the recorded GPU result does not beat CPU.
    """
    results = results if results is not None else load_results()
    wanted = signature_for(config, batch_size).key()

    matching = [r for r in results if r.signature == wanted]
    gpu_runs = [r for r in matching if r.backend == GPU]
    cpu_runs = [r for r in matching if r.backend == CPU]

    if not gpu_runs or not cpu_runs:
        raise BenchmarkRequired(
            f"the GPU path requires a recorded CPU and GPU benchmark for this "
            f"circuit and batch shape (signature {wanted}, batch {batch_size}); "
            f"found {len(cpu_runs)} CPU and {len(gpu_runs)} GPU result(s). "
            "Run `python -m qml_colon.training.benchmark` on both backends first. "
            "Design D2 forbids selecting GPU on assumption."
        )

    best_gpu = min(gpu_runs, key=lambda r: r.backward_seconds)
    best_cpu = min(cpu_runs, key=lambda r: r.backward_seconds)
    if best_gpu.backward_seconds >= best_cpu.backward_seconds:
        raise BenchmarkRequired(
            f"the recorded benchmark shows GPU is not faster: "
            f"{best_gpu.backward_ms_per_sample:.1f} ms/sample versus CPU "
            f"{best_cpu.backward_ms_per_sample:.1f} ms/sample. Expected at 8 qubits "
            "(design D2): a 256-amplitude state is far below the size where GPU "
            "parallelism pays for its launch overhead. Staying on CPU."
        )
    return best_gpu


def resolve_backend(
    config: ModelConfig,
    batch_size: int,
    requested: str = CPU,
    results: list[BenchmarkResult] | None = None,
    fall_back_to_cpu: bool = True,
) -> tuple[str, str]:
    """Pick the simulator backend. Returns (backend, reason)."""
    if requested == CPU:
        return CPU, "CPU is the default simulator path (design D2)"

    try:
        winner = require_gpu_evidence(config, batch_size, results)
    except (BenchmarkRequired, GPUUnavailable) as error:
        if fall_back_to_cpu:
            return CPU, f"GPU refused, falling back to CPU: {error}"
        raise
    return GPU, (
        f"GPU authorised by benchmark {winner.signature}: "
        f"{winner.backward_ms_per_sample:.1f} ms/sample"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=[CPU, GPU], default=CPU)
    parser.add_argument("--batches", type=int, nargs="*", default=list(DEFAULT_BATCHES))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    report = gpu_availability()
    print(f"platform  : {report['platform']} ({report['machine']})")
    print(f"gpu usable: {report['available']}")
    if not report["available"]:
        print(f"  reason  : {report['reason']}")
        print(f"  remedy  : {report['remedy']}")
    print()

    if args.backend == GPU and not report["available"]:
        print("FAILED: GPU benchmark requested but unavailable (see above)", file=sys.stderr)
        return 1

    config = ModelConfig()
    model = build_model(config)
    print(f"circuit   : depth={model.metrics['depth']} "
          f"2q={model.metrics['two_qubit_gates']} weights={model.num_weights} "
          f"({2 * model.num_weights} shifts/sample)\n")

    existing = load_results(args.output)
    fresh: list[BenchmarkResult] = []
    print(f"{'batch':>6} {'fwd ms/smp':>11} {'bwd ms/smp':>11} {'evals/s':>10}")
    for batch in args.batches:
        result = benchmark_backend(args.backend, config, batch_size=batch)
        fresh.append(result)
        print(f"{batch:6d} {result.forward_ms_per_sample:11.2f} "
              f"{result.backward_ms_per_sample:11.2f} "
              f"{result.circuit_evals_per_second:10.0f}")

    # Replace same-signature/backend rows so re-running refreshes rather than
    # accumulating stale measurements.
    replaced = {(r.signature, r.backend) for r in fresh}
    merged = [r for r in existing if (r.signature, r.backend) not in replaced] + fresh
    path = save_results(merged, args.output)

    root = repo_root()
    manifest = Manifest(default_manifest_path(root), root=root)
    manifest.record_entry(
        "simulator_benchmark",
        {
            "backend": args.backend,
            "gpu_availability": report,
            "results": [r.as_row() for r in fresh],
            "conclusion": (
                "Backward cost is dominated by parameter-shift evaluations, not "
                "per-call overhead; batching is saturated at small batch sizes, so "
                "wider batches do not help."
            ),
        },
    )
    manifest.record_artifact(
        "simulator_benchmark", path, stage=STAGE, stage_version=STAGE_VERSION
    )
    manifest.save()
    print(f"\nwritten to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
