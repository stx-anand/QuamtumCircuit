"""Simulator benchmark and GPU gate tests (tasks 6.2, 6.3, 6.4)."""

from __future__ import annotations

import pytest

from qml_colon.quantum.model import ModelConfig
from qml_colon.training import benchmark as bm
from qml_colon.training.benchmark import (
    BenchmarkRequired,
    BenchmarkResult,
    GPUUnavailable,
    gpu_availability,
    require_gpu_evidence,
    resolve_backend,
    signature_for,
)


def result(backend: str, signature: str, batch: int, backward: float) -> BenchmarkResult:
    return BenchmarkResult(
        backend=backend,
        signature=signature,
        batch_size=batch,
        forward_seconds=backward / 50,
        backward_seconds=backward,
        forward_ms_per_sample=backward / 50 / batch * 1000,
        backward_ms_per_sample=backward / batch * 1000,
        circuit_evals_per_second=batch * 48 / backward,
    )


# --- platform reporting (task 6.3) --------------------------------------------


def test_gpu_availability_explains_itself():
    """An opaque ImportError is not an acceptable answer here."""
    report = gpu_availability()
    assert set(report) >= {"platform", "available", "reason", "remedy"}
    if not report["available"]:
        assert report["reason"], "an unavailable GPU must say why"


def test_windows_reports_the_missing_wheel(monkeypatch):
    monkeypatch.setattr(bm.sys, "platform", "win32")
    report = gpu_availability()
    assert report["available"] is False
    assert "manylinux" in report["reason"]
    assert "WSL2" in report["remedy"]


def test_benchmarking_gpu_on_windows_raises_clearly(monkeypatch):
    monkeypatch.setattr(bm.sys, "platform", "win32")
    with pytest.raises(GPUUnavailable) as excinfo:
        bm.benchmark_backend(bm.GPU, batch_size=2)
    assert "no Windows build" in str(excinfo.value)


# --- the gate (task 6.2) ------------------------------------------------------


def test_gpu_refused_without_any_benchmark():
    config = ModelConfig()
    with pytest.raises(BenchmarkRequired, match="requires a recorded"):
        require_gpu_evidence(config, batch_size=32, results=[])


def test_gpu_refused_when_only_cpu_measured():
    config = ModelConfig()
    key = signature_for(config, 32).key()
    with pytest.raises(BenchmarkRequired, match="found 1 CPU and 0 GPU"):
        require_gpu_evidence(config, 32, results=[result(bm.CPU, key, 32, 4.0)])


def test_gpu_refused_when_benchmark_shows_it_loses():
    """The expected outcome at 8 qubits (design D2)."""
    config = ModelConfig()
    key = signature_for(config, 32).key()
    results = [result(bm.CPU, key, 32, 4.0), result(bm.GPU, key, 32, 9.0)]
    with pytest.raises(BenchmarkRequired) as excinfo:
        require_gpu_evidence(config, 32, results=results)
    assert "not faster" in str(excinfo.value)
    assert "256-amplitude" in str(excinfo.value)


def test_gpu_authorised_when_benchmark_shows_it_wins():
    config = ModelConfig()
    key = signature_for(config, 32).key()
    results = [result(bm.CPU, key, 32, 9.0), result(bm.GPU, key, 32, 4.0)]
    assert require_gpu_evidence(config, 32, results=results).backend == bm.GPU


def test_benchmark_for_another_batch_shape_does_not_authorise():
    """Evidence is keyed to the exact circuit and batch shape."""
    config = ModelConfig()
    other = signature_for(config, 128).key()
    results = [result(bm.CPU, other, 128, 9.0), result(bm.GPU, other, 128, 4.0)]
    with pytest.raises(BenchmarkRequired, match="requires a recorded"):
        require_gpu_evidence(config, 32, results=results)


def test_benchmark_for_another_topology_does_not_authorise():
    linear = ModelConfig(entanglement="linear")
    full = ModelConfig(entanglement="full")
    key = signature_for(full, 32).key()
    results = [result(bm.CPU, key, 32, 9.0), result(bm.GPU, key, 32, 4.0)]
    with pytest.raises(BenchmarkRequired):
        require_gpu_evidence(linear, 32, results=results)


def test_signatures_differ_across_configurations():
    base = signature_for(ModelConfig(), 32).key()
    assert base != signature_for(ModelConfig(), 128).key()
    assert base != signature_for(ModelConfig(entanglement="full"), 32).key()
    assert base != signature_for(ModelConfig(ansatz_reps=3), 32).key()
    assert base == signature_for(ModelConfig(), 32).key()


# --- resolution ---------------------------------------------------------------


def test_cpu_is_the_default():
    backend, reason = resolve_backend(ModelConfig(), 32, requested=bm.CPU)
    assert backend == bm.CPU
    assert "default" in reason


def test_gpu_request_without_evidence_falls_back_and_says_why():
    backend, reason = resolve_backend(ModelConfig(), 32, requested=bm.GPU, results=[])
    assert backend == bm.CPU
    assert "GPU refused" in reason


def test_gpu_request_can_be_made_fatal():
    with pytest.raises(BenchmarkRequired):
        resolve_backend(
            ModelConfig(), 32, requested=bm.GPU, results=[], fall_back_to_cpu=False
        )


# --- measurement (task 6.4) ---------------------------------------------------


@pytest.mark.slow
def test_cpu_benchmark_produces_sane_numbers():
    measured = bm.benchmark_backend(bm.CPU, ModelConfig(), batch_size=4)
    assert measured.backend == bm.CPU
    assert measured.forward_ms_per_sample > 0
    # Backward runs 48 parameter shifts, so it must cost far more than forward.
    assert measured.backward_ms_per_sample > measured.forward_ms_per_sample * 10
    assert measured.circuit_evals_per_second > 0


def test_results_round_trip(tmp_path):
    key = signature_for(ModelConfig(), 32).key()
    path = tmp_path / "bench.json"
    bm.save_results([result(bm.CPU, key, 32, 4.0)], path)
    loaded = bm.load_results(path)
    assert len(loaded) == 1
    assert loaded[0].signature == key


def test_missing_results_file_is_empty(tmp_path):
    assert bm.load_results(tmp_path / "absent.json") == []
