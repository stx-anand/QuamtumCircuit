"""Reproducibility package tests (group 12)."""

from __future__ import annotations

import json

import pytest

from qml_colon import reproduce
from qml_colon.manifest.store import Manifest
from qml_colon.reproduce import (
    ReproduceError,
    check_dependencies,
    check_environment,
    hardware_job_ids,
    trace_claims,
    validate_manifest,
)

# --- missing-artifact reporting (task 12.2) -----------------------------------


def test_missing_artifacts_name_the_outputs_they_block(tmp_path):
    missing, blocked = check_dependencies(tmp_path)
    assert missing, "an empty tree must report every dependency as missing"
    assert blocked, "each blocked output must be named"
    for output, dependencies in blocked.items():
        assert output in reproduce.OUTPUT_DEPENDENCIES
        assert dependencies


def test_regeneration_refuses_to_emit_partial_output(tmp_path):
    """A figure built from half the evidence is worse than none: it looks done."""
    with pytest.raises(ReproduceError) as excinfo:
        reproduce.regenerate(tmp_path)
    message = str(excinfo.value)
    assert "cannot regenerate" in message
    assert "No partially-sourced output was written" in message
    assert not list(tmp_path.rglob("*.png"))


def test_non_strict_mode_reports_without_raising(tmp_path):
    report = reproduce.regenerate(tmp_path, strict=False)
    assert report.ok is False
    assert report.missing_artifacts
    assert report.regenerated == []


def test_every_declared_output_has_dependencies():
    for output, dependencies in reproduce.OUTPUT_DEPENDENCIES.items():
        assert dependencies, f"{output} declares no source artifacts"


# --- manifest validation both directions (tasks 12.4, 12.5) -------------------


def test_manifest_validation_detects_a_dangling_entry(tmp_path):
    artifact = tmp_path / "a.npy"
    artifact.write_bytes(b"payload")
    manifest = Manifest(tmp_path / "artifacts" / "manifest" / "manifest.json", root=tmp_path)
    manifest.record_artifact("a", artifact, stage="s", stage_version="1")
    manifest.save()

    artifact.unlink()
    issues = validate_manifest(tmp_path, check_unrecorded=False)
    assert any("missing_file" in issue for issue in issues)


def test_manifest_validation_detects_a_tampered_artifact(tmp_path):
    """Task 12.5: naming both the artifact and the stage that produced it."""
    store = tmp_path / "artifacts"
    store.mkdir()
    artifact = store / "a.npy"
    artifact.write_bytes(b"payload")

    manifest = Manifest(store / "manifest" / "manifest.json", root=tmp_path)
    manifest.record_artifact("a", artifact, stage="features.pipeline", stage_version="1")
    manifest.save()

    artifact.write_bytes(b"tampered")
    issues = validate_manifest(tmp_path, check_unrecorded=False)
    assert any("hash_mismatch" in issue for issue in issues)
    assert any("features.pipeline" in issue for issue in issues)


def test_manifest_validation_detects_an_unrecorded_file(tmp_path):
    """The other direction: a stored artifact with no manifest entry."""
    store = tmp_path / "artifacts"
    store.mkdir()
    (store / "orphan.npy").write_bytes(b"orphan")

    manifest = Manifest(store / "manifest" / "manifest.json", root=tmp_path)
    manifest.save()

    issues = validate_manifest(tmp_path, check_unrecorded=True)
    assert any("unrecorded_file" in issue for issue in issues)
    assert any("orphan" in issue for issue in issues)


# --- claim traceability (task 12.6) -------------------------------------------


def test_untraceable_number_is_flagged(tmp_path):
    (tmp_path / "manuscript").mkdir()
    source = tmp_path / "manuscript" / "tables.md"
    source.write_text("accuracy 0.9800\n", encoding="utf-8")

    manuscript = tmp_path / "manuscript" / "manuscript.md"
    manuscript.write_text(
        "We report an accuracy of 0.9800 and a lift of 0.4242.\n", encoding="utf-8"
    )

    untraceable = trace_claims(manuscript, tmp_path)
    assert any("0.4242" in claim for claim in untraceable)
    assert not any("0.9800" in claim for claim in untraceable)


def test_rounded_claim_traces_to_a_precise_source(tmp_path):
    """Prose rounds; a 4-decimal artifact must still back a 2-decimal claim."""
    (tmp_path / "manuscript").mkdir()
    (tmp_path / "manuscript" / "tables.md").write_text("0.9800\n", encoding="utf-8")

    manuscript = tmp_path / "manuscript" / "manuscript.md"
    manuscript.write_text("accuracy was 0.98\n", encoding="utf-8")
    assert trace_claims(manuscript, tmp_path) == []


def test_absent_manuscript_traces_nothing(tmp_path):
    assert trace_claims(tmp_path / "nope.md", tmp_path) == []


def test_hardware_numbers_trace_to_job_ids():
    """Every hardware figure must resolve to a provider job id."""
    from pathlib import Path

    if not Path("artifacts/hardware/campaign.json").is_file():
        pytest.skip("no campaign recorded")
    jobs = hardware_job_ids()
    assert jobs, "hardware results must carry job ids"
    assert all(isinstance(j, str) and j for j in jobs)


# --- environment (task 12.7) --------------------------------------------------


def test_environment_matches_the_pins():
    drift = check_environment()
    assert drift == [], f"pinned dependencies drifted: {drift}"


# --- recorded state -----------------------------------------------------------


@pytest.mark.needs_dataset
def test_regeneration_is_numerically_stable(tmp_path):
    """Task 12.3: two regenerations produce identical table content."""
    from pathlib import Path

    from qml_colon.analysis.figures import run as build_figures

    if not Path("artifacts/analysis/hardware_analysis.json").is_file():
        pytest.skip("analysis has not been run")

    tables = Path("manuscript/tables.md")
    build_figures(output_dir=tmp_path / "one", manifest_path=tmp_path / "m1.json")
    first = tables.read_text(encoding="utf-8")
    build_figures(output_dir=tmp_path / "two", manifest_path=tmp_path / "m2.json")
    second = tables.read_text(encoding="utf-8")
    assert first == second


@pytest.mark.needs_dataset
def test_project_manifest_is_clean_in_both_directions():
    from pathlib import Path

    if not Path("artifacts/manifest/manifest.json").is_file():
        pytest.skip("no manifest yet")
    assert validate_manifest() == []


@pytest.mark.needs_dataset
def test_no_artifact_points_outside_the_repository():
    """Regression: a test once recorded an artifact into a pytest tmp_path.

    The entry survived until the temp directory was reaped, leaving production
    provenance pointing at nothing.
    """

    from qml_colon.manifest.store import default_manifest_path, repo_root

    if not default_manifest_path().is_file():
        pytest.skip("no manifest yet")

    root = repo_root().resolve()
    manifest = Manifest(default_manifest_path(), root=root)
    for artifact_id in manifest.artifacts:
        resolved = manifest.resolve(artifact_id).resolve()
        assert resolved.is_relative_to(root), (
            f"{artifact_id} points outside the repository: {resolved}"
        )


@pytest.mark.needs_dataset
def test_generated_tables_exist_and_carry_every_arm():
    from pathlib import Path

    path = Path("manuscript/tables.md")
    if not path.is_file():
        pytest.skip("tables have not been generated")
    text = path.read_text(encoding="utf-8")
    for arm in ("svm_rbf", "logistic_regression", "mlp", "ideal", "unmitigated", "mitigated"):
        assert arm in text, f"{arm} missing from the headline table"
    assert "prototype groups" in text, "the table must state the interval basis"


@pytest.mark.needs_dataset
def test_recorded_analysis_numbers_appear_in_tables():
    from pathlib import Path

    analysis = Path("artifacts/analysis/hardware_analysis.json")
    tables = Path("manuscript/tables.md")
    if not (analysis.is_file() and tables.is_file()):
        pytest.skip("analysis or tables missing")

    payload = json.loads(analysis.read_text(encoding="utf-8"))
    text = tables.read_text(encoding="utf-8")
    for arm in payload["arms"]:
        assert f"{arm['accuracy']:.4f}" in text, (
            f"{arm['arm']} accuracy {arm['accuracy']} is not in the generated table"
        )
