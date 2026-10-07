"""Tests for the pinned-dependency check (task 1.3)."""

from __future__ import annotations

import textwrap

import pytest

from qml_colon import versioncheck as vc


@pytest.fixture
def pyproject(tmp_path):
    path = tmp_path / "pyproject.toml"
    path.write_text(
        textwrap.dedent(
            """
            [project]
            name = "sample"
            requires-python = ">=3.10"
            dependencies = [
                "alpha==1.0.0",
                "beta==2.3.4",
                "gamma",
            ]

            [project.optional-dependencies]
            gpu = ["delta==5.0.0; sys_platform == 'linux'"]
            dev = ["epsilon==9.9.9"]
            """
        ).strip(),
        encoding="utf-8",
    )
    return path


def test_load_pins_skips_unpinned(pyproject):
    pins = vc.load_pins(pyproject)
    assert [p.name for p in pins] == ["alpha", "beta"]
    assert all(p.optional_group is None for p in pins)


def test_load_pins_includes_optional_groups(pyproject):
    pins = vc.load_pins(pyproject, include_optional=True)
    by_name = {p.name: p for p in pins}
    assert by_name["delta"].optional_group == "gpu"
    assert by_name["delta"].marker == "sys_platform == 'linux'"
    assert by_name["epsilon"].optional_group == "dev"


@pytest.mark.parametrize(
    ("marker", "platform", "expected"),
    [
        ("sys_platform == 'linux'", "linux", True),
        ("sys_platform == 'linux'", "win32", False),
        ("sys_platform != 'linux'", "win32", True),
        (None, "win32", True),
        ("python_version >= '3.10'", "win32", True),  # unrecognised markers apply
    ],
)
def test_marker_applies(marker, platform, expected):
    assert vc.marker_applies(marker, platform=platform) is expected


def test_gpu_pin_is_skipped_on_windows(pyproject):
    """Design D2: qiskit-aer-gpu has no Windows build, so it must not fail the check."""
    pins = vc.load_pins(pyproject, include_optional=True)
    results = vc.check(pins, platform="win32")
    delta = next(r for r in results if r.name == "delta")
    assert delta.status == vc.SKIPPED
    assert "platform" in (delta.note or "")


def test_missing_and_mismatch_detected(monkeypatch, pyproject):
    installed = {"alpha": "1.0.0", "beta": "0.0.1"}

    def fake_version(name):
        if name not in installed:
            raise vc.PackageNotFoundError(name)
        return installed[name]

    monkeypatch.setattr(vc, "version", fake_version)
    results = vc.check(vc.load_pins(pyproject))
    by_name = {r.name: r for r in results}

    assert by_name["alpha"].status == vc.OK
    assert by_name["beta"].status == vc.MISMATCH
    assert by_name["beta"].installed == "0.0.1"
    assert vc.has_drift(results) is True


def test_optional_drift_does_not_fail(monkeypatch, pyproject):
    """A missing dev/gpu package is reported but must not fail the required check."""

    def fake_version(name):
        if name in ("alpha", "beta"):
            return {"alpha": "1.0.0", "beta": "2.3.4"}[name]
        raise vc.PackageNotFoundError(name)

    monkeypatch.setattr(vc, "version", fake_version)
    results = vc.check(vc.load_pins(pyproject, include_optional=True), platform="linux")

    assert any(r.status == vc.MISSING and r.optional_group for r in results)
    assert vc.has_drift(results) is False


@pytest.mark.parametrize(
    ("installed", "expected_status"),
    [
        ("1.0.0", vc.OK),
        ("1.0.0+cu130", vc.OK),  # CUDA build of the pinned release
        ("1.0.0+cpu", vc.OK),
        ("1.0.1+cu130", vc.MISMATCH),  # different release, tag is irrelevant
        ("0.9.0", vc.MISMATCH),
    ],
)
def test_local_build_tags_satisfy_the_pin(monkeypatch, pyproject, installed, expected_status):
    """torch+cu130 and torch+cpu are both torch 2.13.0; the tag must not fail."""
    monkeypatch.setattr(vc, "version", lambda name: installed if name == "alpha" else "2.3.4")
    results = vc.check(vc.load_pins(pyproject))
    alpha = next(r for r in results if r.name == "alpha")
    assert alpha.status == expected_status


def test_local_build_tag_is_reported(monkeypatch, pyproject):
    """The variant changes device availability, so it must be visible."""
    monkeypatch.setattr(vc, "version", lambda name: "1.0.0+cu130" if name == "alpha" else "2.3.4")
    alpha = next(r for r in vc.check(vc.load_pins(pyproject)) if r.name == "alpha")
    assert alpha.note is not None
    assert "cu130" in alpha.note
    assert alpha.installed == "1.0.0+cu130"


def test_real_pyproject_is_parseable():
    """The project's own pins must load and be fully pinned."""
    pins = vc.load_pins(vc.find_pyproject())
    names = {p.name for p in pins}
    assert {"qiskit", "qiskit-machine-learning", "torch", "numpy"} <= names
    assert all(p.expected for p in pins)
