"""Report installed dependency versions against the pins in pyproject.toml.

Exits non-zero on any drift. Reproducibility of every published number depends
on the environment matching the pins, so this runs in CI and is the first thing
to check when results move unexpectedly.

    python -m qml_colon.versioncheck
    python -m qml_colon.versioncheck --json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import tomllib

# `sys_platform == 'linux'` and friends. We only need to evaluate the handful of
# marker forms the pins actually use, so this stays a small explicit check
# rather than a dependency on packaging's full marker grammar.
_MARKER_RE = re.compile(r"^\s*sys_platform\s*(==|!=)\s*['\"](?P<value>[^'\"]+)['\"]\s*$")

OK = "ok"
MISSING = "missing"
MISMATCH = "mismatch"
SKIPPED = "skipped"


@dataclass(frozen=True)
class Pin:
    name: str
    expected: str
    marker: str | None = None
    optional_group: str | None = None


@dataclass(frozen=True)
class Result:
    name: str
    expected: str
    installed: str | None
    status: str
    optional_group: str | None = None
    note: str | None = None


def find_pyproject(start: Path | None = None) -> Path:
    """Walk upward from this file to locate pyproject.toml."""
    here = (start or Path(__file__).resolve()).parent
    for candidate in [here, *here.parents]:
        pyproject = candidate / "pyproject.toml"
        if pyproject.is_file():
            return pyproject
    raise FileNotFoundError("pyproject.toml not found above " + str(here))


def _parse_requirement(raw: str, optional_group: str | None = None) -> Pin | None:
    """Parse `name==version; marker`. Returns None for unpinned requirements."""
    requirement, _, marker = raw.partition(";")
    name, sep, expected = requirement.strip().partition("==")
    if not sep:
        return None
    return Pin(
        name=name.strip(),
        expected=expected.strip(),
        marker=marker.strip() or None,
        optional_group=optional_group,
    )


def load_pins(pyproject: Path, include_optional: bool = False) -> list[Pin]:
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    project = data.get("project", {})

    pins: list[Pin] = []
    for raw in project.get("dependencies", []):
        pin = _parse_requirement(raw)
        if pin is not None:
            pins.append(pin)

    if include_optional:
        for group, requirements in project.get("optional-dependencies", {}).items():
            for raw in requirements:
                pin = _parse_requirement(raw, optional_group=group)
                if pin is not None:
                    pins.append(pin)

    return pins


def marker_applies(marker: str | None, platform: str | None = None) -> bool:
    """Evaluate a supported environment marker. Unrecognised markers apply."""
    if marker is None:
        return True
    match = _MARKER_RE.match(marker)
    if match is None:
        return True
    actual = platform if platform is not None else sys.platform
    expected = match.group("value")
    return actual == expected if "==" in marker else actual != expected


def check(pins: list[Pin], platform: str | None = None) -> list[Result]:
    results: list[Result] = []
    for pin in pins:
        if not marker_applies(pin.marker, platform):
            results.append(
                Result(
                    name=pin.name,
                    expected=pin.expected,
                    installed=None,
                    status=SKIPPED,
                    optional_group=pin.optional_group,
                    note=f"marker not satisfied on this platform: {pin.marker}",
                )
            )
            continue

        try:
            installed = version(pin.name)
        except PackageNotFoundError:
            results.append(
                Result(
                    name=pin.name,
                    expected=pin.expected,
                    installed=None,
                    status=MISSING,
                    optional_group=pin.optional_group,
                )
            )
            continue

        # A local version identifier (PEP 440 "+cu130", "+cpu") distinguishes
        # build variants of the same release. It must not fail a pin -- the CUDA
        # and CPU builds of torch are both torch 2.13.0 -- but it does change
        # numerics and device availability, so it is surfaced as a note and
        # lands in the manifest.
        base, _, local = installed.partition("+")
        note = None
        if installed == pin.expected:
            status = OK
        elif base == pin.expected and local:
            status = OK
            note = f"local build tag +{local}"
        else:
            status = MISMATCH

        results.append(
            Result(
                name=pin.name,
                expected=pin.expected,
                installed=installed,
                status=status,
                optional_group=pin.optional_group,
                note=note,
            )
        )
    return results


def has_drift(results: list[Result]) -> bool:
    """Optional-group packages are reported but never fail the check."""
    return any(r.status in (MISSING, MISMATCH) and r.optional_group is None for r in results)


def python_version_ok(pyproject: Path) -> tuple[bool, str]:
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    requires = data.get("project", {}).get("requires-python", "")
    match = re.search(r">=\s*(\d+)\.(\d+)", requires)
    if match is None:
        return True, requires
    minimum = (int(match.group(1)), int(match.group(2)))
    return sys.version_info[:2] >= minimum, requires


def format_report(results: list[Result], py_ok: bool, py_requires: str) -> str:
    symbols = {OK: "ok      ", MISSING: "MISSING ", MISMATCH: "MISMATCH", SKIPPED: "skipped "}
    width = max((len(r.name) for r in results), default=10)

    lines = [
        f"Python {sys.version_info.major}.{sys.version_info.minor}."
        f"{sys.version_info.micro} (requires {py_requires}) "
        f"{'ok' if py_ok else 'TOO OLD'}",
        f"Platform {sys.platform}",
        "",
    ]
    for r in results:
        installed = r.installed or "-"
        group = f"  [{r.optional_group}]" if r.optional_group else ""
        note = f"  ({r.note})" if r.note else ""
        lines.append(
            f"  {symbols[r.status]}  {r.name:<{width}}  "
            f"expected {r.expected:<10} installed {installed}{group}{note}"
        )

    drift = [r for r in results if r.status in (MISSING, MISMATCH) and r.optional_group is None]
    lines.append("")
    if drift or not py_ok:
        lines.append(f"FAIL: {len(drift)} required dependency issue(s)")
        for r in drift:
            fix = (
                f"pip install {r.name}=={r.expected}"
                if r.status == MISSING
                else f"pip install --upgrade --force-reinstall {r.name}=={r.expected}"
            )
            lines.append(f"  {r.name}: {fix}")
        if not py_ok:
            lines.append(f"  python: interpreter does not satisfy {py_requires}")
    else:
        lines.append("PASS: all required dependencies match their pins")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit machine-readable output")
    parser.add_argument(
        "--include-optional",
        action="store_true",
        help="also report optional groups (gpu, dev); never affects exit code",
    )
    args = parser.parse_args(argv)

    pyproject = find_pyproject()
    pins = load_pins(pyproject, include_optional=args.include_optional)
    results = check(pins)
    py_ok, py_requires = python_version_ok(pyproject)
    failed = has_drift(results) or not py_ok

    if args.json:
        print(
            json.dumps(
                {
                    "python": f"{sys.version_info.major}.{sys.version_info.minor}."
                    f"{sys.version_info.micro}",
                    "python_requires": py_requires,
                    "python_ok": py_ok,
                    "platform": sys.platform,
                    "results": [asdict(r) for r in results],
                    "drift": failed,
                },
                indent=2,
            )
        )
    else:
        print(format_report(results, py_ok, py_requires))

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
