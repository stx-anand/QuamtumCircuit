#!/usr/bin/env python
"""Run the full local check suite: secret scan, lint, version check, tests.

Mirrors the CI `check` job so a failure can be reproduced locally before push.

    python check.py
    python check.py --skip-versions   # while the environment is still settling
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(name: str, command: list[str]) -> bool:
    print(f"\n{'=' * 70}\n{name}\n{'=' * 70}", flush=True)
    completed = subprocess.run(command, cwd=ROOT)
    ok = completed.returncode == 0
    print(f"-> {'PASS' if ok else 'FAIL'} ({name})", flush=True)
    return ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-versions",
        action="store_true",
        help="skip the pinned-dependency check (useful while installing)",
    )
    args = parser.parse_args(argv)

    py = sys.executable
    steps: list[tuple[str, list[str]]] = [
        ("Secret scan", [py, "-m", "qml_colon.secretscan"]),
        ("Lint", [py, "-m", "ruff", "check", "src", "tests"]),
    ]
    if not args.skip_versions:
        steps.append(("Pinned dependencies", [py, "-m", "qml_colon.versioncheck"]))
    steps.append(("Unit tests", [py, "-m", "pytest", "-q"]))

    results = [(name, run(name, command)) for name, command in steps]

    print(f"\n{'=' * 70}\nSummary\n{'=' * 70}")
    for name, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")

    return 0 if all(ok for _, ok in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
