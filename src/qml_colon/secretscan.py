"""Scan tracked files for committed credentials. Exits non-zero on any finding.

Runs in CI. The `reproducibility-package` spec requires that no provider API
key, token, or instance credential appears in tracked files.

    python -m qml_colon.secretscan
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

# IBM Cloud IAM keys are 44 chars of base64url; IBM Quantum legacy tokens are
# long hex. Both patterns are anchored on their assignment context so an
# ordinary long identifier in prose does not trip the scan.
PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ibm-quantum-token-assignment",
        re.compile(
            r"""(?ix)
            \b(?:qiskit_ibm_token|ibm_quantum_token|api_?token|apikey|api_?key|token)\b
            \s*[:=]\s*
            ['"]([A-Za-z0-9_\-]{32,})['"]
            """
        ),
    ),
    (
        "ibm-cloud-crn",
        re.compile(r"crn:v1:[a-z0-9-]+:(?:public|dedicated):[a-z0-9\-/:.]{20,}"),
    ),
    (
        "generic-secret-assignment",
        re.compile(
            r"""(?ix)
            \b(?:secret|password|passwd|client_secret)\b
            \s*[:=]\s*
            ['"]([^'"\s]{8,})['"]
            """
        ),
    ),
    (
        "private-key-block",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----"),
    ),
]

# Placeholder values that are documentation, not credentials.
ALLOWLIST = re.compile(
    r"(?i)(\byour[_-]?token\b|\bxxx+\b|\.\.\.|<[^>]+>|\bexample\b|\bplaceholder\b"
    r"|\bREDACTED\b|\bdummy\b|\bfake\b|\bchangeme\b)"
)

# Explicit per-line opt-out for synthetic values that must look real — test
# fixtures for this scanner, chiefly. Kept narrow and greppable so an auditor
# can review every suppression in the repository with one search. Test files
# stay in scope: a real leak is as likely to land there as anywhere.
PRAGMA = re.compile(r"#\s*pragma:\s*allowlist[ -]secret", re.IGNORECASE)

SKIP_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".pdf", ".zip", ".gz", ".npy", ".npz",
    ".pyc", ".exe", ".dll", ".so", ".woff", ".woff2", ".ico",
}
SKIP_DIRS = {
    ".git", "artifacts", "__pycache__", ".venv", "venv", ".pytest_cache",
    ".ruff_cache", "node_modules", ".mypy_cache", "build", "dist", "data",
}

# Files that exist to hold credentials and are gitignored by design. Inside a
# git repository `git ls-files` already excludes them; this list keeps the
# non-git fallback walk consistent, so the scan does not flag the very file the
# credential is supposed to live in.
SKIP_FILES = {"credentials.local.toml", ".env"}

MAX_BYTES = 2_000_000


@dataclass(frozen=True)
class Finding:
    path: Path
    line_number: int
    rule: str
    line: str

    def render(self, root: Path) -> str:
        try:
            shown = self.path.relative_to(root)
        except ValueError:
            shown = self.path
        excerpt = self.line.strip()[:120]
        return f"{shown}:{self.line_number}: [{self.rule}] {excerpt}"


def repo_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in [here, *here.parents]:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return Path.cwd()


def tracked_files(root: Path) -> list[Path]:
    """Prefer git's index; fall back to a filtered walk outside a repository."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            capture_output=True,
            check=True,
            timeout=30,
        )
        names = completed.stdout.decode("utf-8", "replace").split("\0")
        return [root / n for n in names if n]
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        return [
            p
            for p in root.rglob("*")
            if p.is_file() and not SKIP_DIRS.intersection(p.relative_to(root).parts)
        ]


def scan_text(path: Path, text: str) -> list[Finding]:
    findings: list[Finding] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if ALLOWLIST.search(line) or PRAGMA.search(line):
            continue
        for rule, pattern in PATTERNS:
            if pattern.search(line):
                findings.append(Finding(path=path, line_number=number, rule=rule, line=line))
                break
    return findings


def scan_file(path: Path) -> list[Finding]:
    if path.suffix.lower() in SKIP_SUFFIXES or path.name in SKIP_FILES:
        return []
    if path.name.startswith(".env."):
        return []
    try:
        if path.stat().st_size > MAX_BYTES:
            return []
        text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return []  # Binary or unreadable; nothing to scan.
    return scan_text(path, text)


def scan_repository(root: Path | None = None) -> list[Finding]:
    root = root or repo_root()
    findings: list[Finding] = []
    for path in tracked_files(root):
        parts = path.relative_to(root).parts if path.is_relative_to(root) else ()
        if SKIP_DIRS.intersection(parts):
            continue
        findings.extend(scan_file(path))
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=None)
    args = parser.parse_args(argv)

    root = args.root or repo_root()
    findings = scan_repository(root)

    if findings:
        print(f"FAIL: {len(findings)} possible credential(s) in tracked files", file=sys.stderr)
        for finding in findings:
            print("  " + finding.render(root), file=sys.stderr)
        print(
            "\nRemove the value, rotate it, and load it via the environment or "
            "credentials.local.toml instead (see qml_colon.credentials).",
            file=sys.stderr,
        )
        return 1

    print("PASS: no credentials found in tracked files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
