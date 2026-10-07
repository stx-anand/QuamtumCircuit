"""Artifact hashing and provenance.

Every artifact the pipeline writes gets a manifest record holding its content
hash, the seed and stage version that produced it, and the upstream artifacts
it derives from. That chain is what makes a published number traceable back to
raw images, and what makes an accidental re-split detectable instead of silent.

Run metadata that is not itself a file — the grouping method, explained
variance, clip counts, the resolved backend — is recorded as an *entry* in the
same manifest, so one document describes the whole run.

All written values pass through credential redaction.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qml_colon.credentials import redact_mapping

MANIFEST_VERSION = 1
_CHUNK = 1 << 20


class ManifestError(RuntimeError):
    """Raised when the manifest is inconsistent with the artifacts on disk."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def hash_json(payload: Any) -> str:
    """Hash a structure by its canonical JSON form.

    Sorted keys and fixed separators, so a dict whose insertion order differs
    between runs still hashes identically. Determinism here is what lets the
    split manifest be compared byte-for-byte across runs.
    """
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hash_bytes(canonical.encode("utf-8"))


@dataclass
class ArtifactRecord:
    artifact_id: str
    path: str
    sha256: str
    stage: str
    stage_version: str
    seed: int | None = None
    upstream: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class VerificationIssue:
    artifact_id: str
    kind: str  # missing_file | hash_mismatch | dangling_upstream | unrecorded_file
    detail: str

    def __str__(self) -> str:
        return f"[{self.kind}] {self.artifact_id}: {self.detail}"


class Manifest:
    """A run manifest backed by a JSON file.

    Reads and writes are whole-document; the manifest is small (hundreds of
    records at most) and atomic replacement is simpler to reason about than
    incremental appends when a run is interrupted.
    """

    def __init__(self, path: Path, root: Path | None = None) -> None:
        self.path = Path(path)
        # Artifact paths are stored relative to `root` so a manifest stays valid
        # when the repository is cloned to a different location.
        self.root = Path(root) if root is not None else self.path.parent.parent
        self.artifacts: dict[str, ArtifactRecord] = {}
        self.entries: dict[str, Any] = {}
        if self.path.is_file():
            self._load()

    # --- persistence ---------------------------------------------------------

    def _load(self) -> None:
        data = json.loads(self.path.read_text(encoding="utf-8"))
        version = data.get("manifest_version")
        if version != MANIFEST_VERSION:
            raise ManifestError(
                f"manifest version {version} is not supported (expected {MANIFEST_VERSION})"
            )
        self.entries = data.get("entries", {})
        self.artifacts = {
            key: ArtifactRecord(**record) for key, record in data.get("artifacts", {}).items()
        }

    def save(self) -> None:
        payload = {
            "manifest_version": MANIFEST_VERSION,
            "updated_at": utc_now(),
            "entries": self.entries,
            "artifacts": {k: asdict(v) for k, v in self.artifacts.items()},
        }
        payload = redact_mapping(payload)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        # Atomic replace: an interrupted save must not leave a truncated
        # manifest, which would look like missing provenance rather than a
        # crash.
        descriptor, temp_name = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True, default=str)
            os.replace(temp_name, self.path)
        except BaseException:
            Path(temp_name).unlink(missing_ok=True)
            raise

    # --- recording -----------------------------------------------------------

    def record_entry(self, key: str, value: Any) -> None:
        """Record a non-file fact about the run."""
        self.entries[key] = redact_mapping({"v": value})["v"]

    def get_entry(self, key: str, default: Any = None) -> Any:
        return self.entries.get(key, default)

    def record_artifact(
        self,
        artifact_id: str,
        path: Path,
        stage: str,
        stage_version: str,
        seed: int | None = None,
        upstream: list[str] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> ArtifactRecord:
        """Hash `path` and record it. The file must already exist."""
        path = Path(path)
        if not path.is_file():
            raise ManifestError(f"cannot record {artifact_id!r}: no file at {path}")

        for parent in upstream or []:
            if parent not in self.artifacts:
                raise ManifestError(
                    f"cannot record {artifact_id!r}: upstream {parent!r} is not in the manifest"
                )

        try:
            stored_path = str(path.resolve().relative_to(self.root.resolve()))
        except ValueError:
            stored_path = str(path.resolve())

        record = ArtifactRecord(
            artifact_id=artifact_id,
            path=stored_path,
            sha256=hash_file(path),
            stage=stage,
            stage_version=stage_version,
            seed=seed,
            upstream=list(upstream or []),
            extra=extra or {},
        )
        self.artifacts[artifact_id] = record
        return record

    def resolve(self, artifact_id: str) -> Path:
        record = self.artifacts.get(artifact_id)
        if record is None:
            raise ManifestError(f"unknown artifact {artifact_id!r}")
        candidate = Path(record.path)
        return candidate if candidate.is_absolute() else self.root / candidate

    def require_hash(self, artifact_id: str, expected_sha256: str) -> None:
        """Guard a downstream stage against a stale upstream artifact.

        The `data-pipeline` spec requires a stage to refuse to run when the
        recorded working-set hash does not match the current artifacts.
        """
        record = self.artifacts.get(artifact_id)
        if record is None:
            raise ManifestError(
                f"artifact {artifact_id!r} is not recorded; cannot verify it before use"
            )
        if record.sha256 != expected_sha256:
            raise ManifestError(
                f"artifact {artifact_id!r} hash mismatch: manifest records "
                f"{record.sha256[:12]}... but {expected_sha256[:12]}... was required. "
                "The upstream artifact changed; re-run the dependent stages rather "
                "than mixing artifacts from different runs."
            )

    # --- verification --------------------------------------------------------

    def verify(self, check_unrecorded: bool = False) -> list[VerificationIssue]:
        """Confirm every record matches disk and every upstream link resolves.

        Returns issues in artifact order; empty means the chain is intact.
        """
        issues: list[VerificationIssue] = []
        for artifact_id, record in sorted(self.artifacts.items()):
            path = self.resolve(artifact_id)
            if not path.is_file():
                issues.append(
                    VerificationIssue(artifact_id, "missing_file", f"no file at {record.path}")
                )
            elif hash_file(path) != record.sha256:
                issues.append(
                    VerificationIssue(
                        artifact_id,
                        "hash_mismatch",
                        f"content of {record.path} does not match the hash recorded by "
                        f"stage {record.stage!r}",
                    )
                )
            for parent in record.upstream:
                if parent not in self.artifacts:
                    issues.append(
                        VerificationIssue(
                            artifact_id, "dangling_upstream", f"upstream {parent!r} is not recorded"
                        )
                    )

        if check_unrecorded:
            recorded = {self.resolve(a).resolve() for a in self.artifacts}
            store = self.root / "artifacts"
            if store.is_dir():
                for path in store.rglob("*"):
                    if not path.is_file() or path.resolve() == self.path.resolve():
                        continue
                    if path.resolve() not in recorded:
                        rel = path.relative_to(self.root)
                        issues.append(
                            VerificationIssue(str(rel), "unrecorded_file", "not in the manifest")
                        )

        return issues


def default_manifest_path(root: Path | None = None) -> Path:
    root = root or repo_root()
    return root / "artifacts" / "manifest" / "manifest.json"


def repo_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in [here, *here.parents]:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return Path.cwd()
