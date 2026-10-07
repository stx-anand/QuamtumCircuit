"""IBM Quantum credential loading and redaction.

Credentials come from the environment or a gitignored local TOML file, never
from a committed file. Every value loaded here is registered with the redactor
so it cannot reach a log line, a manifest, or a generated figure.

    export QISKIT_IBM_TOKEN=...
    export QISKIT_IBM_INSTANCE=...      # CRN or hub/group/project

or `credentials.local.toml` (gitignored) at the repository root:

    [ibm_quantum]
    token = "..."
    instance = "..."
    channel = "ibm_cloud"
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import tomllib

REDACTED = "***REDACTED***"

# Values registered here are scrubbed from any string passed through redact().
# Module-level because logging and manifest writing happen far from the load
# site, and a credential must never depend on being threaded through by hand.
_SECRETS: set[str] = set()

# Below this length a "secret" is more likely to be a common substring than a
# credential, and blanket-replacing it would corrupt unrelated log text.
_MIN_REDACTABLE_LENGTH = 8

LOCAL_FILE = "credentials.local.toml"


class CredentialsError(RuntimeError):
    """Raised when credentials are required but unavailable or incomplete."""


@dataclass(frozen=True)
class IBMQuantumCredentials:
    token: str = field(repr=False)
    instance: str | None = None
    channel: str = "ibm_cloud"
    source: str = "unknown"

    def __post_init__(self) -> None:
        register_secret(self.token)
        if self.instance:
            register_secret(self.instance)

    def __str__(self) -> str:
        return (
            f"IBMQuantumCredentials(channel={self.channel}, "
            f"instance={REDACTED if self.instance else None}, "
            f"token={REDACTED}, source={self.source})"
        )

    def describe(self) -> dict[str, str | None]:
        """Manifest-safe description. Contains no credential material."""
        return {
            "channel": self.channel,
            "instance_present": str(self.instance is not None),
            "token_present": "True",
            "source": self.source,
        }


def register_secret(value: str | None) -> None:
    if value and len(value) >= _MIN_REDACTABLE_LENGTH:
        _SECRETS.add(value)


def redact(text: str) -> str:
    """Replace every registered secret in `text`.

    Longest first, so a credential that contains another as a substring is not
    left with a recognisable tail after the shorter one is replaced.
    """
    for secret in sorted(_SECRETS, key=len, reverse=True):
        text = text.replace(secret, REDACTED)
    return text


def redact_mapping(data: dict) -> dict:
    """Recursively redact a structure destined for a manifest or log."""

    def _walk(value):
        if isinstance(value, str):
            return redact(value)
        if isinstance(value, dict):
            return {k: _walk(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(_walk(v) for v in value)
        return value

    return _walk(data)


def _repo_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in [here, *here.parents]:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return here


def _from_environment() -> IBMQuantumCredentials | None:
    token = os.environ.get("QISKIT_IBM_TOKEN")
    if not token:
        return None
    return IBMQuantumCredentials(
        token=token,
        instance=os.environ.get("QISKIT_IBM_INSTANCE"),
        channel=os.environ.get("QISKIT_IBM_CHANNEL", "ibm_cloud"),
        source="environment",
    )


def _from_local_file(path: Path) -> IBMQuantumCredentials | None:
    if not path.is_file():
        return None
    section = tomllib.loads(path.read_text(encoding="utf-8")).get("ibm_quantum", {})
    token = section.get("token")
    if not token:
        return None
    return IBMQuantumCredentials(
        token=token,
        instance=section.get("instance"),
        channel=section.get("channel", "ibm_cloud"),
        source=f"file:{path.name}",
    )


def load_credentials(required: bool = True) -> IBMQuantumCredentials | None:
    """Load credentials from the environment, then the local file.

    Raises CredentialsError naming the expected sources when `required` and
    nothing is configured. The message never echoes a partial value.
    """
    credentials = _from_environment() or _from_local_file(_repo_root() / LOCAL_FILE)
    if credentials is not None:
        return credentials
    if not required:
        return None
    raise CredentialsError(
        "No IBM Quantum credentials found. Set QISKIT_IBM_TOKEN (and optionally "
        f"QISKIT_IBM_INSTANCE, QISKIT_IBM_CHANNEL) in the environment, or create "
        f"{LOCAL_FILE} at the repository root with an [ibm_quantum] section. "
        f"{LOCAL_FILE} is gitignored and must never be committed."
    )
