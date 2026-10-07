"""IBM Quantum backend discovery and resolution.

Backends are resolved at run time by filtering the account's device list, never
by a hardcoded name (design D6). The roadmap named `ibm_montecarlo`, which could
not be verified against IBM's published Heron fleet; fleet composition also
changes over a 24-week study, so a name valid in week 1 may be retired by
week 16. A pinned name is validated against the account before submission.

    python -m qml_colon.hardware.backends            # enumerate and record
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from qml_colon.credentials import CredentialsError, load_credentials
from qml_colon.manifest.store import Manifest, default_manifest_path, repo_root, utc_now

STAGE = "hardware.backends"
STAGE_VERSION = "1"

# Design D6 filters. Heron is the target family; the minimum width is a floor,
# not a request for a large device — the circuit uses 8 qubits.
DEFAULT_PROCESSOR_FAMILIES = ("Heron",)
DEFAULT_MIN_QUBITS = 8


class BackendError(RuntimeError):
    """Raised when no backend satisfies the configured filters."""


@dataclass
class BackendInfo:
    name: str
    num_qubits: int
    processor_family: str | None
    processor_revision: str | None
    simulator: bool
    operational: bool
    pending_jobs: int | None
    basis_gates: list[str]

    def matches(
        self,
        families: tuple[str, ...] | None,
        min_qubits: int,
    ) -> tuple[bool, str]:
        """Return whether this backend passes the filters, and why not if it fails."""
        if self.simulator:
            return False, "is a simulator"
        if not self.operational:
            return False, "not operational"
        if self.num_qubits < min_qubits:
            return False, f"has {self.num_qubits} qubits, need >= {min_qubits}"
        if families:
            family = (self.processor_family or "").lower()
            if not any(f.lower() == family for f in families):
                return False, (
                    f"processor family {self.processor_family!r} not in {list(families)}"
                )
        return True, "ok"


class NoInstanceError(BackendError):
    """The credentials authenticate but the account has no Runtime instance."""


def _service(credentials=None):
    from qiskit_ibm_runtime import QiskitRuntimeService

    credentials = credentials or load_credentials()
    kwargs = {"channel": credentials.channel, "token": credentials.token}
    if credentials.instance:
        kwargs["instance"] = credentials.instance

    try:
        return QiskitRuntimeService(**kwargs)
    except Exception as error:
        # A valid key on an account with no provisioned service instance surfaces
        # as "No matching instances found", which reads like a filter bug rather
        # than missing setup. Distinguish the two so the fix is obvious.
        if "no matching instances" in str(error).lower():
            raise NoInstanceError(
                "The API key authenticated, but this IBM Cloud account has no "
                "Qiskit Runtime service instance.\n"
                "Create one (the Open Plan is free) at "
                "https://quantum.cloud.ibm.com, then re-run this command.\n"
                "If the account has several instances, pin one by setting "
                "`instance` (its CRN) in credentials.local.toml.\n"
                f"Provider reported: {error}"
            ) from error
        raise


def _describe(backend) -> BackendInfo:
    configuration = None
    # Backend objects expose configuration differently across provider versions;
    # absence is not an error, we just fall back to attributes on the backend.
    with contextlib.suppress(Exception):
        configuration = backend.configuration()

    def attribute(name, default=None):
        value = getattr(backend, name, None)
        if value is None and configuration is not None:
            value = getattr(configuration, name, None)
        return default if value is None else value

    try:
        pending = backend.status().pending_jobs
    except Exception:  # noqa: BLE001 - status is a live call and may fail
        pending = None

    try:
        operational = bool(backend.status().operational)
    except Exception:  # noqa: BLE001
        operational = True

    return BackendInfo(
        name=backend.name if isinstance(backend.name, str) else str(backend.name),
        num_qubits=int(attribute("num_qubits", 0) or 0),
        processor_family=(attribute("processor_type") or {}).get("family")
        if isinstance(attribute("processor_type"), dict)
        else None,
        processor_revision=str((attribute("processor_type") or {}).get("revision"))
        if isinstance(attribute("processor_type"), dict)
        else None,
        simulator=bool(attribute("simulator", False)),
        operational=operational,
        pending_jobs=pending,
        basis_gates=list(attribute("basis_gates", []) or []),
    )


def list_backends(service=None) -> list[BackendInfo]:
    service = service or _service()
    return [_describe(b) for b in service.backends()]


def resolve_backend(
    service=None,
    families: tuple[str, ...] | None = DEFAULT_PROCESSOR_FAMILIES,
    min_qubits: int = DEFAULT_MIN_QUBITS,
    pinned_name: str | None = None,
) -> BackendInfo:
    """Resolve the target device: pinned-and-validated, or least busy.

    Fails before any submission, listing every device considered and the filter
    that excluded each — a late failure after the whole pipeline has run is the
    outcome design D6 exists to prevent.
    """
    service = service or _service()
    available = list_backends(service)

    if pinned_name:
        for info in available:
            if info.name == pinned_name:
                return info
        raise BackendError(
            f"configured backend {pinned_name!r} is not available to this account. "
            f"Available: {sorted(i.name for i in available)}"
        )

    eligible: list[BackendInfo] = []
    rejected: list[str] = []
    for info in available:
        ok, reason = info.matches(families, min_qubits)
        (eligible.append(info) if ok else rejected.append(f"{info.name}: {reason}"))

    if not eligible:
        raise BackendError(
            "no available device satisfies the configured filters "
            f"(families={list(families) if families else 'any'}, min_qubits={min_qubits}). "
            "Devices considered:\n  " + "\n  ".join(rejected or ["<none returned>"])
        )

    # Least busy; unknown queue depth sorts last so it is never preferred blindly.
    return min(
        eligible,
        key=lambda i: (i.pending_jobs if i.pending_jobs is not None else 1 << 30, i.name),
    )


def record_account_snapshot(manifest_path: Path | None = None) -> dict:
    """Enumerate the account's devices and record them (task 1.5, assumption A1)."""
    credentials = load_credentials()
    service = _service(credentials)
    backends = list_backends(service)

    families = sorted({b.processor_family for b in backends if b.processor_family})
    snapshot = {
        "queried_at": utc_now(),
        "channel": credentials.channel,
        "backend_count": len(backends),
        "processor_families": families,
        "backends": [asdict(b) for b in backends],
    }

    root = repo_root()
    manifest = Manifest(manifest_path or default_manifest_path(root), root=root)
    manifest.record_entry("ibm_account", snapshot)
    manifest.record_entry("ibm_credentials", credentials.describe())
    manifest.save()
    return snapshot


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-qubits", type=int, default=DEFAULT_MIN_QUBITS)
    parser.add_argument(
        "--family",
        action="append",
        default=None,
        help="processor family filter, repeatable (default: Heron)",
    )
    args = parser.parse_args(argv)

    try:
        snapshot = record_account_snapshot()
    except CredentialsError as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1
    except Exception as error:  # noqa: BLE001 - surface provider errors verbatim
        print(f"FAILED to query IBM Quantum: {type(error).__name__}: {error}", file=sys.stderr)
        return 1

    print(f"channel: {snapshot['channel']}")
    print(f"devices visible: {snapshot['backend_count']}")
    print(f"processor families: {snapshot['processor_families'] or '(none reported)'}\n")

    header = f"  {'name':<22} {'qubits':>6}  {'family':<10} {'rev':<5} {'queue':>6}  status"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for b in sorted(snapshot["backends"], key=lambda x: (-x["num_qubits"], x["name"])):
        status = "operational" if b["operational"] else "DOWN"
        if b["simulator"]:
            status += " (simulator)"
        queue = "-" if b["pending_jobs"] is None else b["pending_jobs"]
        print(
            f"  {b['name']:<22} {b['num_qubits']:>6}  {(b['processor_family'] or '-'):<10} "
            f"{(b['processor_revision'] or '-'):<5} {queue:>6}  {status}"
        )

    families = tuple(args.family) if args.family else DEFAULT_PROCESSOR_FAMILIES
    try:
        chosen = resolve_backend(families=families, min_qubits=args.min_qubits)
        print(f"\nleast-busy match: {chosen.name} ({chosen.num_qubits} qubits, "
              f"queue={chosen.pending_jobs}, family={chosen.processor_family})")
    except BackendError as error:
        print(f"\nno match for the default filters:\n{error}")

    print("\nrecorded to the run manifest under 'ibm_account'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
