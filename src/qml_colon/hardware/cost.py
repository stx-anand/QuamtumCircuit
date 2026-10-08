"""QPU time estimation and the budget ceiling.

The Open Plan grants roughly 600 QPU-seconds per month, so cost accounting here
is a hard gate rather than bookkeeping: a submission that would breach the
ceiling is withheld, and already-collected results are preserved.

Resilience level 2 is the reason this matters. Zero-noise extrapolation runs the
circuit at several noise factors, so a mitigated arm costs a multiple of an
unmitigated one at the same shot count -- the mitigated arm is not "the same
experiment with a flag set".
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from qml_colon.manifest.store import utc_now

STAGE = "hardware.cost"
STAGE_VERSION = "2"

# Open Plan, confirmed for this account (design A1).
DEFAULT_CEILING_SECONDS = 600.0

# CALIBRATED FROM MEASUREMENT, 2026-08-17, ibm_marrakesh (Heron r2).
#
# The first campaign (100 samples, 4,096 shots) was estimated at 35.1s and
# actually consumed 468s -- a 13.3x underestimate that nearly exhausted a 600s
# monthly budget in one run. The budget gate did not fire because the estimate,
# not the ceiling, was wrong. Values below are derived from the observed usage:
#
#   unmitigated  111s -> 111 / (100 * 4096) = 2.71e-04 s/shot
#   mitigated    357s -> 357 / 111          = 3.22x resilience-2 multiplier
#
# A 1.3x safety factor is applied on top, because a cost gate that
# underestimates is worse than useless -- it grants false confidence. It is
# applied ONCE, to the seconds per shot, so every estimate is 1.3x its measured
# cost.
#
# Stage version 2 (2026-10-08): version 1 also applied it to the resilience-2
# multiplier, compounding to 1.69x for a mitigated arm: 606s estimated for an
# arm measured at 357s. With a 600s allowance less the round-2 margin, that arm
# could never be submitted -- round 1's own mitigated arm would have been
# refused. Round 2's unmitigated arms measured 110s against round 1's 111s, so
# the per-shot calibration still holds.
MEASURED_SECONDS_PER_SHOT = 2.71e-4
SAFETY_FACTOR = 1.3
SECONDS_PER_SHOT = MEASURED_SECONDS_PER_SHOT * SAFETY_FACTOR
PER_PUB_OVERHEAD_SECONDS = 2.0

# Measured at 3.22x rather than the 6.0x implied by counting ZNE noise factors
# times twirling variants: the provider evidently shares work across variants.
# Used as measured: the safety factor is already in SECONDS_PER_SHOT.
ZNE_NOISE_FACTORS = 3
TWIRLING_VARIANTS = 2
MEASURED_RESILIENCE_2_MULTIPLIER = 3.22

RESILIENCE_MULTIPLIER = {
    0: 1.0,
    1: 1.0,
    2: MEASURED_RESILIENCE_2_MULTIPLIER,
}


class BudgetError(RuntimeError):
    """Raised when a submission would breach the configured QPU ceiling."""


@dataclass
class CostEstimate:
    arm: str
    resilience_level: int
    n_samples: int
    shots: int
    multiplier: float
    circuit_evaluations: int
    estimated_seconds: float

    def as_row(self) -> dict:
        return {
            **asdict(self),
            "estimated_seconds": round(self.estimated_seconds, 3),
        }


@dataclass
class CostLedger:
    """Cumulative QPU usage against the ceiling."""

    ceiling_seconds: float = DEFAULT_CEILING_SECONDS
    consumed_seconds: float = 0.0
    entries: list[dict] = field(default_factory=list)

    @property
    def remaining_seconds(self) -> float:
        return self.ceiling_seconds - self.consumed_seconds

    def record(self, job_id: str, arm: str, seconds: float) -> None:
        self.consumed_seconds += seconds
        self.entries.append(
            {
                "job_id": job_id,
                "arm": arm,
                "seconds": round(seconds, 3),
                "cumulative_seconds": round(self.consumed_seconds, 3),
                "recorded_at": utc_now(),
            }
        )

    def check(self, estimate: CostEstimate) -> None:
        """Withhold a submission that would breach the ceiling (task 10.12)."""
        projected = self.consumed_seconds + estimate.estimated_seconds
        if projected > self.ceiling_seconds:
            raise BudgetError(
                f"withholding the {estimate.arm!r} submission: it would take "
                f"cumulative QPU usage to {projected:.1f}s against a "
                f"{self.ceiling_seconds:.1f}s ceiling "
                f"({self.consumed_seconds:.1f}s already used, this batch "
                f"{estimate.estimated_seconds:.1f}s). Reduce shots or the "
                "evaluation subset, or raise the ceiling deliberately. "
                "Collected results are preserved."
            )

    def to_dict(self) -> dict:
        return {
            "ceiling_seconds": self.ceiling_seconds,
            "consumed_seconds": round(self.consumed_seconds, 3),
            "remaining_seconds": round(self.remaining_seconds, 3),
            "entries": self.entries,
        }

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, ceiling_seconds: float = DEFAULT_CEILING_SECONDS) -> CostLedger:
        path = Path(path)
        if not path.is_file():
            return cls(ceiling_seconds=ceiling_seconds)
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            ceiling_seconds=data.get("ceiling_seconds", ceiling_seconds),
            consumed_seconds=data.get("consumed_seconds", 0.0),
            entries=data.get("entries", []),
        )


def estimate(
    arm: str,
    n_samples: int,
    shots: int,
    resilience_level: int,
) -> CostEstimate:
    """Estimate QPU seconds for one arm before submitting it (task 10.12)."""
    if resilience_level not in RESILIENCE_MULTIPLIER:
        raise BudgetError(
            f"unknown resilience level {resilience_level}; "
            f"expected one of {sorted(RESILIENCE_MULTIPLIER)}"
        )

    multiplier = RESILIENCE_MULTIPLIER[resilience_level]
    evaluations = int(round(n_samples * shots * multiplier))
    seconds = evaluations * SECONDS_PER_SHOT + PER_PUB_OVERHEAD_SECONDS

    return CostEstimate(
        arm=arm,
        resilience_level=resilience_level,
        n_samples=n_samples,
        shots=shots,
        multiplier=multiplier,
        circuit_evaluations=evaluations,
        estimated_seconds=seconds,
    )


def estimate_campaign(
    n_samples: int,
    shots: int,
    arms=((0, "unmitigated"), (2, "mitigated")),
) -> tuple[list[CostEstimate], float]:
    """Estimate the whole matched-arm campaign."""
    estimates = [
        estimate(name, n_samples, shots, level) for level, name in arms
    ]
    return estimates, sum(e.estimated_seconds for e in estimates)


def affordable_shots(
    n_samples: int,
    ceiling_seconds: float = DEFAULT_CEILING_SECONDS,
    arms=((0, "unmitigated"), (2, "mitigated")),
    candidates=(256, 512, 1024, 2048, 4096, 8192),
) -> list[dict]:
    """Which shot counts fit the budget, for a deliberate trade-off.

    The shot-noise bridge showed the accuracy cost of fewer shots is small
    (0.0041 at 1,024 versus 0.0006 at 4,096), so this is a real lever rather
    than a compromise.
    """
    rows = []
    for shots in candidates:
        estimates, total = estimate_campaign(n_samples, shots, arms)
        rows.append(
            {
                "shots": shots,
                "estimated_seconds": round(total, 2),
                "fits_budget": total <= ceiling_seconds,
                "fraction_of_ceiling": round(total / ceiling_seconds, 4),
                "per_arm": {e.arm: round(e.estimated_seconds, 2) for e in estimates},
            }
        )
    return rows
