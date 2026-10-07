"""The pre-declared analysis plan (task 10.14).

Arms, primary metric and significance threshold are fixed *before* hardware
results are analysed, and the plan carries a timestamp that must precede the
earliest job completion. Anything added afterwards is labelled exploratory.

This is what separates a hypothesis test from a search: without it, "which
comparison we report" is a free parameter chosen after seeing the data.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from qml_colon.manifest.store import utc_now

STAGE = "hardware.plan"
STAGE_VERSION = "1"

DEFAULT_PATH = Path("artifacts/analysis/analysis_plan.json")


class PlanError(RuntimeError):
    """Raised when the analysis plan is missing or postdates the results."""


@dataclass
class AnalysisPlan:
    arms: list[str] = field(
        default_factory=lambda: ["ideal", "unmitigated", "mitigated"]
    )
    primary_metric: str = "accuracy"
    secondary_metrics: list[str] = field(
        default_factory=lambda: ["balanced_accuracy", "f1", "roc_auc"]
    )
    significance_threshold: float = 0.05
    significance_test: str = "paired bootstrap over prototype groups (design D7)"
    confidence: float = 0.95
    primary_comparison: str = "mitigated versus unmitigated accuracy on the frozen subset"
    hypotheses: list[str] = field(
        default_factory=lambda: [
            "Hardware accuracy is below ideal statevector accuracy.",
            "Resilience level 2 recovers part of that gap relative to level 0.",
            "AI-assisted transpilation does not reduce two-qubit gate count "
            "further, because the linear-entanglement circuit already routes "
            "at multiplier 1.00 (design D10).",
        ]
    )
    notes: list[str] = field(
        default_factory=lambda: [
            "Intervals resample prototype groups, never images (design D7).",
            "A difference indistinguishable from zero is reported as "
            "inconclusive, not as an improvement.",
            "Unpaired arms cannot yield a mitigation lift (task 10.13).",
            "The quantum model is not expected to beat the classical baselines; "
            "the contribution is the hardware and mitigation analysis.",
        ]
    )
    declared_at: str = field(default_factory=utc_now)
    stage_version: str = STAGE_VERSION

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> AnalysisPlan:
        return cls(**data)

    def save(self, path: Path | None = None) -> Path:
        """Write the plan. Never overwrites: a re-declared plan is not pre-declared."""
        path = Path(path or DEFAULT_PATH)
        if path.exists():
            raise PlanError(
                f"an analysis plan already exists at {path}, declared "
                f"{AnalysisPlan.load(path).declared_at}. Re-declaring after the "
                "fact would defeat its purpose. Add exploratory analyses "
                "separately and label them as such."
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path | None = None) -> AnalysisPlan:
        path = Path(path or DEFAULT_PATH)
        if not path.is_file():
            raise PlanError(
                f"no pre-declared analysis plan at {path}. Declare one before "
                "hardware results are analysed (task 10.14)."
            )
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def require_predates(plan: AnalysisPlan, earliest_completion: str | None) -> None:
    """Verify the plan was declared before the earliest job completed (task 11.1)."""
    if earliest_completion is None:
        return
    declared = datetime.fromisoformat(plan.declared_at)
    completed = datetime.fromisoformat(earliest_completion)
    if declared >= completed:
        raise PlanError(
            f"the analysis plan was declared at {plan.declared_at}, which does not "
            f"precede the earliest hardware job completion at {earliest_completion}. "
            "A plan written after results exist is not pre-declared."
        )


def is_exploratory(analysis_name: str, plan: AnalysisPlan) -> bool:
    """Anything absent from the plan is exploratory and must be labelled (task 11.9)."""
    declared = {plan.primary_metric, *plan.secondary_metrics, plan.primary_comparison}
    return analysis_name not in declared
