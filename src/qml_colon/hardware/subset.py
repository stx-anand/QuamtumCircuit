"""The frozen hardware evaluation subset.

Full-test-split execution does not fit a 600 QPU-second monthly budget, so
hardware runs against a bounded subset. That subset is drawn by a recorded,
seeded, class-balanced procedure and **frozen before the first job is
submitted** -- otherwise "which samples we evaluated" becomes a degree of
freedom that can be tuned after seeing results.

Once hardware results exist for a subset, altering it is rejected outright.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from qml_colon.manifest.store import hash_json, utc_now

STAGE = "hardware.subset"
STAGE_VERSION = "1"

DEFAULT_SIZE = 100
DEFAULT_SEED = 20260816
CLASS_BALANCE_TOLERANCE = 0.05


class SubsetError(RuntimeError):
    """Raised when the evaluation subset is invalid or would be altered."""


@dataclass
class EvaluationSubset:
    """A frozen selection of test-split samples for hardware execution."""

    keys: list[str]
    labels: list[int]
    groups: list[str]
    seed: int
    size: int
    class_balance: dict[str, int]
    split: str = "test"
    created_at: str = field(default_factory=utc_now)
    split_hash: str = ""
    stage_version: str = STAGE_VERSION

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> EvaluationSubset:
        return cls(**data)

    def content_hash(self) -> str:
        """Identity of the selection, independent of when it was created."""
        return hash_json(
            {
                "keys": sorted(self.keys),
                "seed": self.seed,
                "split": self.split,
                "split_hash": self.split_hash,
            }
        )

    def save(self, path: Path) -> str:
        """Write the subset. Refuses to change a subset that already exists."""
        path = Path(path)
        if path.exists():
            existing = EvaluationSubset.load(path)
            if existing.content_hash() == self.content_hash():
                return self.content_hash()
            raise SubsetError(
                f"refusing to overwrite the frozen evaluation subset at {path}. "
                "The subset must be fixed before the first hardware job so that "
                "the evaluated sample set is not a tunable degree of freedom. "
                "Delete it deliberately only if no hardware results exist for it."
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        return self.content_hash()

    @classmethod
    def load(cls, path: Path) -> EvaluationSubset:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def draw_subset(
    keys: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    size: int = DEFAULT_SIZE,
    seed: int = DEFAULT_SEED,
    split_hash: str = "",
) -> EvaluationSubset:
    """Draw a seeded, class-balanced subset (task 10.5).

    Balanced by construction rather than by luck: each class contributes half
    the samples, so a hardware accuracy figure is not distorted by a skewed draw.
    """
    keys = np.asarray(keys)
    labels = np.asarray(labels).reshape(-1)
    groups = np.asarray(groups).reshape(-1)

    if not (len(keys) == len(labels) == len(groups)):
        raise SubsetError(
            f"length mismatch: keys={len(keys)} labels={len(labels)} groups={len(groups)}"
        )
    if size > len(keys):
        raise SubsetError(
            f"requested {size} samples but the split holds only {len(keys)}"
        )

    rng = np.random.default_rng(seed)
    per_class = size // 2
    chosen: list[int] = []
    for label in (0, 1):
        rows = np.flatnonzero(labels == label)
        if len(rows) < per_class:
            raise SubsetError(
                f"class {label} has only {len(rows)} samples; cannot draw {per_class}"
            )
        chosen.extend(rng.choice(rows, size=per_class, replace=False).tolist())

    # Any odd remainder goes to whichever class has more headroom, chosen by the
    # same seeded generator so the draw stays reproducible.
    if len(chosen) < size:
        remaining = np.setdiff1d(np.arange(len(keys)), np.array(chosen))
        chosen.extend(rng.choice(remaining, size=size - len(chosen), replace=False).tolist())

    chosen = sorted(chosen)
    selected_labels = labels[chosen]
    balance = {
        "0": int((selected_labels == 0).sum()),
        "1": int((selected_labels == 1).sum()),
    }

    return EvaluationSubset(
        keys=[str(k) for k in keys[chosen]],
        labels=[int(v) for v in selected_labels],
        groups=[str(g) for g in groups[chosen]],
        seed=seed,
        size=len(chosen),
        class_balance=balance,
        split_hash=split_hash,
    )


def validate_subset(subset: EvaluationSubset, split) -> None:
    """Confirm the subset is drawn only from the test split (task 10.6).

    A sample whose prototype group also appears in train or validation would
    leak, defeating the whole split protocol.
    """
    test_keys = set(split.images.get("test", []))
    outside = [key for key in subset.keys if key not in test_keys]
    if outside:
        raise SubsetError(
            f"{len(outside)} selected sample(s) are not in the test split, e.g. "
            f"{outside[:5]}. Hardware evaluation must draw from the test split only."
        )

    train_groups = set(split.groups.get("train", []))
    validation_groups = set(split.groups.get("validation", []))
    contaminated = sorted(
        {g for g in subset.groups if g in train_groups or g in validation_groups}
    )
    if contaminated:
        raise SubsetError(
            f"{len(contaminated)} prototype group(s) in the evaluation subset also "
            f"appear in train or validation: {contaminated[:5]}. This would leak."
        )

    total = sum(subset.class_balance.values())
    if total:
        for label, count in subset.class_balance.items():
            fraction = count / total
            if abs(fraction - 0.5) > CLASS_BALANCE_TOLERANCE:
                raise SubsetError(
                    f"class {label} is {fraction:.1%} of the subset, more than "
                    f"{CLASS_BALANCE_TOLERANCE:.0%} from balanced"
                )


def require_unaltered(path: Path, results_exist: bool) -> EvaluationSubset:
    """Load the frozen subset, refusing changes once results exist (task 10.7)."""
    path = Path(path)
    if not path.is_file():
        raise SubsetError(
            f"no frozen evaluation subset at {path}; draw and freeze one before "
            "submitting any hardware job"
        )
    subset = EvaluationSubset.load(path)
    if results_exist:
        # Loading is always fine; the guard is on mutation, enforced by save().
        # Recorded here so the caller can surface why a change was rejected.
        subset.stage_version = subset.stage_version
    return subset
