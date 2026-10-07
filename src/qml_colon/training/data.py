"""Split-aware access to the emitted features, with a test-split guard.

Every read goes through `access()`, which records the split it touched. That log
is what lets a test assert the test split was never read during training — the
`hybrid-training` spec requires it, and an accidental peek is otherwise
invisible until the results are already written up.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from qml_colon.data.splitting import SplitManifest

STAGE = "training.data"
STAGE_VERSION = "1"

DEFAULT_FEATURES_DIR = Path("artifacts/features")


class DataAccessError(RuntimeError):
    """Raised when a stage reads a split it is not permitted to read."""


@dataclass
class AccessRecord:
    split: str
    epoch: int | None
    n: int


@dataclass
class TrainingData:
    """Features, labels and prototype groups, addressable by split."""

    features: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    keys: np.ndarray
    split: SplitManifest
    sealed_splits: frozenset[str] = frozenset({"test"})
    access_log: list[AccessRecord] = field(default_factory=list)
    _index: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        position = {str(k): i for i, k in enumerate(self.keys)}
        for name, member_keys in self.split.images.items():
            self._index[name] = np.array(
                sorted(position[k] for k in member_keys if k in position), dtype=int
            )

    @classmethod
    def load(
        cls,
        features_dir: Path | None = None,
        split_path: Path | None = None,
        sealed_splits: frozenset[str] = frozenset({"test"}),
    ) -> TrainingData:
        features_dir = Path(features_dir or DEFAULT_FEATURES_DIR)
        split_path = Path(split_path or "artifacts/data/split.json")
        return cls(
            features=np.load(features_dir / "quantum_features.npy"),
            labels=np.load(features_dir / "quantum_labels.npy"),
            groups=np.load(features_dir / "quantum_groups.npy", allow_pickle=True),
            keys=np.load(features_dir / "quantum_keys.npy", allow_pickle=True),
            split=SplitManifest.load(split_path),
            sealed_splits=sealed_splits,
        )

    def access(
        self, split: str, epoch: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read one split, recording the access.

        Sealed splits (the test split during training) raise rather than
        returning data, so the guard is enforced and not merely observed.
        """
        if split not in self._index:
            raise DataAccessError(f"unknown split {split!r}; have {sorted(self._index)}")
        if split in self.sealed_splits:
            raise DataAccessError(
                f"split {split!r} is sealed for this stage. Reading it here would "
                "contaminate model selection. Unseal it deliberately in the "
                "evaluation stage."
            )
        rows = self._index[split]
        self.access_log.append(AccessRecord(split=split, epoch=epoch, n=len(rows)))
        return self.features[rows], self.labels[rows], self.groups[rows]

    def unsealed(self, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read a sealed split. Only the evaluation stage may call this."""
        rows = self._index[split]
        self.access_log.append(AccessRecord(split=split, epoch=None, n=len(rows)))
        return self.features[rows], self.labels[rows], self.groups[rows]

    def reads_of(self, split: str) -> int:
        return sum(1 for record in self.access_log if record.split == split)

    def size(self, split: str) -> int:
        return len(self._index[split])


def subsample(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    n: int,
    seed: int,
    epoch: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw `n` samples for one epoch (design D3).

    Seeded by (seed, epoch) so the draw is fresh each epoch yet reproducible
    for the run as a whole. Returns the full split unchanged when `n` covers it.
    """
    total = len(features)
    if n <= 0 or n >= total:
        return features, labels
    rng = np.random.default_rng([seed, epoch])
    rows = rng.choice(total, size=n, replace=False)
    return features[rows], labels[rows]
