"""Dimensionality reduction and quantum encoding range.

512-d ResNet18 embeddings are reduced to 8 principal components (one per qubit)
and scaled into `[0, π]`.

Both transforms are fitted on **training-split data only**. Fitting PCA or the
scaler on the full set would leak test-set structure into the representation —
a subtler leak than a bad split, and one that survives a correct group split
because it hides in the transform rather than in the sample assignment.

The `[0, π]` range matters twice over. Mechanically it keeps rotation angles
inside one half-period so distinct feature values cannot alias onto the same
quantum state. Statistically it is also a *bandwidth* choice, and therefore sets
the model's inductive bias — see `manuscript/related-work.md` §2.3.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

STAGE = "features.reduce"
STAGE_VERSION = "1"

N_COMPONENTS = 8  # one per qubit
ENCODING_MIN = 0.0
ENCODING_MAX = math.pi


class ReductionError(RuntimeError):
    """Raised when reduction inputs are inconsistent with the split."""


@dataclass
class ReductionResult:
    features: np.ndarray  # (n_samples, N_COMPONENTS), all within [0, pi]
    keys: list[str]
    explained_variance_ratio: list[float]
    explained_variance_total: float
    clipped_below: int = 0
    clipped_above: int = 0
    clipped_by_split: dict[str, int] = field(default_factory=dict)
    max_overshoot_by_split: dict[str, float] = field(default_factory=dict)
    n_fit_samples: int = 0
    fit_split: str = "train"

    def evidence(self) -> dict:
        return {
            "n_components": N_COMPONENTS,
            "encoding_range": [ENCODING_MIN, ENCODING_MAX],
            "fit_split": self.fit_split,
            "n_fit_samples": self.n_fit_samples,
            "explained_variance_ratio": [round(v, 6) for v in self.explained_variance_ratio],
            "explained_variance_total": round(self.explained_variance_total, 6),
            "clipped_below": self.clipped_below,
            "clipped_above": self.clipped_above,
            "clipped_total": self.clipped_below + self.clipped_above,
            "clipped_by_split": self.clipped_by_split,
            # Counts alone cannot distinguish float rounding on the training
            # split (overshoot ~1e-7, benign) from genuine extrapolation on
            # unseen data (overshoot ~1e-1, a real distribution statement).
            "max_overshoot_by_split": {
                k: round(v, 9) for k, v in sorted(self.max_overshoot_by_split.items())
            },
            "observed_min": float(self.features.min()),
            "observed_max": float(self.features.max()),
        }


def reduce_and_scale(
    embeddings: np.ndarray,
    keys: list[str],
    train_keys: set[str],
    split_of: dict[str, str] | None = None,
    n_components: int = N_COMPONENTS,
    seed: int = 0,
) -> ReductionResult:
    """Fit PCA and scaling on the training split, apply to everything.

    `train_keys` is the authority on what may be fitted on. Passing the full key
    set here would silently reintroduce the leak this function exists to prevent,
    so a mismatch against `keys` is an error rather than a warning.
    """
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import MinMaxScaler

    if embeddings.shape[0] != len(keys):
        raise ReductionError(
            f"embeddings has {embeddings.shape[0]} rows but {len(keys)} keys were given"
        )

    key_index = {key: i for i, key in enumerate(keys)}
    unknown = sorted(train_keys - set(key_index))
    if unknown:
        raise ReductionError(
            f"{len(unknown)} training key(s) are absent from the embedding set, "
            f"e.g. {unknown[:5]}"
        )
    if not train_keys:
        raise ReductionError("training split is empty; cannot fit the transforms")

    fit_rows = np.array(sorted(key_index[k] for k in train_keys), dtype=int)
    fit_matrix = embeddings[fit_rows]

    pca = PCA(n_components=n_components, random_state=seed)
    pca.fit(fit_matrix)
    projected = pca.transform(embeddings)

    scaler = MinMaxScaler(feature_range=(ENCODING_MIN, ENCODING_MAX))
    scaler.fit(projected[fit_rows])
    # Widen to float64 before clipping. sklearn preserves the float32 dtype of
    # the embeddings, and clipping a float32 array to pi yields float32(pi) =
    # 3.1415927410..., which is strictly greater than pi in float64 -- an angle
    # past the half-period boundary the encoding range exists to stay inside.
    scaled = scaler.transform(projected).astype(np.float64)

    # Training data lands inside the range by construction. Validation and test
    # can fall outside it, and those values are clipped to the boundary: wrapping
    # them would map distant features onto neighbouring rotation angles.
    below = int((scaled < ENCODING_MIN).sum())
    above = int((scaled > ENCODING_MAX).sum())

    by_split: dict[str, int] = {}
    overshoot_by_split: dict[str, float] = {}
    if split_of:
        overshoot = np.maximum(
            np.maximum(scaled - ENCODING_MAX, 0.0), np.maximum(ENCODING_MIN - scaled, 0.0)
        )
        per_row_count = (overshoot > 0).sum(axis=1)
        per_row_worst = overshoot.max(axis=1)
        for key, row in key_index.items():
            count = int(per_row_count[row])
            if count:
                name = split_of.get(key, "unknown")
                by_split[name] = by_split.get(name, 0) + count
                overshoot_by_split[name] = max(
                    overshoot_by_split.get(name, 0.0), float(per_row_worst[row])
                )

    scaled = np.clip(scaled, ENCODING_MIN, ENCODING_MAX)

    ratios = [float(v) for v in pca.explained_variance_ratio_]
    return ReductionResult(
        features=scaled,
        keys=list(keys),
        explained_variance_ratio=ratios,
        explained_variance_total=float(sum(ratios)),
        clipped_below=below,
        clipped_above=above,
        clipped_by_split=by_split,
        max_overshoot_by_split=overshoot_by_split,
        n_fit_samples=len(fit_rows),
    )
