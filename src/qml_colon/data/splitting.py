"""Leakage-free train/validation/test splitting.

The split is disjoint at the *prototype group* level, never the image level: no
source tile may contribute images to more than one split. A random image-level
split of LC25000 places augmented siblings of the same tile on both sides with
~99% probability, which invalidates every downstream number.

Splitting is stratified by class label, so class balance holds by construction
rather than by luck. Group ids are sorted before shuffling, so the result
depends only on the seed and the group set — not on dict or filesystem order.

The emitted manifest is immutable: downstream stages verify its hash before
running (design D8).
"""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from qml_colon.data.ingest import ImageRecord
from qml_colon.manifest.store import hash_json

STAGE = "data.splitting"
STAGE_VERSION = "1"

SPLIT_NAMES = ("train", "validation", "test")

# Design D8: 70/15/15 by group. D8 quotes 350/75/75 for an even 500 groups; the
# published grouping yields 506, so the ratio is applied proportionally and the
# realised counts are recorded in the manifest.
DEFAULT_FRACTIONS = {"train": 0.70, "validation": 0.15, "test": 0.15}

# Each split's class ratio must sit within this many percentage points of the
# working set's own 50/50 ratio.
CLASS_BALANCE_TOLERANCE_PP = 5.0


class SplitError(RuntimeError):
    """Raised when a split violates disjointness, balance, or provenance."""


@dataclass
class SplitManifest:
    """A frozen assignment of prototype groups to splits."""

    seed: int
    fractions: dict[str, float]
    groups: dict[str, list[str]]  # split -> sorted group ids
    images: dict[str, list[str]]  # split -> sorted image keys
    class_balance: dict[str, dict[str, int]] = field(default_factory=dict)
    grouping_method: str = ""
    working_set_hash: str = ""
    stage_version: str = STAGE_VERSION

    def to_dict(self) -> dict:
        return {
            "seed": self.seed,
            "fractions": self.fractions,
            "groups": self.groups,
            "images": self.images,
            "class_balance": self.class_balance,
            "grouping_method": self.grouping_method,
            "working_set_hash": self.working_set_hash,
            "stage_version": self.stage_version,
        }

    @classmethod
    def from_dict(cls, data: dict) -> SplitManifest:
        return cls(
            seed=data["seed"],
            fractions=data["fractions"],
            groups=data["groups"],
            images=data["images"],
            class_balance=data.get("class_balance", {}),
            grouping_method=data.get("grouping_method", ""),
            working_set_hash=data.get("working_set_hash", ""),
            stage_version=data.get("stage_version", STAGE_VERSION),
        )

    def content_hash(self) -> str:
        return hash_json(self.to_dict())

    def split_of(self, image_key: str) -> str | None:
        for name, keys in self.images.items():
            if image_key in keys:
                return name
        return None

    def group_counts(self) -> dict[str, int]:
        return {name: len(ids) for name, ids in self.groups.items()}

    def image_counts(self) -> dict[str, int]:
        return {name: len(keys) for name, keys in self.images.items()}

    def save(self, path: Path) -> str:
        """Write the manifest deterministically. Returns its content hash.

        Refuses to overwrite: the split is frozen once written, and silently
        replacing it is how a study loses track of which split produced which
        result.
        """
        path = Path(path)
        if path.exists():
            existing = SplitManifest.load(path)
            if existing.content_hash() == self.content_hash():
                return self.content_hash()
            raise SplitError(
                f"refusing to overwrite the frozen split manifest at {path} with "
                "different content. Delete it deliberately if you intend to re-split, "
                "and re-run every downstream stage: existing artifacts are keyed to "
                "the old split."
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, sort_keys=True)
        path.write_text(payload, encoding="utf-8")
        return self.content_hash()

    @classmethod
    def load(cls, path: Path) -> SplitManifest:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def working_set_hash(records: list[ImageRecord], assignment: dict[str, str]) -> str:
    """Identity of the (working set, grouping) pair a split was built from."""
    return hash_json(
        [[r.key, r.label_code, assignment[r.key]] for r in sorted(records, key=lambda r: r.key)]
    )


def _allocate(count: int, fractions: dict[str, float]) -> dict[str, int]:
    """Split `count` items by fraction, giving remainders to the largest parts.

    Largest-remainder rather than naive rounding, so the parts always sum to
    `count` exactly and no group is silently dropped.
    """
    exact = {name: count * fractions[name] for name in SPLIT_NAMES}
    allocated = {name: int(exact[name]) for name in SPLIT_NAMES}
    remaining = count - sum(allocated.values())
    order = sorted(SPLIT_NAMES, key=lambda n: (-(exact[n] - allocated[n]), n))
    for i in range(remaining):
        allocated[order[i % len(order)]] += 1
    return allocated


def build_split(
    records: list[ImageRecord],
    assignment: dict[str, str],
    seed: int = 0,
    fractions: dict[str, float] | None = None,
    grouping_method: str = "",
) -> SplitManifest:
    """Build a group-disjoint, class-stratified split.

    Stratifying by class means the group pool for each label is split
    independently, so every split inherits the working set's class ratio to
    within rounding.
    """
    fractions = dict(fractions or DEFAULT_FRACTIONS)
    total = sum(fractions.values())
    if abs(total - 1.0) > 1e-9:
        raise SplitError(f"fractions must sum to 1.0, got {total}")

    groups_by_label: dict[str, set[str]] = {}
    for record in records:
        groups_by_label.setdefault(record.label, set()).add(assignment[record.key])

    rng = random.Random(seed)
    chosen: dict[str, list[str]] = {name: [] for name in SPLIT_NAMES}

    for label in sorted(groups_by_label):
        # Sorted before shuffling so the outcome depends on the seed alone.
        pool = sorted(groups_by_label[label])
        rng.shuffle(pool)
        allocated = _allocate(len(pool), fractions)
        cursor = 0
        for name in SPLIT_NAMES:
            take = allocated[name]
            chosen[name].extend(pool[cursor : cursor + take])
            cursor += take

    groups = {name: sorted(ids) for name, ids in chosen.items()}

    members: dict[str, list[str]] = {}
    for record in records:
        members.setdefault(assignment[record.key], []).append(record.key)

    images = {
        name: sorted(key for gid in ids for key in members.get(gid, []))
        for name, ids in groups.items()
    }

    label_of = {r.key: r.label for r in records}
    balance = {
        name: dict(Counter(label_of[key] for key in keys)) for name, keys in images.items()
    }

    manifest = SplitManifest(
        seed=seed,
        fractions=fractions,
        groups=groups,
        images=images,
        class_balance=balance,
        grouping_method=grouping_method,
        working_set_hash=working_set_hash(records, assignment),
    )
    validate_split(manifest, records)
    return manifest


def validate_split(manifest: SplitManifest, records: list[ImageRecord]) -> None:
    """Assert group disjointness, full coverage, and class balance."""
    for a_index, a in enumerate(SPLIT_NAMES):
        for b in SPLIT_NAMES[a_index + 1 :]:
            overlap = set(manifest.groups[a]) & set(manifest.groups[b])
            if overlap:
                raise SplitError(
                    f"prototype group(s) appear in both {a!r} and {b!r}: "
                    f"{sorted(overlap)[:5]}. A group must belong to exactly one split."
                )

    assigned = [key for keys in manifest.images.values() for key in keys]
    if len(assigned) != len(set(assigned)):
        duplicated = [k for k, n in Counter(assigned).items() if n > 1]
        raise SplitError(f"image(s) assigned to more than one split: {duplicated[:5]}")

    expected = {r.key for r in records}
    if set(assigned) != expected:
        missing = sorted(expected - set(assigned))
        extra = sorted(set(assigned) - expected)
        raise SplitError(
            f"split does not cover the working set exactly: {len(missing)} missing "
            f"(e.g. {missing[:3]}), {len(extra)} unknown (e.g. {extra[:3]})"
        )

    overall = Counter(r.label for r in records)
    overall_total = sum(overall.values())
    for name, counts in manifest.class_balance.items():
        split_total = sum(counts.values())
        if split_total == 0:
            raise SplitError(f"split {name!r} is empty")
        for label, reference in overall.items():
            target_pct = 100.0 * reference / overall_total
            actual_pct = 100.0 * counts.get(label, 0) / split_total
            if abs(actual_pct - target_pct) > CLASS_BALANCE_TOLERANCE_PP:
                raise SplitError(
                    f"class balance in {name!r} for {label!r} is {actual_pct:.1f}%, "
                    f"more than {CLASS_BALANCE_TOLERANCE_PP} points from the working "
                    f"set's {target_pct:.1f}%"
                )


def require_split(path: Path, expected_working_set_hash: str) -> SplitManifest:
    """Load a frozen split, refusing a stale one.

    The `data-pipeline` spec requires a downstream stage to refuse to run when
    the recorded working-set hash does not match the current artifacts.
    """
    path = Path(path)
    if not path.is_file():
        raise SplitError(f"no split manifest at {path}; run the splitting stage first")

    manifest = SplitManifest.load(path)
    if manifest.working_set_hash != expected_working_set_hash:
        raise SplitError(
            f"stale split manifest at {path}: it was built for working set "
            f"{manifest.working_set_hash[:12]}... but the current working set is "
            f"{expected_working_set_hash[:12]}.... Refusing to run. Re-split "
            "deliberately and re-run every downstream stage."
        )
    return manifest
