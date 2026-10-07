"""Data pipeline tests: ingestion, grouping, splitting, provenance.

Synthetic fixtures keep the default run fast and hermetic. Tests that need the
real 1.76 GB LC25000 download are marked `needs_dataset`.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from qml_colon.data import grouping, ingest, splitting
from qml_colon.data.grouping import GroupingError
from qml_colon.data.ingest import ImageRecord, IngestError
from qml_colon.data.splitting import SplitError, SplitManifest, build_split, working_set_hash
from qml_colon.manifest.store import Manifest, ManifestError, hash_json

# --- fixtures -----------------------------------------------------------------


def make_records(groups_per_class: int = 250, per_group: int = 6) -> tuple[list[ImageRecord], dict]:
    """A synthetic working set with the same shape as LC25000 colon.

    250 groups per class matches the real prototype count so the validation
    thresholds are exercised as configured. Members per group are reduced from
    the real ~20 purely to keep the fixture fast.
    """
    records: list[ImageRecord] = []
    assignment: dict[str, str] = {}
    for class_dir, label, code in (
        ("colon_aca", "colon_adenocarcinoma", 1),
        ("colon_n", "colon_benign", 0),
    ):
        for g in range(groups_per_class):
            gid = f"{class_dir}:{g}"
            for m in range(per_group):
                key = f"{class_dir}_{g}_{m}"
                records.append(
                    ImageRecord(
                        key=key,
                        path=Path(f"/synthetic/{class_dir}/{key}.jpeg"),
                        label=label,
                        label_code=code,
                        class_dir=class_dir,
                    )
                )
                assignment[key] = gid
    records.sort()
    return records, assignment


@pytest.fixture
def working_set():
    return make_records()


# --- ingestion ----------------------------------------------------------------


def _make_tree(root: Path, counts: dict[str, int], nested: bool = False) -> Path:
    for class_dir, n in counts.items():
        target = root / ("Train and Validation Set" if nested else "") / class_dir
        target.mkdir(parents=True, exist_ok=True)
        for i in range(1, n + 1):
            (target / f"{class_dir}{i}.jpeg").write_bytes(b"\xff\xd8\xff")
    return root


def test_ingest_rejects_short_class(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "EXPECTED_PER_CLASS", 10)
    _make_tree(tmp_path, {"colon_aca": 10, "colon_n": 4})
    with pytest.raises(IngestError) as excinfo:
        ingest.ingest(tmp_path)
    message = str(excinfo.value)
    assert "colon_n" in message
    assert "found 4" in message
    assert "no artifacts written" in message


def test_ingest_pools_across_vendor_split_dirs(tmp_path, monkeypatch):
    """The Kaggle mirror's Test/Train dirs are a leaky random split; pool them."""
    monkeypatch.setattr(ingest, "EXPECTED_PER_CLASS", 10)
    for split_dir, lo, hi in (("Train and Validation Set", 1, 8), ("Test Set", 9, 10)):
        for class_dir in ("colon_aca", "colon_n"):
            target = tmp_path / "lung_colon_image_set" / split_dir / class_dir
            target.mkdir(parents=True, exist_ok=True)
            for i in range(lo, hi + 1):
                (target / f"{class_dir}{i}.jpeg").write_bytes(b"\xff\xd8\xff")

    records = ingest.ingest(tmp_path)
    assert len(records) == 20
    assert len({r.class_dir for r in records}) == 2


def test_ingest_excludes_lung_classes(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "EXPECTED_PER_CLASS", 5)
    _make_tree(tmp_path, {"colon_aca": 5, "colon_n": 5, "lung_aca": 5, "lung_scc": 5})
    records = ingest.ingest(tmp_path)
    assert len(records) == 10
    assert all(r.class_dir.startswith("colon_") for r in records)


def test_ingest_is_deterministically_ordered(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "EXPECTED_PER_CLASS", 5)
    _make_tree(tmp_path, {"colon_aca": 5, "colon_n": 5})
    assert [r.key for r in ingest.ingest(tmp_path)] == [
        r.key for r in ingest.ingest(tmp_path)
    ]


def test_ingest_missing_path(tmp_path):
    with pytest.raises(IngestError, match="does not exist"):
        ingest.ingest(tmp_path / "absent")


# --- grouping validation ------------------------------------------------------


def test_grouping_accepts_well_formed(working_set):
    records, assignment = working_set
    result = grouping.validate_grouping(assignment, records, "test", "synthetic")
    assert result.group_count == 500
    assert result.size_max == 6
    assert result.small_groups == []


def test_grouping_rejects_unassigned_image(working_set):
    records, assignment = working_set
    assignment.pop(records[0].key)
    with pytest.raises(GroupingError, match="no group assignment"):
        grouping.validate_grouping(assignment, records, "test", "synthetic")


def test_grouping_rejects_group_spanning_labels(working_set):
    records, assignment = working_set
    aca = next(r for r in records if r.class_dir == "colon_aca")
    benign_group = next(assignment[r.key] for r in records if r.class_dir == "colon_n")
    assignment[aca.key] = benign_group
    with pytest.raises(GroupingError, match="span more than one class label"):
        grouping.validate_grouping(assignment, records, "test", "synthetic")


def test_grouping_rejects_too_few_groups(working_set):
    records, assignment = working_set
    collapsed = {k: f"{k.split('_')[0]}_{k.split('_')[1]}:all" for k in assignment}
    with pytest.raises(GroupingError, match="outside the accepted range"):
        grouping.validate_grouping(collapsed, records, "test", "synthetic")


def test_grouping_rejects_oversized_group(working_set, monkeypatch):
    records, assignment = working_set
    monkeypatch.setattr(grouping, "MAX_GROUP_SIZE", 5)
    with pytest.raises(GroupingError) as excinfo:
        grouping.validate_grouping(assignment, records, "test", "synthetic")
    assert "exceed 5 members" in str(excinfo.value)
    assert "size:count" in str(excinfo.value), "diagnostic distribution must be reported"


def test_grouping_warns_on_small_groups_without_failing(working_set):
    """Over-split prototypes are the direction that leaks: warn and record."""
    records, assignment = working_set
    orphan = records[0].key
    assignment[orphan] = "colon_aca:orphan"

    with pytest.warns(UserWarning, match="fewer than 5 members"):
        result = grouping.validate_grouping(assignment, records, "test", "synthetic")

    assert "colon_aca:orphan" in result.small_groups
    assert result.evidence()["small_group_count"] == 1
    assert result.evidence()["small_group_ids"] == ["colon_aca:orphan"]


def test_grouping_evidence_is_recordable(working_set):
    records, assignment = working_set
    result = grouping.validate_grouping(assignment, records, "published:x", "file.csv")
    evidence = result.evidence()
    assert evidence["method"] == "published:x"
    assert evidence["max_group_size_threshold"] == grouping.MAX_GROUP_SIZE
    json.dumps(evidence)  # must be manifest-serialisable


def test_published_grouping_missing_file(tmp_path, working_set):
    records, _ = working_set
    with pytest.raises(GroupingError, match="not found"):
        grouping.load_published_grouping(records, csv_path=tmp_path / "absent.csv")


# --- splitting ----------------------------------------------------------------


def test_split_groups_are_disjoint(working_set):
    records, assignment = working_set
    m = build_split(records, assignment, seed=1)
    a, b, c = (set(m.groups[n]) for n in splitting.SPLIT_NAMES)
    assert a & b == set()
    assert a & c == set()
    assert b & c == set()


def test_split_covers_every_image_exactly_once(working_set):
    records, assignment = working_set
    m = build_split(records, assignment, seed=1)
    assigned = [k for keys in m.images.values() for k in keys]
    assert sorted(assigned) == sorted(r.key for r in records)


def test_split_preserves_class_balance(working_set):
    records, assignment = working_set
    m = build_split(records, assignment, seed=1)
    for counts in m.class_balance.values():
        total = sum(counts.values())
        for count in counts.values():
            assert abs(100.0 * count / total - 50.0) <= splitting.CLASS_BALANCE_TOLERANCE_PP


def test_split_respects_requested_ratio(working_set):
    records, assignment = working_set
    m = build_split(records, assignment, seed=1)
    counts = m.group_counts()
    assert sum(counts.values()) == 500
    assert counts["train"] == pytest.approx(500 * 0.70, abs=2)


# Scenario: split is reproducible (task 2.9)
def test_same_seed_produces_byte_identical_manifest(working_set, tmp_path):
    records, assignment = working_set
    first = build_split(records, assignment, seed=42)
    second = build_split(records, assignment, seed=42)

    a, b = tmp_path / "a.json", tmp_path / "b.json"
    first.save(a)
    second.save(b)
    assert a.read_bytes() == b.read_bytes()
    assert first.content_hash() == second.content_hash()


def test_different_seed_produces_different_split(working_set):
    records, assignment = working_set
    assert build_split(records, assignment, seed=1).content_hash() != build_split(
        records, assignment, seed=2
    ).content_hash()


def test_split_is_independent_of_input_ordering(working_set):
    """Sorting before shuffling means only the seed determines the outcome."""
    records, assignment = working_set
    shuffled = list(reversed(records))
    reordered = {k: assignment[k] for k in reversed(list(assignment))}
    assert (
        build_split(records, assignment, seed=5).content_hash()
        == build_split(shuffled, reordered, seed=5).content_hash()
    )


def test_split_rejects_bad_fractions(working_set):
    records, assignment = working_set
    with pytest.raises(SplitError, match="must sum to 1.0"):
        build_split(records, assignment, fractions={"train": 0.5, "validation": 0.2, "test": 0.2})


def test_validate_split_detects_group_overlap(working_set):
    records, assignment = working_set
    m = build_split(records, assignment, seed=1)
    m.groups["validation"].append(m.groups["train"][0])
    with pytest.raises(SplitError, match="appear in both"):
        splitting.validate_split(m, records)


# Scenario: attempt to reuse a stale split (task 2.10)
def test_downstream_refuses_stale_split(working_set, tmp_path):
    records, assignment = working_set
    manifest = build_split(records, assignment, seed=1)
    path = tmp_path / "split.json"
    manifest.save(path)

    current = working_set_hash(records, assignment)
    assert splitting.require_split(path, current).seed == 1

    # Working set changes: one image moves to a different prototype group.
    assignment[records[0].key] = "colon_aca:relabelled"
    with pytest.raises(SplitError, match="stale split manifest"):
        splitting.require_split(path, working_set_hash(records, assignment))


def test_require_split_missing_file(tmp_path):
    with pytest.raises(SplitError, match="no split manifest"):
        splitting.require_split(tmp_path / "absent.json", "abc")


def test_split_manifest_refuses_conflicting_overwrite(working_set, tmp_path):
    records, assignment = working_set
    path = tmp_path / "split.json"
    build_split(records, assignment, seed=1).save(path)

    build_split(records, assignment, seed=1).save(path)  # identical content: allowed

    with pytest.raises(SplitError, match="refusing to overwrite"):
        build_split(records, assignment, seed=99).save(path)


def test_split_manifest_roundtrip(working_set, tmp_path):
    records, assignment = working_set
    original = build_split(records, assignment, seed=3)
    path = tmp_path / "split.json"
    original.save(path)
    assert SplitManifest.load(path).content_hash() == original.content_hash()


# --- provenance manifest ------------------------------------------------------


def test_manifest_records_and_verifies(tmp_path):
    artifact = tmp_path / "features.npy"
    artifact.write_bytes(b"payload")

    manifest = Manifest(tmp_path / "manifest.json", root=tmp_path)
    manifest.record_artifact("features", artifact, stage="features", stage_version="1", seed=7)
    manifest.save()

    assert Manifest(tmp_path / "manifest.json", root=tmp_path).verify() == []


def test_manifest_detects_tampering(tmp_path):
    artifact = tmp_path / "features.npy"
    artifact.write_bytes(b"payload")
    manifest = Manifest(tmp_path / "manifest.json", root=tmp_path)
    manifest.record_artifact("features", artifact, stage="features", stage_version="1")
    manifest.save()

    artifact.write_bytes(b"tampered")
    issues = Manifest(tmp_path / "manifest.json", root=tmp_path).verify()
    assert [i.kind for i in issues] == ["hash_mismatch"]
    assert "features" in str(issues[0])


def test_manifest_detects_missing_file(tmp_path):
    artifact = tmp_path / "features.npy"
    artifact.write_bytes(b"payload")
    manifest = Manifest(tmp_path / "manifest.json", root=tmp_path)
    manifest.record_artifact("features", artifact, stage="features", stage_version="1")
    manifest.save()

    artifact.unlink()
    assert [i.kind for i in Manifest(tmp_path / "manifest.json", root=tmp_path).verify()] == [
        "missing_file"
    ]


def test_manifest_rejects_unknown_upstream(tmp_path):
    artifact = tmp_path / "a.npy"
    artifact.write_bytes(b"a")
    manifest = Manifest(tmp_path / "manifest.json", root=tmp_path)
    with pytest.raises(ManifestError, match="upstream"):
        manifest.record_artifact(
            "a", artifact, stage="s", stage_version="1", upstream=["nonexistent"]
        )


def test_manifest_chain_resolves(tmp_path):
    raw = tmp_path / "raw.npy"
    raw.write_bytes(b"raw")
    derived = tmp_path / "derived.npy"
    derived.write_bytes(b"derived")

    manifest = Manifest(tmp_path / "manifest.json", root=tmp_path)
    manifest.record_artifact("raw", raw, stage="ingest", stage_version="1")
    manifest.record_artifact(
        "derived", derived, stage="features", stage_version="1", upstream=["raw"]
    )
    manifest.save()

    reloaded = Manifest(tmp_path / "manifest.json", root=tmp_path)
    assert reloaded.verify() == []
    assert reloaded.artifacts["derived"].upstream == ["raw"]


def test_manifest_require_hash_guards_downstream(tmp_path):
    artifact = tmp_path / "a.npy"
    artifact.write_bytes(b"a")
    manifest = Manifest(tmp_path / "manifest.json", root=tmp_path)
    record = manifest.record_artifact("a", artifact, stage="s", stage_version="1")

    manifest.require_hash("a", record.sha256)  # matching: passes
    with pytest.raises(ManifestError, match="hash mismatch"):
        manifest.require_hash("a", "0" * 64)


def test_manifest_redacts_credentials_on_save(tmp_path):
    from qml_colon import credentials as creds

    token = "z9Kq2WmXk4LpRvT8bN3sWc7Ye1Hj5UdG0iOaKzQxMnBv"  # pragma: allowlist secret
    creds.register_secret(token)
    try:
        manifest = Manifest(tmp_path / "manifest.json", root=tmp_path)
        manifest.record_entry("backend_config", {"token": token, "name": "ibm_fez"})
        manifest.save()
        written = (tmp_path / "manifest.json").read_text(encoding="utf-8")
        assert token not in written
        assert "ibm_fez" in written
    finally:
        creds._SECRETS.discard(token)


def test_hash_json_is_order_independent():
    assert hash_json({"a": 1, "b": 2}) == hash_json({"b": 2, "a": 1})


def test_manifest_entries_survive_reload(tmp_path):
    manifest = Manifest(tmp_path / "manifest.json", root=tmp_path)
    manifest.record_entry("grouping", {"method": "published", "group_count": 506})
    manifest.save()
    assert Manifest(tmp_path / "manifest.json", root=tmp_path).get_entry("grouping")[
        "group_count"
    ] == 506


# --- real dataset -------------------------------------------------------------


@pytest.mark.needs_dataset
def test_real_dataset_end_to_end():
    """Full ingest -> group -> split against the real LC25000 download."""
    path = ingest.default_dataset_path()
    if path is None or not path.exists():
        pytest.skip("LC25000 not downloaded")

    records = ingest.ingest(path)
    assert len(records) == 10_000
    assert ingest.class_counts(records) == {
        "colon_adenocarcinoma": 5_000,
        "colon_benign": 5_000,
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = grouping.recover_groups(records)
    assert grouping.MIN_GROUPS <= result.group_count <= grouping.MAX_GROUPS
    assert result.size_max <= grouping.MAX_GROUP_SIZE

    manifest = build_split(records, result.assignment, seed=20260816)
    for a_index, a in enumerate(splitting.SPLIT_NAMES):
        for b in splitting.SPLIT_NAMES[a_index + 1 :]:
            assert not set(manifest.groups[a]) & set(manifest.groups[b])
    assert sum(manifest.image_counts().values()) == 10_000
