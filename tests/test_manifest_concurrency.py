"""Two processes recording into one manifest must not erase each other's records.

Round 2 trains both datasets as parallel processes against the shared manifest.
Manifest.save() used to write the snapshot taken at construction, so whichever
process saved last silently discarded the other's records.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from pathlib import Path

import pytest

from qml_colon.manifest.store import Manifest, ManifestError, _lock_path, _manifest_lock


def _writer(manifest_path: str, tag: str, n: int) -> None:
    path = Path(manifest_path)
    for i in range(n):
        m = Manifest(path, root=path.parent)
        m.record_entry(f"{tag}_{i}", {"i": i})
        time.sleep(0.002)  # widen the read-modify-write window
        m.save()


def test_parallel_writers_lose_nothing(tmp_path):
    path = tmp_path / "manifest.json"
    Manifest(path, root=tmp_path).save()
    procs = [
        mp.Process(target=_writer, args=(str(path), tag, 25)) for tag in ("a", "b", "c")
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=120)
        assert p.exitcode == 0
    entries = Manifest(path, root=tmp_path).entries
    for tag in ("a", "b", "c"):
        assert {f"{tag}_{i}" for i in range(25)} <= set(entries), tag


def test_stale_instance_does_not_erase_newer_records(tmp_path):
    """The single-process form of the same bug."""
    path = tmp_path / "manifest.json"
    stale = Manifest(path, root=tmp_path)  # constructed before the other write
    fresh = Manifest(path, root=tmp_path)
    fresh.record_entry("from_fresh", 1)
    fresh.save()
    stale.record_entry("from_stale", 2)
    stale.save()
    entries = Manifest(path, root=tmp_path).entries
    assert entries == {"from_fresh": 1, "from_stale": 2}


def test_an_instance_overrides_only_what_it_recorded(tmp_path):
    path = tmp_path / "manifest.json"
    first = Manifest(path, root=tmp_path)
    first.record_entry("shared", "old")
    first.record_entry("untouched", "kept")
    first.save()
    second = Manifest(path, root=tmp_path)
    second.record_entry("shared", "new")
    second.save()
    assert Manifest(path, root=tmp_path).entries == {"shared": "new", "untouched": "kept"}


def test_artifacts_merge_too(tmp_path):
    path = tmp_path / "manifest.json"
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "b.txt").write_text("b")
    one, two = Manifest(path, root=tmp_path), Manifest(path, root=tmp_path)
    one.record_artifact("a", tmp_path / "a.txt", stage="s", stage_version="1")
    two.record_artifact("b", tmp_path / "b.txt", stage="s", stage_version="1")
    one.save()
    two.save()
    assert set(Manifest(path, root=tmp_path).artifacts) == {"a", "b"}


def test_lock_is_released_after_save(tmp_path):
    path = tmp_path / "manifest.json"
    m = Manifest(path, root=tmp_path)
    m.record_entry("k", 1)
    m.save()
    assert not _lock_path(path).exists()


def test_stale_lock_is_broken(tmp_path, monkeypatch):
    import qml_colon.manifest.store as store

    path = tmp_path / "manifest.json"
    lock = _lock_path(path)
    lock.write_text("99999")
    monkeypatch.setattr(store, "LOCK_STALE_SECONDS", 0.0)
    time.sleep(0.01)
    with _manifest_lock(path):
        pass
    assert not lock.exists()


def test_live_lock_times_out(tmp_path, monkeypatch):
    import qml_colon.manifest.store as store

    path = tmp_path / "manifest.json"
    _lock_path(path).write_text("1")
    monkeypatch.setattr(store, "LOCK_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(store, "LOCK_STALE_SECONDS", 3600.0)
    with pytest.raises(ManifestError, match="timed out"), _manifest_lock(path):
        pass


def test_lock_file_is_not_an_unrecorded_artifact(tmp_path):
    """Validation must not flag an in-progress save as missing provenance."""
    manifest_dir = tmp_path / "artifacts" / "manifest"
    manifest_dir.mkdir(parents=True)
    path = manifest_dir / "manifest.json"
    m = Manifest(path, root=tmp_path)
    m.save()
    _lock_path(path).write_text("1")
    (manifest_dir / "abc.tmp").write_text("")
    issues = m.verify(check_unrecorded=True)
    assert not [i for i in issues if i.kind == "unrecorded_file"]
