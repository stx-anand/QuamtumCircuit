"""Segmented downloader: range planning, resume accounting, assembly guards.

No network. The HTTP path is exercised against the real server only by the
`needs_network` test at the bottom.
"""

from __future__ import annotations

import hashlib

import pytest

from qml_colon.data.fetch import (
    CHECKSUMS,
    FetchError,
    Segment,
    assemble,
    md5,
    plan_segments,
    verify,
)

SIZE = 11_690_284_003  # NCT-CRC-HE-100K.zip, from Content-Range


# --- segment planning --------------------------------------------------------


@pytest.mark.parametrize("count", [1, 2, 3, 7, 8, 16, 64])
def test_segments_cover_the_file_exactly(tmp_path, count):
    """Any gap or overlap silently corrupts the assembled archive."""
    segments = plan_segments(SIZE, count, tmp_path)
    assert len(segments) == count
    assert segments[0].start == 0
    assert segments[-1].end == SIZE - 1
    assert sum(s.total for s in segments) == SIZE


@pytest.mark.parametrize("count", [2, 3, 8, 16])
def test_segments_are_contiguous_and_ordered(tmp_path, count):
    segments = plan_segments(SIZE, count, tmp_path)
    for i in range(len(segments) - 1):
        assert segments[i + 1].start == segments[i].end + 1


def test_the_last_segment_absorbs_the_remainder(tmp_path):
    """SIZE is not divisible by 8; the tail must not be dropped."""
    segments = plan_segments(SIZE, 8, tmp_path)
    assert SIZE % 8 != 0
    assert segments[-1].total >= segments[0].total


def test_each_segment_gets_a_distinct_part_file(tmp_path):
    paths = [s.path for s in plan_segments(SIZE, 8, tmp_path)]
    assert len(set(paths)) == 8


def test_part_names_sort_in_byte_order(tmp_path):
    """Assembly relies on list order, but zero-padding keeps the two agreeing."""
    segments = plan_segments(SIZE, 16, tmp_path)
    assert [s.path for s in segments] == sorted(s.path for s in segments)


# --- resume accounting -------------------------------------------------------


def test_a_missing_part_counts_as_zero_bytes(tmp_path):
    assert Segment(0, 0, 99, tmp_path / "absent").done_bytes() == 0


def test_a_partial_part_is_not_complete(tmp_path):
    path = tmp_path / "part-00"
    path.write_bytes(b"x" * 50)
    assert Segment(0, 0, 99, path).done_bytes() == 50
    assert Segment(0, 0, 99, path).complete() is False


def test_a_full_part_is_complete(tmp_path):
    path = tmp_path / "part-00"
    path.write_bytes(b"x" * 100)
    assert Segment(0, 0, 99, path).complete() is True


# --- assembly ----------------------------------------------------------------


def write_parts(tmp_path, payloads: list[bytes]) -> list[Segment]:
    segments = []
    offset = 0
    for i, payload in enumerate(payloads):
        path = tmp_path / f"part-{i:02d}"
        path.write_bytes(payload)
        segments.append(
            Segment(i, offset, offset + len(payload) - 1, path)
        )
        offset += len(payload)
    return segments


def test_assembly_concatenates_in_segment_order(tmp_path):
    segments = write_parts(tmp_path, [b"AAAA", b"BBBB", b"CCCC"])
    target = tmp_path / "out.bin"
    assemble(segments, target)
    assert target.read_bytes() == b"AAAABBBBCCCC"


def test_assembly_refuses_an_incomplete_part(tmp_path):
    segments = write_parts(tmp_path, [b"AAAA", b"BBBB"])
    segments[1].end += 10  # now expects more than the file holds
    target = tmp_path / "out.bin"
    with pytest.raises(FetchError, match="refusing to assemble"):
        assemble(segments, target)
    assert not target.exists()


def test_assembly_refuses_an_oversized_part(tmp_path):
    """A re-run that appended twice would otherwise produce a corrupt archive."""
    segments = write_parts(tmp_path, [b"AAAA", b"BBBBBB"])
    segments[1].end -= 2  # file is larger than the range it should hold
    with pytest.raises(FetchError, match="oversized"):
        assemble(segments, tmp_path / "out.bin")


def test_assembly_leaves_no_partial_file_behind(tmp_path):
    segments = write_parts(tmp_path, [b"AAAA"])
    target = tmp_path / "out.bin"
    assemble(segments, target)
    assert list(tmp_path.glob("*.partial")) == []


# --- verification ------------------------------------------------------------


def test_md5_matches_hashlib(tmp_path):
    path = tmp_path / "f.bin"
    payload = b"histopathology" * 1000
    path.write_bytes(payload)
    assert md5(path) == hashlib.md5(payload).hexdigest()


def test_verify_accepts_a_matching_digest(tmp_path):
    path = tmp_path / "CRC-VAL-HE-7K.zip"
    path.write_bytes(b"payload")
    expected = hashlib.md5(b"payload").hexdigest()
    CHECKSUMS["__test__.zip"] = expected
    try:
        assert verify(path.rename(tmp_path / "__test__.zip"), "__test__.zip") == expected
    finally:
        del CHECKSUMS["__test__.zip"]


def test_verify_accepts_a_digest_prefix(tmp_path):
    """Zenodo shows a truncated digest for some files; a prefix must still match."""
    path = tmp_path / "__prefix__.zip"
    path.write_bytes(b"payload")
    full = hashlib.md5(b"payload").hexdigest()
    CHECKSUMS["__prefix__.zip"] = full[:16]
    try:
        assert verify(path, "__prefix__.zip") == full
    finally:
        del CHECKSUMS["__prefix__.zip"]


def test_verify_rejects_a_corrupt_file(tmp_path):
    path = tmp_path / "__bad__.zip"
    path.write_bytes(b"corrupted")
    CHECKSUMS["__bad__.zip"] = hashlib.md5(b"payload").hexdigest()
    try:
        with pytest.raises(FetchError, match="md5 mismatch"):
            verify(path, "__bad__.zip")
    finally:
        del CHECKSUMS["__bad__.zip"]


def test_unknown_files_pass_without_a_digest(tmp_path):
    """No published digest means no check -- but it must not crash."""
    path = tmp_path / "unlisted.zip"
    path.write_bytes(b"whatever")
    assert verify(path, "unlisted.zip") == hashlib.md5(b"whatever").hexdigest()


# --- the published digests ---------------------------------------------------


def test_both_archives_have_published_digests():
    assert set(CHECKSUMS) == {"CRC-VAL-HE-7K.zip", "NCT-CRC-HE-100K.zip"}


def test_both_digests_are_full_verified_values():
    """Verified end to end against the downloaded files on 2026-10-05.

    A truncated digest would still match a corrupt file on its first 16 hex
    characters, so the full value is pinned once it is known.
    """
    assert CHECKSUMS["CRC-VAL-HE-7K.zip"] == "2fd1651b4f94ebd818ebf90ad2b6ce06"
    assert CHECKSUMS["NCT-CRC-HE-100K.zip"] == "6fd702d11df6292bc054397ae038a464"
    assert all(len(d) == 32 for d in CHECKSUMS.values())


# --- live server -------------------------------------------------------------


@pytest.mark.needs_network
def test_zenodo_reports_the_expected_size():
    from qml_colon.data.fetch import BASE_URL, remote_size

    url = f"{BASE_URL}/NCT-CRC-HE-100K.zip?download=1"
    assert remote_size(url) == SIZE
