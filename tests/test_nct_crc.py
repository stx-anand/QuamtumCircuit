"""NCT-CRC external validation dataset tests.

The split logic is tested against synthetic records so a bug cannot survive
until after a multi-hour download and extraction.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from qml_colon.data import nct_crc
from qml_colon.data.ingest import ImageRecord
from qml_colon.data.nct_crc import NCTWorkingSet, assign_groups, build_split, validate
from qml_colon.data.splitting import SplitError


def make_records(set_name: str, n_tum: int, n_norm: int) -> list[ImageRecord]:
    records = []
    for class_dir, count in (("TUM", n_tum), ("NORM", n_norm)):
        label, code = nct_crc.CLASSES[class_dir]
        for i in range(count):
            stem = f"{class_dir}-{set_name[:3]}{i:05d}"
            records.append(
                ImageRecord(
                    key=f"{set_name}:{stem}",
                    path=Path(f"/synthetic/{set_name}/{class_dir}/{stem}.tif"),
                    label=label,
                    label_code=code,
                    class_dir=class_dir,
                )
            )
    records.sort()
    return records


@pytest.fixture
def working():
    return NCTWorkingSet(
        train_pool=make_records(nct_crc.TRAIN_SET, n_tum=400, n_norm=240),
        test=make_records(nct_crc.TEST_SET, n_tum=120, n_norm=80),
    )


# --- label mapping mirrors LC25000 -------------------------------------------


def test_labels_mirror_lc25000_codes():
    """Benign-like class is 0, cancer is 1, as in the LC25000 pipeline."""
    assert nct_crc.CLASSES["NORM"][1] == 0
    assert nct_crc.CLASSES["TUM"][1] == 1


def test_only_two_classes_are_in_scope():
    assert set(nct_crc.CLASSES) == {"TUM", "NORM"}


# --- grouping ----------------------------------------------------------------


def test_each_image_is_its_own_group(working):
    """Patient IDs are not distributed, so no coarser grouping is honest."""
    records = working.train_pool + working.test
    assignment = assign_groups(records)
    assert len(set(assignment.values())) == len(records)


# --- the patient-disjoint boundary is preserved ------------------------------


def test_test_split_is_exactly_the_published_validation_set(working):
    split = build_split(working, seed=1)
    assert set(split.images["test"]) == {r.key for r in working.test}
    assert len(split.images["test"]) == 200


def test_no_test_image_leaks_into_train_or_validation(working):
    split = build_split(working, seed=1)
    test_keys = set(split.images["test"])
    assert not set(split.images["train"]) & test_keys
    assert not set(split.images["validation"]) & test_keys


def test_a_test_image_moved_into_train_is_rejected(working):
    """The holdout is the reason for using this dataset; losing it must fail."""
    split = build_split(working, seed=1)
    moved = split.images["test"].pop()
    split.images["train"].append(moved)
    with pytest.raises(SplitError, match="leaked into train/validation"):
        validate(split, working)


def test_a_shrunken_test_split_is_rejected(working):
    """Quietly evaluating on a subset of the holdout must fail too."""
    split = build_split(working, seed=1)
    split.images["test"].pop()
    with pytest.raises(SplitError, match="must be exactly CRC-VAL-HE-7K"):
        validate(split, working)


def test_a_substituted_test_split_is_rejected(working):
    """Swapping in training images for the holdout must fail."""
    split = build_split(working, seed=1)
    split.images["test"] = list(split.images["train"][:200])
    with pytest.raises(SplitError):
        validate(split, working)


def test_an_honest_split_passes_validation(working):
    """The positive control: validate() must not reject what build_split emits."""
    validate(build_split(working, seed=1), working)


def test_train_test_contamination_is_rejected(working):
    split = build_split(working, seed=1)
    split.images["train"].append(split.images["test"][0])
    with pytest.raises(SplitError):
        validate(split, working)


# --- the train/validation boundary we do choose ------------------------------


def test_validation_carved_from_the_training_pool_only(working):
    split = build_split(working, validation_fraction=0.15, seed=1)
    pool = {r.key for r in working.train_pool}
    assert set(split.images["train"]) <= pool
    assert set(split.images["validation"]) <= pool
    assert len(split.images["train"]) + len(split.images["validation"]) == len(pool)


def test_validation_fraction_is_respected(working):
    split = build_split(working, validation_fraction=0.15, seed=1)
    n_val = len(split.images["validation"])
    assert n_val == pytest.approx(640 * 0.15, abs=2)


def test_split_is_seeded(working):
    a = build_split(working, seed=5)
    b = build_split(working, seed=5)
    c = build_split(working, seed=6)
    assert a.content_hash() == b.content_hash()
    assert a.content_hash() != c.content_hash()


def test_split_is_class_stratified(working):
    """Both classes must appear in train and validation at similar ratios."""
    split = build_split(working, validation_fraction=0.2, seed=3)
    tum = nct_crc.CLASSES["TUM"][0]
    for name in ("train", "validation"):
        counts = split.class_balance[name]
        ratio = counts[tum] / sum(counts.values())
        assert abs(ratio - 400 / 640) < 0.05


def test_rejects_absurd_validation_fraction(working):
    for bad in (0.0, 0.6, 1.0, -0.1):
        with pytest.raises(SplitError, match="validation_fraction"):
            build_split(working, validation_fraction=bad)


# --- coverage and provenance -------------------------------------------------


def test_split_covers_the_working_set_exactly(working):
    split = build_split(working, seed=1)
    assigned = [k for keys in split.images.values() for k in keys]
    expected = {r.key for r in working.train_pool + working.test}
    assert sorted(assigned) == sorted(expected)


def test_grouping_method_records_the_limitation(working):
    """The absent patient grouping must be visible in the manifest, not implied."""
    split = build_split(working, seed=1)
    assert "one-group-per-image" in split.grouping_method
    assert "patient" in split.grouping_method.lower()


def test_split_round_trips(tmp_path, working):
    from qml_colon.data.splitting import SplitManifest

    split = build_split(working, seed=2)
    path = tmp_path / "split.json"
    split.save(path)
    assert SplitManifest.load(path).content_hash() == split.content_hash()


# --- published counts --------------------------------------------------------


def test_expected_counts_match_the_published_index():
    """Read from the Zenodo zip central directories, 2026-10-05."""
    assert nct_crc.EXPECTED[nct_crc.TEST_SET] == {"TUM": 1_233, "NORM": 741}
    assert nct_crc.EXPECTED[nct_crc.TRAIN_SET] == {"TUM": 14_317, "NORM": 8_763}
    # Both counted from the archives, not quoted from the paper.
    assert set(nct_crc.EXPECTED_VERIFIED) == set(nct_crc.EXPECTED)

    test = nct_crc.EXPECTED[nct_crc.TEST_SET]
    majority = test["TUM"] / (test["TUM"] + test["NORM"])
    # A constant "always tumour" classifier scores this much; accuracy alone is
    # therefore not a sufficient metric on this dataset.
    assert majority == pytest.approx(0.625, abs=0.005)


# --- real data, when present -------------------------------------------------


@pytest.mark.needs_dataset
def test_real_working_set_matches_published_counts():
    root = Path("data/external/nct-crc")
    if not (root / nct_crc.TRAIN_SET).is_dir():
        pytest.skip("NCT-CRC not downloaded or extracted")

    working = nct_crc.ingest(root)
    counts = working.counts()
    tum = nct_crc.CLASSES["TUM"][0]
    norm = nct_crc.CLASSES["NORM"][0]

    assert counts[nct_crc.TRAIN_SET][tum] == 14_317
    assert counts[nct_crc.TRAIN_SET][norm] == 8_763
    assert counts[nct_crc.TEST_SET][tum] == 1_233
    assert counts[nct_crc.TEST_SET][norm] == 741


# --- strict counts fail, they do not just warn ----------------------------------


def _fake_set(root, set_name, n_tum, n_norm):
    for class_dir, n in (("TUM", n_tum), ("NORM", n_norm)):
        d = root / set_name / class_dir
        d.mkdir(parents=True)
        for i in range(n):
            (d / f"{class_dir}-X{i:04d}.tif").write_bytes(b"")


def test_strict_count_mismatch_fails_the_stage(tmp_path):
    """Previously printed a NOTE and carried on, while docs called it a hard stop."""
    _fake_set(tmp_path, nct_crc.TEST_SET, n_tum=3, n_norm=2)
    with pytest.raises(nct_crc.NCTError, match=r"TUM: found 3, expected 1233"):
        nct_crc.ingest_set(tmp_path, nct_crc.TEST_SET, strict=True)


def test_mismatch_names_every_class(tmp_path):
    _fake_set(tmp_path, nct_crc.TEST_SET, n_tum=3, n_norm=2)
    with pytest.raises(nct_crc.NCTError, match=r"NORM: found 2, expected 741"):
        nct_crc.ingest_set(tmp_path, nct_crc.TEST_SET, strict=True)


def test_non_strict_ingest_still_loads(tmp_path):
    _fake_set(tmp_path, nct_crc.TEST_SET, n_tum=3, n_norm=2)
    records = nct_crc.ingest_set(tmp_path, nct_crc.TEST_SET, strict=False)
    assert len(records) == 5
