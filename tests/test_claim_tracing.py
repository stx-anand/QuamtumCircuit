"""Manuscript claim tracing: what counts as backed by a recorded artifact.

Two false positives motivated these tests, both found by the checker reporting
numbers that were in fact correct:

* **Double rounding.** An artifact stores a value already rounded to 6 places.
  Re-rounding that to 4 can land one unit from the correctly-rounded original:
  0.5192502... is written `0.5193` in prose and stored as `0.51925`, which
  re-rounds to `0.5192`. String comparison rejects a correct claim.
* **Section cross-references.** `(see §2.10)` is a pointer, not a measurement.
  Only visible once section numbering passed x.9 and gained two decimals.

The checker must stay strict about genuinely unsupported numbers, so every
loosening here is paired with a test that it still rejects wrong values.
"""

from __future__ import annotations

import pytest

from qml_colon.reproduce import (
    CLAIM_NUMBER,
    CLAIM_SOURCES,
    SECTION_REFERENCE,
    _backed_numerically,
    _numbered_lines,
)

# --- double rounding ---------------------------------------------------------


def test_the_boundary_case_that_caused_the_false_positive():
    """0.5192502... -> stored 0.51925 -> prose 0.5193. All one number."""
    assert _backed_numerically("0.5193", [0.51925])
    assert _backed_numerically("0.5192", [0.51925])


def test_an_exact_match_is_backed():
    assert _backed_numerically("0.9379", [0.9379])


def test_a_longer_source_backs_a_rounded_claim():
    assert _backed_numerically("0.94", [0.941235])
    assert _backed_numerically("0.9412", [0.941235])


def test_a_wrong_number_is_still_rejected():
    """The whole point of the check: catch numbers typed from memory."""
    assert not _backed_numerically("0.6193", [0.51925])
    assert not _backed_numerically("0.5200", [0.51925])
    assert not _backed_numerically("0.9999", [0.9379])


def test_a_transposed_digit_is_rejected():
    """Transcription drift is the failure this exists for."""
    assert not _backed_numerically("0.9739", [0.9379])


def test_an_off_by_one_last_digit_is_rejected_at_full_precision():
    assert not _backed_numerically("0.93790", [0.93792])


def test_tolerance_scales_with_the_claim_precision():
    # 2 decimals: half a unit is 0.005
    assert _backed_numerically("0.94", [0.9449])
    assert not _backed_numerically("0.94", [0.9451])


def test_percentages_are_backed_by_the_fraction():
    """A recorded 0.4847 must back a claim written as 48.47%."""
    assert _backed_numerically("48.47", [0.4847 * 100.0])


def test_nothing_recorded_backs_nothing():
    assert not _backed_numerically("0.5000", [])


def test_a_non_numeric_claim_is_not_backed():
    assert not _backed_numerically("not-a-number", [0.5])


# --- section cross-references ------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "see (§2.10), so",
        "in section 3.1c we",
        "Section 2.10 covers",
        "sections 2.10 and 3.1",
        "§3.1c",
    ],
)
def test_section_references_are_stripped(text):
    assert not CLAIM_NUMBER.findall(SECTION_REFERENCE.sub(" ", text))


def test_a_measurement_survives_stripping():
    text = "balanced accuracy 0.9379 on the holdout"
    assert CLAIM_NUMBER.findall(SECTION_REFERENCE.sub(" ", text)) == ["0.9379"]


def test_a_measurement_beside_a_section_reference_survives():
    text = "as §2.10 explains, the figure is 0.5039 here"
    assert CLAIM_NUMBER.findall(SECTION_REFERENCE.sub(" ", text)) == ["0.5039"]


# --- line scanning -----------------------------------------------------------


def test_headings_are_not_scanned(tmp_path):
    path = tmp_path / "m.md"
    path.write_text("### 2.10 External validation\n", encoding="utf-8")
    assert list(_numbered_lines(path)) == []


def test_table_rules_are_not_scanned(tmp_path):
    path = tmp_path / "m.md"
    path.write_text("|---|---|\n", encoding="utf-8")
    assert list(_numbered_lines(path)) == []


def test_body_numbers_are_scanned(tmp_path):
    path = tmp_path / "m.md"
    path.write_text("The value is 0.9379 exactly.\n", encoding="utf-8")
    assert [n for n, _ in _numbered_lines(path)] == ["0.9379"]


def test_one_decimal_is_not_treated_as_a_claim(tmp_path):
    """Round numbers in prose ('about 1.5x') are not measurements."""
    path = tmp_path / "m.md"
    path.write_text("roughly 1.5 times faster\n", encoding="utf-8")
    assert list(_numbered_lines(path)) == []


# --- the registered sources --------------------------------------------------


def test_both_datasets_artifacts_are_registered():
    """A claim about either arm must have somewhere to resolve to."""
    assert "baselines" in CLAIM_SOURCES
    assert "nct_baselines" in CLAIM_SOURCES
    assert "nct_quantum_evaluation" in CLAIM_SOURCES
    assert "transfer_analysis" in CLAIM_SOURCES


def test_every_source_path_is_relative():
    """They are resolved against the repo root, so an absolute path would escape."""
    from pathlib import Path

    for relative in CLAIM_SOURCES.values():
        assert not Path(relative).is_absolute()
