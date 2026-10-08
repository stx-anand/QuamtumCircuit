"""Reproducibility package: regenerate, validate, and trace every claim.

One command rebuilds every manuscript figure and table from **recorded
artifacts alone** -- no retraining, no resubmission. A missing artifact is
reported precisely, naming which outputs depend on it, and nothing
partially-sourced is emitted: a figure built from half the evidence is worse
than no figure, because it looks finished.

    python -m qml_colon.reproduce                # regenerate outputs
    python -m qml_colon.reproduce --validate     # manifest + traceability only
    python -m qml_colon.reproduce --all          # everything
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from qml_colon.manifest.store import Manifest, default_manifest_path, repo_root

STAGE = "reproduce"
STAGE_VERSION = "1"

# Which recorded artifacts each generated output is built from. Used to report
# exactly what is missing and what it blocks (task 12.2).
OUTPUT_DEPENDENCIES: dict[str, list[str]] = {
    "figures/ideal_vs_hardware.png": ["artifacts/analysis/hardware_analysis.json"],
    "figures/accuracy_intervals.png": ["artifacts/analysis/hardware_analysis.json"],
    "figures/training_curve.png": ["artifacts/training/metrics.json"],
    "tables.md": [
        "artifacts/analysis/hardware_analysis.json",
        "artifacts/analysis/baselines.json",
    ],
}

# A quantitative claim in the manuscript must resolve to one of these. The
# manifest is included deliberately: it is the record of every stage's evidence
# (grouping statistics, explained variance, the encoding finding), and a claim
# backed by a manifest entry is as traceable as one backed by a table.
CLAIM_SOURCES = {
    "tables.md": "manuscript/tables.md",
    "hardware_analysis": "artifacts/analysis/hardware_analysis.json",
    "baselines": "artifacts/analysis/baselines.json",
    "training": "artifacts/training/metrics.json",
    "shot_noise": "artifacts/analysis/shot_noise.json",
    "campaign": "artifacts/hardware/campaign.json",
    "cost_audit": "artifacts/analysis/cost_audit.json",
    "manifest": "artifacts/manifest/manifest.json",
    # External validation arm (NCT-CRC).
    "nct_baselines": "artifacts/nct/baselines.json",
    "nct_gate": "artifacts/nct/gate.json",
    "nct_training": "artifacts/nct/training/metrics.json",
    "nct_quantum_evaluation": "artifacts/nct/quantum_evaluation.json",
    "transfer_analysis": "artifacts/analysis/transfer_analysis.json",
    # Round 2 (openspec change fix-readout-light-cone).
    "r2_control_b": "artifacts/round2/control_b.json",
    "r2_lc_screening": "artifacts/round2/lc/screening.json",
    "r2_nct_screening": "artifacts/round2/nct/screening.json",
    "r2_lc_selection": "artifacts/round2/lc/selection.json",
    "r2_nct_selection": "artifacts/round2/nct/selection.json",
    "r2_lc_evaluation": "artifacts/round2/lc/test_evaluation.json",
    "r2_nct_evaluation": "artifacts/round2/nct/test_evaluation.json",
    "r2_lc_training": "artifacts/round2/lc/final/metrics.json",
    "r2_nct_training": "artifacts/round2/nct/final/metrics.json",
    "r2_hardware_analysis": "artifacts/round2/hardware/hardware_analysis.json",
    "r2_selection_rules": "artifacts/round2/selection_rules.json",
    "r2_lc_campaign": "artifacts/round2/hardware/campaign_lc_unmitigated.json",
    "r2_lc_mitigated_campaign": "artifacts/round2/hardware/campaign_lc_mitigated.json",
    "r2_lc_layout_control": "artifacts/round2/hardware/diagnostic_lc_layout_control.json",
    "r2_lc_zne_internals": "artifacts/round2/hardware/zne_internals_lc_mitigated.json",
    "r2_lc_day_control": "artifacts/round2/hardware/diagnostic_lc_day_control.json",
    "r2_nct_mitigated_campaign": "artifacts/round2/hardware/campaign_nct_mitigated.json",
    "r2_nct_paired_control": "artifacts/round2/hardware/control_nct_unmitigated.json",
    "r2_nct_campaign": "artifacts/round2/hardware/campaign_nct_unmitigated.json",
    # The pre-registration itself: thresholds quoted from its decision rules
    # (e.g. design R7) trace to the document that fixed them.
    "r2_design": "openspec/changes/fix-readout-light-cone/design.md",
}

# Claims are scanned strictly (2+ decimals: precise enough to be a real
# measurement rather than a round number in prose). Sources are scanned
# permissively, because JSON drops trailing zeros -- a recorded 752.4 must still
# back a claim written as 752.40.
CLAIM_NUMBER = re.compile(r"\b\d+\.\d{2,}\b")
# `§2.10`, `section 3.1c`, `Section 2.10` -- a pointer, not a measurement.
SECTION_REFERENCE = re.compile(r"(?:\u00a7|\bsections?\s+)\d+(?:\.\d+)*[a-z]?", re.I)
SOURCE_NUMBER = re.compile(r"\b\d+\.\d+\b")
NUMBER = CLAIM_NUMBER  # retained for callers referring to the claim pattern


class ReproduceError(RuntimeError):
    """Raised when regeneration or validation cannot proceed."""


@dataclass
class Report:
    ok: bool = True
    missing_artifacts: list[str] = field(default_factory=list)
    blocked_outputs: dict[str, list[str]] = field(default_factory=dict)
    manifest_issues: list[str] = field(default_factory=list)
    untraceable_claims: list[str] = field(default_factory=list)
    regenerated: list[str] = field(default_factory=list)
    version_drift: list[str] = field(default_factory=list)

    def as_row(self) -> dict:
        return {
            "ok": self.ok,
            "missing_artifacts": self.missing_artifacts,
            "blocked_outputs": self.blocked_outputs,
            "manifest_issues": self.manifest_issues,
            "untraceable_claims": self.untraceable_claims,
            "regenerated": self.regenerated,
            "version_drift": self.version_drift,
        }


# --- task 12.2: precise missing-artifact reporting ----------------------------


def check_dependencies(root: Path | None = None) -> tuple[list[str], dict[str, list[str]]]:
    """Which artifacts are missing, and which outputs each one blocks."""
    root = root or repo_root()
    missing: set[str] = set()
    blocked: dict[str, list[str]] = {}

    for output, dependencies in OUTPUT_DEPENDENCIES.items():
        absent = [d for d in dependencies if not (root / d).is_file()]
        if absent:
            missing.update(absent)
            blocked[output] = absent

    return sorted(missing), blocked


# --- task 12.1: regeneration --------------------------------------------------


def regenerate(root: Path | None = None, strict: bool = True) -> Report:
    """Rebuild every figure and table from recorded artifacts."""
    root = root or repo_root()
    report = Report()

    missing, blocked = check_dependencies(root)
    if missing:
        report.ok = False
        report.missing_artifacts = missing
        report.blocked_outputs = blocked
        if strict:
            lines = [f"cannot regenerate: {len(missing)} artifact(s) missing"]
            for output, dependencies in blocked.items():
                lines.append(f"  {output} needs {', '.join(dependencies)}")
            lines.append(
                "No partially-sourced output was written. Re-run the stage that "
                "produces the missing artifact."
            )
            raise ReproduceError("\n".join(lines))
        return report

    from qml_colon.analysis.figures import run as build_figures

    produced = build_figures()
    report.regenerated = sorted(produced) + ["tables.md"]
    return report


# --- task 12.4: manifest validation in both directions ------------------------


def validate_manifest(root: Path | None = None, check_unrecorded: bool = True) -> list[str]:
    """Every entry resolves to a file, and every file has an entry."""
    root = root or repo_root()
    manifest = Manifest(default_manifest_path(root), root=root)
    return [str(issue) for issue in manifest.verify(check_unrecorded=check_unrecorded)]


# --- task 12.6: claim traceability --------------------------------------------


def _recorded_numbers(root: Path) -> set[str]:
    """Every number appearing in a generated output or recorded artifact."""
    found: set[str] = set()
    for relative in CLAIM_SOURCES.values():
        path = root / relative
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for match in SOURCE_NUMBER.findall(text):
            found.add(match)
            value = float(match)
            # Manuscript prose rounds; accept a 4-decimal source for a
            # 2- or 3-decimal claim.
            for places in (2, 3, 4):
                found.add(f"{value:.{places}f}")
            # A recorded fraction also backs the same quantity stated as a
            # percentage: 0.503112 in an artifact supports "50.31%" in prose.
            if 0.0 <= value <= 1.0:
                percent = value * 100.0
                for places in (1, 2, 3):
                    found.add(f"{percent:.{places}f}")
    return found


def _recorded_values(root: Path) -> list[float]:
    """Every numeric value in every claim source, unrounded.

    The string set above cannot survive double rounding: an artifact stores a
    value already rounded to 6 places, and re-rounding *that* to 4 can land one
    unit away from the correctly-rounded original. 0.5192502... is written
    0.5193 in prose and stored as 0.51925, which re-rounds to 0.5192. Comparing
    numerically with a half-unit tolerance removes that whole class of false
    positives without loosening what counts as backed.
    """
    values: list[float] = []
    for relative in CLAIM_SOURCES.values():
        path = root / relative
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for match in SOURCE_NUMBER.findall(text):
            value = float(match)
            values.append(value)
            if 0.0 <= value <= 1.0:
                values.append(value * 100.0)
    return values


def _backed_numerically(claim: str, values: list[float]) -> bool:
    """True when some recorded value rounds to `claim` at the claim's precision."""
    try:
        target = float(claim)
    except ValueError:
        return False
    places = len(claim.split(".", 1)[1])
    # Half a unit in the last decimal place, plus a hair for binary float error.
    tolerance = 0.5 * 10.0**-places + 1e-12
    return any(abs(value - target) <= tolerance for value in values)


def trace_claims(manuscript: Path, root: Path | None = None) -> list[str]:
    """Quantitative claims with no traceable generated output (task 12.6).

    Deliberately blunt: any number with two or more decimals in the manuscript
    must appear in a recorded artifact. It catches transcription drift and
    numbers typed from memory, which is the failure this check exists for.
    """
    root = root or repo_root()
    manuscript = Path(manuscript)
    if not manuscript.is_file():
        return []

    recorded = _recorded_numbers(root)
    values = _recorded_values(root)
    untraceable: list[str] = []
    for number, line in _numbered_lines(manuscript):
        if number in recorded:
            continue
        if _backed_numerically(number, values):
            continue
        untraceable.append(f"{manuscript.name}:{line}: {number}")
    return untraceable


def _numbered_lines(path: Path):
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.lstrip()
        # Headings carry section numbers, not measurements: `### 2.10 ...` is a
        # subsection, and demanding an artifact back it would be nonsense.
        # Numbering past x.9 is what first exposed this.
        if stripped.startswith(("|---", "<!--", "#")):
            continue
        # Likewise an inline cross-reference: `(see §2.10)` points at a section.
        cleaned = SECTION_REFERENCE.sub(" ", line)
        for match in CLAIM_NUMBER.findall(cleaned):
            yield match, index


def hardware_job_ids(root: Path | None = None) -> list[str]:
    """Provider job ids backing every hardware number."""
    root = root or repo_root()
    path = root / "artifacts" / "hardware" / "campaign.json"
    if not path.is_file():
        return []
    campaign = json.loads(path.read_text(encoding="utf-8"))
    return [j["job_id"] for j in campaign.get("jobs", []) if j.get("job_id")]


# --- task 12.7: environment reproducibility -----------------------------------


def check_environment() -> list[str]:
    """Installed versions against the pinned specification."""
    from qml_colon import versioncheck

    pyproject = versioncheck.find_pyproject()
    results = versioncheck.check(versioncheck.load_pins(pyproject))
    return [
        f"{r.name}: expected {r.expected}, installed {r.installed or 'MISSING'}"
        for r in results
        if r.status in (versioncheck.MISSING, versioncheck.MISMATCH)
    ]


# --- driver -------------------------------------------------------------------


def run(
    regenerate_outputs: bool = True,
    validate: bool = True,
    manuscript: Path | None = None,
    root: Path | None = None,
) -> Report:
    root = root or repo_root()
    report = Report()

    if regenerate_outputs:
        print("[regenerate] rebuilding figures and tables from recorded artifacts")
        try:
            produced = regenerate(root)
            report.regenerated = produced.regenerated
            print(f"             {len(report.regenerated)} output(s) rebuilt")
        except ReproduceError as error:
            report.ok = False
            missing, blocked = check_dependencies(root)
            report.missing_artifacts, report.blocked_outputs = missing, blocked
            print(f"             FAILED\n{error}")

    if validate:
        print("\n[manifest]   validating provenance in both directions")
        report.manifest_issues = validate_manifest(root)
        if report.manifest_issues:
            report.ok = False
            for issue in report.manifest_issues[:10]:
                print(f"             {issue}")
        else:
            print("             every entry resolves; every artifact is recorded")

        print("\n[claims]     tracing manuscript numbers to recorded outputs")
        manuscript = Path(manuscript or root / "manuscript" / "manuscript.md")
        report.untraceable_claims = trace_claims(manuscript, root)
        if not manuscript.is_file():
            print(f"             no manuscript at {manuscript} yet; nothing to trace")
        elif report.untraceable_claims:
            report.ok = False
            for claim in report.untraceable_claims[:10]:
                print(f"             UNTRACEABLE {claim}")
        else:
            print("             every quantitative claim resolves to a recorded output")

        jobs = hardware_job_ids(root)
        print(f"             hardware numbers trace to job id(s): {jobs or 'none recorded'}")

        print("\n[environment] checking installed versions against the pins")
        report.version_drift = check_environment()
        if report.version_drift:
            report.ok = False
            for drift in report.version_drift:
                print(f"             {drift}")
        else:
            print("             all pinned dependencies match")

    print(f"\n{'PASS' if report.ok else 'FAIL'}: reproducibility package")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="validate only")
    parser.add_argument("--all", action="store_true", help="regenerate and validate")
    parser.add_argument("--manuscript", type=Path, default=None)
    args = parser.parse_args(argv)

    regenerate_outputs = not args.validate or args.all
    validate = args.validate or args.all or True

    report = run(
        regenerate_outputs=regenerate_outputs,
        validate=validate,
        manuscript=args.manuscript,
    )
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
