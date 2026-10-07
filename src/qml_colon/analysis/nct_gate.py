"""Day-1 go/no-go gate for the NCT-CRC external validation arm.

Runs the classical control arms on the NCT-CRC features and compares their
balanced accuracy on the authors' patient-disjoint holdout against a threshold
**declared in this file before the numbers existed**.

The question the gate answers is not "is the quantum model good" but "does the
8-dimensional representation carry enough signal on clean, patient-disjoint
data for any comparison on it to be meaningful". If the classical arms cannot
clear the bar, neither can the quantum arm, and the honest output of the week is
a negative result reported as a finding rather than a trained model.

    python -m qml_colon.analysis.nct_gate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from qml_colon.analysis import baselines
from qml_colon.analysis.metrics import MetricSet
from qml_colon.data import nct_crc
from qml_colon.manifest.store import Manifest, default_manifest_path, repo_root

STAGE = "analysis.nct_gate"
STAGE_VERSION = "1"

ARTIFACT_PREFIX = "nct_"

# --- pre-declared decision rule -----------------------------------------------
# Fixed 2026-10-05, before NCT-CRC features were extracted. Raising this
# threshold after seeing results would make the gate decorative.
GATE_METRIC = "balanced_accuracy"
GATE_THRESHOLD = 0.85
GATE_RATIONALE = (
    "Below 0.85 balanced accuracy the 8-component representation does not "
    "separate TUM from NORM well enough on patient-disjoint data for a "
    "quantum-versus-classical comparison to carry information. Reported as a "
    "negative finding rather than pursued."
)
# The constant-majority classifier on CRC-VAL-HE-7K. Any arm at or near this is
# predicting one class; accuracy alone would hide that, balanced accuracy will not.
MAJORITY_RATE = 1_233 / (1_233 + 741)

# An arm at or below this is not ranking better than a coin flip.
DEGENERATE_CEILING = 0.55


class GateError(RuntimeError):
    """Raised when the gate cannot be evaluated."""


def verdict(metric_sets: list[MetricSet]) -> dict:
    """Apply the pre-declared rule. Returns the decision, never raises on a fail."""
    if not metric_sets:
        raise GateError("no baseline arms were produced; cannot evaluate the gate")

    scored = {m.arm: float(getattr(m, GATE_METRIC)) for m in metric_sets}
    best_arm = max(scored, key=scored.__getitem__)
    best = scored[best_arm]
    best_set = next(m for m in metric_sets if m.arm == best_arm)

    # An arm sitting near chance is a degenerate classifier, not a result, even
    # when some other arm clears the bar.
    degenerate = sorted(a for a, v in scored.items() if v <= DEGENERATE_CEILING)

    return {
        "metric": GATE_METRIC,
        "threshold": GATE_THRESHOLD,
        "rationale": GATE_RATIONALE,
        "majority_class_rate": round(MAJORITY_RATE, 6),
        "arms": {a: round(v, 6) for a, v in scored.items()},
        "best_arm": best_arm,
        "best_value": round(best, 6),
        "best_interval": (
            best_set.intervals[GATE_METRIC].as_row()
            if GATE_METRIC in best_set.intervals
            else None
        ),
        "n_test_samples": best_set.n_samples,
        "degenerate_arms": degenerate,
        "passed": bool(best >= GATE_THRESHOLD),
    }


def report(decision: dict) -> str:
    rule = f"best classical {GATE_METRIC} >= {GATE_THRESHOLD:.2f}"
    lines = [
        "",
        "=" * 70,
        "  DAY-1 GATE  --  NCT-CRC external validation",
        "=" * 70,
        f"  rule (pre-declared): {rule}",
        f"  evaluated on:        {decision['n_test_samples']} CRC-VAL-HE-7K images",
        f"  majority-class rate: {decision['majority_class_rate']:.4f}",
        "",
    ]
    for arm, value in sorted(decision["arms"].items(), key=lambda kv: -kv[1]):
        mark = "<-- best" if arm == decision["best_arm"] else ""
        lines.append(f"    {arm:<24} {value:.4f}  {mark}")

    interval = decision["best_interval"]
    if interval:
        lines.append("")
        lines.append(
            f"  best 95% CI: [{interval['low']:.4f}, {interval['high']:.4f}]"
        )
        if interval["low"] < GATE_THRESHOLD <= decision["best_value"]:
            lines.append(
                "  NOTE: the interval straddles the threshold -- the point "
                "estimate clears it,"
            )
            lines.append(
                "        but the evidence is not decisive. Stated as such."
            )
    if decision["degenerate_arms"]:
        lines.append("")
        lines.append(f"  WARNING: near-chance arms: {decision['degenerate_arms']}")

    lines.append("")
    lines.append("-" * 70)
    if decision["passed"]:
        lines.append("  VERDICT: PASS -- proceed to the quantum arm (Day 2).")
        lines.append(
            f"           {decision['best_arm']} reaches "
            f"{decision['best_value']:.4f} >= {GATE_THRESHOLD:.2f}."
        )
    else:
        lines.append("  VERDICT: STOP -- do not train the quantum arm on this dataset.")
        lines.append(
            f"           best is {decision['best_arm']} at "
            f"{decision['best_value']:.4f} < {GATE_THRESHOLD:.2f}."
        )
        lines.append("")
        lines.append("  This is a reportable finding, not a failure: it says the frozen")
        lines.append("  ResNet18 + PCA(8) representation does not transfer to clean")
        lines.append("  patient-disjoint data. Write it up against the LC25000 result.")
    lines.append("=" * 70)
    lines.append("")
    return "\n".join(lines)


def run(
    features_dir: Path | None = None,
    split_path: Path | None = None,
    seed: int = baselines.DEFAULT_SEED,
    n_boot: int = 2000,
    output_path: Path | None = None,
    manifest_path: Path | None = None,
) -> dict:
    root = repo_root()
    features_dir = Path(features_dir or root / "artifacts" / "nct")
    split_path = Path(split_path or features_dir / "split.json")
    output_path = Path(output_path or features_dir / "gate.json")

    if not (features_dir / "quantum_features.npy").is_file():
        raise GateError(
            f"no features at {features_dir}; run "
            "qml_colon.features.nct_pipeline first"
        )

    metric_sets = baselines.run(
        features_dir=features_dir,
        split_path=split_path,
        seed=seed,
        n_boot=n_boot,
        output_path=features_dir / "baselines.json",
        artifact_prefix=ARTIFACT_PREFIX,
        manifest_path=manifest_path,
    )

    decision = verdict(metric_sets)
    print(report(decision))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")

    manifest = Manifest(manifest_path or default_manifest_path(root), root=root)
    manifest.record_entry("nct_day1_gate", decision)
    manifest.record_artifact(
        "nct_gate_decision",
        output_path,
        stage=STAGE,
        stage_version=STAGE_VERSION,
        seed=seed,
        upstream=(
            ["nct_baseline_results"]
            if "nct_baseline_results" in manifest.artifacts
            else []
        ),
    )
    manifest.save()
    print(f"decision written to {output_path}")
    return decision


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", type=Path, default=None)
    parser.add_argument("--split-path", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=baselines.DEFAULT_SEED)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--output-path", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        decision = run(
            features_dir=args.features_dir,
            split_path=args.split_path,
            seed=args.seed,
            n_boot=args.n_boot,
            output_path=args.output_path,
        )
    except (GateError, baselines.BaselineError, nct_crc.NCTError) as error:
        print(f"\nFAILED: {error}", file=sys.stderr)
        return 1
    # Exit 2 on a clean STOP: distinguishable from both success and a crash.
    return 0 if decision["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
