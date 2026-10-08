"""Manuscript figures and tables (task 11.10).

Every figure is built solely from recorded artifacts, never from a live
computation, so the reproducibility package can regenerate them without
retraining or resubmitting.

    python -m qml_colon.analysis.figures
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from qml_colon.manifest.store import Manifest, default_manifest_path, repo_root

STAGE = "analysis.figures"
STAGE_VERSION = "1"

# Colour-blind safe, and distinguishable in greyscale print.
ARM_COLOURS = {
    "ideal": "#4C72B0",
    "unmitigated": "#DD8452",
    "mitigated": "#55A868",
}


class FigureError(RuntimeError):
    """Raised when a required artifact is missing."""


def _load(path: Path, label: str) -> dict:
    if not path.is_file():
        raise FigureError(
            f"missing {label} at {path}; regeneration must not fall back to "
            "recomputation (task 12.2)"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def figure_ideal_vs_hardware(analysis: dict, output: Path) -> Path:
    """Per-sample expectation values: hardware against ideal."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = analysis["per_sample"]
    ideal = np.array([r["ideal"] for r in rows])

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    for arm in ("unmitigated", "mitigated"):
        if arm not in rows[0]:
            continue
        values = np.array([r[arm] for r in rows])
        axes[0].scatter(ideal, values, s=18, alpha=0.75, label=arm, color=ARM_COLOURS[arm])
        axes[1].hist(values - ideal, bins=25, alpha=0.6, label=arm, color=ARM_COLOURS[arm])

    limits = [-1.05, 1.05]
    axes[0].plot(limits, limits, "k--", linewidth=1, label="exact agreement")
    axes[0].axhline(0, color="grey", linewidth=0.7)
    axes[0].axvline(0, color="grey", linewidth=0.7)
    axes[0].set_xlabel("ideal statevector  $\\langle Z \\rangle$")
    axes[0].set_ylabel("hardware  $\\langle Z \\rangle$")
    axes[0].set_title("Hardware versus ideal expectation values")
    axes[0].set_xlim(limits)
    axes[0].set_ylim(limits)
    axes[0].legend(fontsize=8)

    axes[1].axvline(0, color="k", linestyle="--", linewidth=1)
    axes[1].set_xlabel("hardware $-$ ideal")
    axes[1].set_ylabel("samples")
    axes[1].set_title("Deviation from ideal")
    axes[1].legend(fontsize=8)

    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200)
    plt.close(figure)
    return output


def figure_accuracy_intervals(analysis: dict, output: Path) -> Path:
    """Accuracy per arm with group-level intervals.

    The wide intervals are the point: they reflect 56 independent prototype
    groups, not 100 correlated images.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = analysis["arms"]
    names = [a["arm"] for a in arms]
    accuracy = [a["accuracy"] for a in arms]
    low = [a["intervals"]["accuracy"]["low"] for a in arms]
    high = [a["intervals"]["accuracy"]["high"] for a in arms]

    figure, axis = plt.subplots(figsize=(7, 4.2))
    positions = np.arange(len(names))
    errors = np.vstack(
        [np.array(accuracy) - np.array(low), np.array(high) - np.array(accuracy)]
    )
    axis.errorbar(
        positions, accuracy, yerr=errors, fmt="o", capsize=6, markersize=9,
        color="#333333", ecolor="#888888", linewidth=1.5,
    )
    for index, name in enumerate(names):
        axis.scatter([positions[index]], [accuracy[index]],
                     color=ARM_COLOURS.get(name, "#333333"), s=90, zorder=3)

    axis.set_xticks(positions)
    axis.set_xticklabels(names)
    axis.set_ylabel("accuracy")
    axis.set_ylim(0.85, 1.02)
    groups = arms[0]["n_groups"] if arms else 0
    axis.set_title(
        f"Accuracy with 95% intervals bootstrapped over {groups} prototype groups"
    )
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200)
    plt.close(figure)
    return output


def figure_training_curve(metrics: dict, output: Path) -> Path:
    """Training loss and accuracy per epoch."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = metrics["epochs"]
    index = [e["epoch"] for e in epochs]

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(index, [e["train_loss"] for e in epochs], color="#C44E52")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("training loss (MSE)")
    axes[0].set_title("Training loss")
    axes[0].grid(alpha=0.3)

    axes[1].plot(index, [e["train_accuracy"] for e in epochs], label="train",
                 color="#4C72B0")
    axes[1].plot(index, [e["validation_accuracy"] for e in epochs], label="validation",
                 color="#55A868")
    best = metrics["summary"]["best_epoch"]
    axes[1].axvline(best, color="grey", linestyle="--", linewidth=1,
                    label=f"selected epoch {best}")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_title("Accuracy")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200)
    plt.close(figure)
    return output


def figure_cost_audit(audit: dict, output: Path) -> Path:
    """Estimated versus actual QPU seconds, and the budget consumed.

    The gap is the finding: an estimate that under-predicts is worse than no
    estimate, because it grants false confidence.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = audit["arms"]
    names = [a["arm"] for a in arms]
    estimated = [a["estimated_seconds"] for a in arms]
    actual = [a["actual_seconds"] for a in arms]

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    positions = np.arange(len(names))
    width = 0.36
    axes[0].bar(positions - width / 2, estimated, width, label="estimated", color="#8C8C8C")
    axes[0].bar(positions + width / 2, actual, width, label="actual", color="#C44E52")
    for index, (e, a) in enumerate(zip(estimated, actual, strict=True)):
        axes[0].text(index + width / 2, a + 8, f"{a / e:.1f}x", ha="center", fontsize=9)
    axes[0].set_xticks(positions)
    axes[0].set_xticklabels(names)
    axes[0].set_ylabel("QPU seconds")
    axes[0].set_title("Predicted versus measured QPU cost")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    ceiling = audit["monthly_ceiling_seconds"]
    axes[1].barh(
        ["predicted", "actual"],
        [audit["total_estimated_seconds"], audit["total_actual_seconds"]],
        color=["#8C8C8C", "#C44E52"],
    )
    axes[1].axvline(ceiling, color="k", linestyle="--", linewidth=1.5,
                    label=f"monthly ceiling {ceiling:.0f}s")
    axes[1].set_xlabel("QPU seconds")
    axes[1].set_title("Monthly budget consumed by one campaign")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="x", alpha=0.3)

    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200)
    plt.close(figure)
    return output


def figure_circuit_cost(audit: dict, output: Path) -> Path:
    """Two-qubit gate count and implied fidelity across design decisions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = audit["circuit_cost_progression"]
    labels = ["roadmap\n(ZZ + full)", "linear\n(D10)", "angle 1 rep\n(D11)"]
    transpiled = [s["transpiled_two_qubit_gates"] for s in steps]
    fidelity = [s["implied_fidelity_at_0.3pct"] for s in steps]

    figure, axis = plt.subplots(figsize=(8, 4.4))
    positions = np.arange(len(steps))
    bars = axis.bar(positions, transpiled, color="#4C72B0", width=0.5)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels)
    axis.set_ylabel("transpiled two-qubit gates")
    axis.set_title("Circuit cost and implied fidelity across design decisions")
    for bar, count in zip(bars, transpiled, strict=True):
        axis.text(bar.get_x() + bar.get_width() / 2, count + 8, str(count),
                  ha="center", fontsize=10)

    twin = axis.twinx()
    twin.plot(positions, fidelity, "o-", color="#C44E52", linewidth=2, markersize=9,
              label="implied fidelity @ 0.3% error")
    twin.set_ylabel("implied circuit fidelity")
    twin.set_ylim(0, 1.05)
    for index, value in enumerate(fidelity):
        twin.text(index, value + 0.05, f"{value:.3f}", ha="center", fontsize=9,
                  color="#C44E52")
    twin.legend(loc="center right", fontsize=8)

    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200)
    plt.close(figure)
    return output


def figure_shot_noise(shot_noise: dict, output: Path) -> Path:
    """Accuracy against shot count, with the decision margin for scale."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = shot_noise["shot_results"]
    shots = [r["shots"] for r in rows]
    accuracy = [r["mean_accuracy"] for r in rows]
    spread = [r["std_accuracy"] for r in rows]
    exact = shot_noise["exact_accuracy"]

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].errorbar(shots, accuracy, yerr=spread, fmt="o-", capsize=5, color="#4C72B0")
    axes[0].axhline(exact, color="k", linestyle="--", linewidth=1,
                    label=f"exact statevector {exact:.4f}")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("shots")
    axes[0].set_ylabel("accuracy")
    axes[0].set_title("Accuracy versus shot count")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    margin = shot_noise["margin"]
    axes[1].plot(shots, [1.0 / np.sqrt(s) for s in shots], "o-", color="#DD8452",
                 label="shot noise $\\sigma$")
    axes[1].axhline(margin["margin_median"], color="#55A868", linestyle="--", linewidth=2,
                    label=f"median margin {margin['margin_median']:.4f}")
    axes[1].set_xscale("log", base=2)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("shots")
    axes[1].set_ylabel("magnitude")
    axes[1].set_title("Decision margin dominates shot noise")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200)
    plt.close(figure)
    return output


def figure_transfer(transfer: dict, output: Path) -> Path:
    """Validation vs test AUC per arm, on both datasets.

    A dumbbell per arm: validation at one end, test at the other, the segment
    between them is the generalisation gap. Deliberately not a line plot --
    the arms are categories, and joining them would imply a trend across
    classifiers that does not exist.

    Every segment is short except the quantum arm on NCT-CRC, which reaches
    down to the chance line while its own validation score stays at 0.77.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Group by dataset. A secondary quantum arm ("NCT-CRC (weighted)") shares
    # its split and features with the primary one, so its classical columns are
    # identical -- drawing them twice would imply the controls were re-fitted
    # too. Instead both quantum variants sit in the one panel for that dataset.
    panels: dict[str, dict] = {}
    for arm in transfer["arms"]:
        base = arm["dataset"].split(" (")[0]
        variant = (
            arm["dataset"][len(base):].strip(" ()") or "pre-declared"
        )
        entry = panels.setdefault(
            base,
            {
                "shift": arm["feature_shift_sd"]["max_abs_train_to_test"],
                "quantum": [],
                "classical": arm["classical"],
            },
        )
        # chr(10) rather than an escape: a two-line tick label without
        # fighting the quoting of whatever writes this file.
        # Round 1 is the unnamed variant; say so, now that a round 2 exists.
        label = "quantum" + chr(10) + {
            "pre-declared": "round 1",
            "weighted": "round 1, weighted",
        }.get(variant, variant)
        entry["quantum"].append((label, arm["quantum"]))

    n_panels = len(panels)
    figure, axes = plt.subplots(
        1, n_panels, figsize=(5.0 + 1.3 * sum(
            len(e["quantum"]) + len(e["classical"]) for e in panels.values()
        ), 5.0), sharey=True,
    )
    axes = np.atleast_1d(axes)

    for axis, (base, arm) in zip(axes, panels.items(), strict=True):
        shift = arm["shift"]
        series = arm["quantum"] + [(k, v) for k, v in arm["classical"].items()]

        axis.axhline(
            0.5, color="#c0392b", linestyle=":", linewidth=1.4, zorder=1
        )
        axis.text(
            len(series) - 0.45, 0.512, "chance", color="#c0392b",
            fontsize=9, ha="right",
        )

        for index, (_label, v) in enumerate(series):
            val, test = v["validation_auc"], v["test_auc"]
            drop = val - test
            colour = "#c0392b" if drop > 0.05 else "#7f8c8d"

            axis.plot(
                [index, index], [val, test],
                color=colour, linewidth=3.5 if drop > 0.05 else 2.0,
                solid_capstyle="round", zorder=2, alpha=0.85,
            )
            axis.scatter([index], [val], s=70, facecolor="white",
                         edgecolor="#555555", linewidth=1.6, zorder=3)
            # One colour for every test marker: the legend has one entry for
            # them, and the red segment already carries the emphasis.
            axis.scatter([index], [test], s=90, color="#2e7d5b", zorder=4)

            if drop > 0.05:
                axis.annotate(
                    f"-{drop:.2f}",
                    xy=(index + 0.12, (val + test) / 2),
                    color="#c0392b", fontsize=11, fontweight="bold",
                    va="center",
                )
            ci = v.get("test_auc_ci")
            if ci:
                axis.plot([index, index], ci, color="#1a1a1a", linewidth=1.2,
                          zorder=5, solid_capstyle="butt")
            # An interval wholly below chance is an inverted ranking, which is
            # a stronger statement than "learned nothing".
            if ci and ci[1] < 0.5:
                axis.annotate(
                    "inverted",
                    xy=(index, ci[0] - 0.015), ha="center", va="top",
                    color="#7b1fa2", fontsize=9, fontweight="bold",
                )

        axis.set_xticks(range(len(series)))
        axis.set_xticklabels(
            [label.replace("_", "\n") for label, _ in series], fontsize=9
        )
        axis.set_xlim(-0.6, len(series) - 0.4)
        axis.set_title(
            base
            + chr(10)
            + f"max train$\\to$test feature shift {shift:.2f} SD",
            fontsize=11,
        )
        axis.grid(axis="y", alpha=0.3)
        # Low enough that an 'inverted' label under a sub-chance interval fits.
        axis.set_ylim(0.36, 1.05)

    axes[0].set_ylabel("ROC-AUC")

    from matplotlib.lines import Line2D

    axes[0].legend(
        handles=[
            Line2D([], [], marker="o", linestyle="", markerfacecolor="white",
                   markeredgecolor="#555555", markersize=9, label="validation"),
            Line2D([], [], marker="o", linestyle="", color="#2e7d5b",
                   markersize=9, label="test (held out)"),
        ],
        loc="lower left", fontsize=9, framealpha=0.95,
    )
    figure.suptitle(
        "Validation predicts test for every arm except round 1's quantum readout, "
        "which saw 3 of its 8 inputs",
        fontsize=12,
    )
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200)
    plt.close(figure)
    return output


# Categorical slots 1-2 of the reference palette, validated (light surface,
# worst CVD dE 24.7). Text stays in neutral ink; colour marks identity only.
SERIES = {"lc25000": ("LC25000", "#2a78d6", "o"), "nct-crc": ("NCT-CRC", "#eb6834", "s")}
INK, MUTED, SURFACE = "#1f1f1e", "#6b6a63", "#fcfcfb"


def figure_coverage_dose_response(
    screenings: dict, classical_ceiling: dict, output: Path
) -> Path:
    """Validation AUC as the readout moves down the ladder (round 2, stage A).

    Moving the readout from qubit 0 towards the end of the CX ladder widens its
    light cone from 3 to all 8 PCA components on an otherwise identical circuit.
    One line per dataset; the dashed line is that dataset's classical ceiling
    (logistic regression on all 8 components, validation AUC).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8.6, 4.8), facecolor=SURFACE)
    axis.set_facecolor(SURFACE)

    covered = None
    for key, record in screenings.items():
        label, colour, marker = SERIES[key]
        rows = sorted(
            (r for r in record["rows"] if "A" in r["stage"]),
            key=lambda r: r["observable_qubit"],
        )
        qubits = [r["observable_qubit"] for r in rows]
        scores = [r["score"] for r in rows]
        covered = covered or {r["observable_qubit"]: len(r["features_seen"]) for r in rows}
        axis.plot(qubits, scores, color=colour, linewidth=2, marker=marker,
                  markersize=8, markeredgecolor=SURFACE, markeredgewidth=2,
                  label=label, zorder=3)
        axis.annotate(f"{label}  {scores[-1]:.4f}", xy=(qubits[-1], scores[-1]),
                      xytext=(8, 0), textcoords="offset points", va="center",
                      fontsize=9, color=INK, zorder=4,
                      bbox={"boxstyle": "round,pad=0.15", "fc": SURFACE, "ec": "none"})
        ceiling = classical_ceiling.get(key)
        if ceiling is not None:
            axis.axhline(ceiling, color=colour, linewidth=1, linestyle=(0, (4, 3)),
                         alpha=0.8, zorder=2)
            axis.annotate(f"classical, all 8 components: {ceiling:.4f}",
                          xy=(-0.35, ceiling), xytext=(0, 4), textcoords="offset points",
                          fontsize=8, color=MUTED)

    axis.set_xticks(range(8))
    axis.set_xticklabels([f"Z on q{q}\n{covered[q]} of 8" for q in range(8)],
                         fontsize=8, color=INK)
    axis.set_xlim(-0.4, 8.4)
    axis.set_xlabel("readout qubit  /  PCA components inside its light cone",
                    color=MUTED, fontsize=9)
    axis.set_ylabel("validation ROC-AUC (3-epoch screen)", color=MUTED, fontsize=9)
    axis.tick_params(colors=MUTED)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        axis.spines[spine].set_color("#d8d7d0")
    axis.grid(axis="y", color="#e9e8e2", linewidth=0.8, zorder=0)
    from matplotlib.lines import Line2D

    axis.legend(
        handles=[Line2D([], [], color=c, linewidth=2, marker=m, markersize=8, label=lab)
                 for key, (lab, c, m) in SERIES.items() if key in screenings],
        loc="lower right", frameon=False, fontsize=9, labelcolor=INK,
    )
    axis.set_title(
        "Same circuit, readout moved: validation AUC as the light cone widens",
        fontsize=11, color=INK, loc="left",
    )
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, facecolor=SURFACE)
    plt.close(figure)
    return output


def table_cost_audit(audit: dict) -> str:
    """The cloud execution cost audit (roadmap Phase 4 deliverable)."""
    lines = [
        "| arm | resilience | estimated (s) | actual (s) | ratio |",
        "|---|---|---|---|---|",
    ]
    for arm in audit["arms"]:
        lines.append(
            f"| {arm['arm']} | {arm['resilience_level']} | "
            f"{arm['estimated_seconds']:.2f} | {arm['actual_seconds']:.2f} | "
            f"{arm['ratio']:.2f}x |"
        )
    lines.append(
        f"| **total** | | **{audit['total_estimated_seconds']:.2f}** | "
        f"**{audit['total_actual_seconds']:.2f}** | "
        f"**{audit['underestimate_ratio']:.2f}x** |"
    )
    lines.append("")
    lines.append(
        f"One campaign consumed {audit['fraction_of_ceiling_actual']:.0%} of the "
        f"{audit['monthly_ceiling_seconds']:.0f}-second monthly ceiling against a "
        f"predicted {audit['fraction_of_ceiling_predicted']:.0%}, leaving "
        f"{audit['remaining_seconds']:.0f} seconds."
    )
    return "\n".join(lines)


def table_results(analysis: dict, baselines: dict) -> str:
    """The headline table: classical baselines and every quantum arm."""
    lines = [
        "| arm | split | n | groups | accuracy | 95% CI | balanced acc | F1 | AUC |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in baselines["arms"]:
        interval = row["intervals"]["accuracy"]
        lines.append(
            f"| {row['arm']} | test | {row['n_samples']} | {row['n_groups']} | "
            f"{row['accuracy']:.4f} | [{interval['low']:.4f}, {interval['high']:.4f}] | "
            f"{row['balanced_accuracy']:.4f} | {row['f1']:.4f} | "
            f"{row['roc_auc']:.4f} |"
        )
    for row in analysis["arms"]:
        interval = row["intervals"]["accuracy"]
        auc = "-" if row["roc_auc"] is None else f"{row['roc_auc']:.4f}"
        lines.append(
            f"| quantum ({row['arm']}) | test subset | {row['n_samples']} | "
            f"{row['n_groups']} | {row['accuracy']:.4f} | "
            f"[{interval['low']:.4f}, {interval['high']:.4f}] | "
            f"{row['balanced_accuracy']:.4f} | {row['f1']:.4f} | {auc} |"
        )
    lines.append("")
    lines.append(
        "Classical arms cover the full 1,474-image test split; quantum arms "
        "cover the frozen 100-sample hardware subset drawn from it. All "
        "intervals bootstrap over prototype groups (design D7)."
    )
    return "\n".join(lines)


def table_comparisons(analysis: dict) -> str:
    lines = [
        "| comparison | difference | 95% CI | p | verdict |",
        "|---|---|---|---|---|",
    ]
    for row in analysis["comparisons"]:
        if not row.get("verdict"):
            lines.append(
                f"| {row['comparison']} | - | - | - | {row.get('note', 'not comparable')} |"
            )
            continue
        state = "conclusive" if row["conclusive"] else "**inconclusive**"
        lines.append(
            f"| {row['comparison']} | {row['difference']:+.4f} | "
            f"[{row['ci_low']:.4f}, {row['ci_high']:.4f}] | {row['p_value']:.4f} | "
            f"{state} |"
        )
    return "\n".join(lines)


def run(output_dir: Path | None = None, manifest_path: Path | None = None) -> dict:
    root = repo_root()
    output_dir = Path(output_dir or root / "manuscript" / "figures")
    output_dir.mkdir(parents=True, exist_ok=True)
    analysis_dir = root / "artifacts" / "analysis"

    analysis = _load(analysis_dir / "hardware_analysis.json", "hardware analysis")
    baselines = _load(analysis_dir / "baselines.json", "classical baselines")
    metrics = _load(root / "artifacts" / "training" / "metrics.json", "training metrics")
    audit = _load(analysis_dir / "cost_audit.json", "cost audit")
    shot_noise = _load(analysis_dir / "shot_noise.json", "shot-noise bridge")
    # The external-validation arm is optional: this repository is usable with
    # LC25000 alone, and a missing NCT run must not block regenerating the rest.
    transfer_path = analysis_dir / "transfer_analysis.json"
    transfer = _load(transfer_path, "transfer analysis") if transfer_path.is_file() else None

    produced = {
        "cost_audit": figure_cost_audit(audit, output_dir / "cost_audit.png"),
        "circuit_cost": figure_circuit_cost(audit, output_dir / "circuit_cost.png"),
        "shot_noise": figure_shot_noise(shot_noise, output_dir / "shot_noise.png"),
        "ideal_vs_hardware": figure_ideal_vs_hardware(
            analysis, output_dir / "ideal_vs_hardware.png"
        ),
        "accuracy_intervals": figure_accuracy_intervals(
            analysis, output_dir / "accuracy_intervals.png"
        ),
        "training_curve": figure_training_curve(
            metrics, output_dir / "training_curve.png"
        ),
    }
    if transfer is not None:
        produced["transfer_auc"] = figure_transfer(
            transfer, output_dir / "transfer_auc.png"
        )
    # Round 2 stage A, once both datasets have been screened.
    round2 = root / "artifacts" / "round2"
    screening_paths = {"lc25000": round2 / "lc" / "screening.json",
                       "nct-crc": round2 / "nct" / "screening.json"}
    if all(path.is_file() for path in screening_paths.values()):
        screenings = {k: _load(v, f"round-2 screening ({k})")
                      for k, v in screening_paths.items()}
        ceiling = {}
        if transfer is not None:
            for arm in transfer["arms"]:
                key = {"LC25000": "lc25000", "NCT-CRC": "nct-crc"}.get(arm["dataset"])
                if key:
                    ceiling[key] = arm["classical"]["logistic_regression"]["validation_auc"]
        produced["coverage_dose_response"] = figure_coverage_dose_response(
            screenings, ceiling, output_dir / "coverage_dose_response.png"
        )

    # Overview and round-2 figures: the circuit, its light cone, the pipeline,
    # results, training, hardware placement, and the project in five steps.
    from qml_colon.analysis.figures_round2 import produce

    produced.update(produce(root, output_dir))

    tables_path = root / "manuscript" / "tables.md"
    tables_path.write_text(
        "# Generated tables\n\n"
        "Regenerated from recorded artifacts by `qml_colon.analysis.figures`.\n"
        "Do not edit by hand.\n\n"
        "## Headline results\n\n" + table_results(analysis, baselines) + "\n\n"
        "## Arm comparisons\n\n" + table_comparisons(analysis) + "\n\n"
        "## Cloud execution cost audit\n\n" + table_cost_audit(audit) + "\n",
        encoding="utf-8",
    )

    for name, path in produced.items():
        print(f"  {name:<22} -> {path}")
    print(f"  {'tables':<22} -> {tables_path}")

    # Redirectable alongside output_dir: writing files to a temp directory
    # while recording them in the production manifest leaves provenance
    # pointing at a path that will be reaped.
    manifest = Manifest(manifest_path or default_manifest_path(root), root=root)
    for name, path in produced.items():
        manifest.record_artifact(
            f"figure_{name}", path, stage=STAGE, stage_version=STAGE_VERSION,
            upstream=["hardware_analysis"] if "hardware_analysis" in manifest.artifacts else [],
        )
    manifest.record_artifact(
        "tables", tables_path, stage=STAGE, stage_version=STAGE_VERSION
    )
    manifest.save()
    return {name: str(path) for name, path in produced.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        run(output_dir=args.output_dir)
    except FigureError as error:
        print(f"\nFAILED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
