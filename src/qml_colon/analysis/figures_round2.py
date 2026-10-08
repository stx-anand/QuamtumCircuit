"""Overview and round-2 figures: the circuit, its light cone, the pipeline, the results.

Every figure is built from recorded artifacts, and the circuit drawings from the
circuit itself -- gates are read from the decomposed qiskit circuit and their
liveness from `quantum.coverage`, never placed by hand. `figures.run()` calls
`produce()`, so `python -m qml_colon.analysis.figures` regenerates them all.

Colour follows the validated reference palette (blue, orange, aqua, violet; light
surface; worst adjacent CVD dE 9.2, so every mark also carries a direct label).
Text stays in neutral ink.
"""

from __future__ import annotations

import json
from pathlib import Path

from qml_colon.quantum import coverage as coverage_module
from qml_colon.quantum.model import ModelConfig, build_model

INK, MUTED, SURFACE, RULE, GRID = "#1f1f1e", "#6b6a63", "#fcfcfb", "#d8d7d0", "#e9e8e2"
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
TINT = {BLUE: "#cde2fb", ORANGE: "#fad9cc", VIOLET: "#d2cee9", AQUA: "#c6ecde"}
DEAD_FILL, DEAD_EDGE, DEAD_INK = "#f3f2ee", "#dcdbd4", "#b4b3ab"
DATASET = {"lc25000": ("LC25000", BLUE, "o"), "nct-crc": ("NCT-CRC", ORANGE, "s")}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _axes_style(axis, grid: str | None = "x") -> None:
    axis.set_facecolor(SURFACE)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        axis.spines[spine].set_color(RULE)
    axis.tick_params(colors=MUTED, labelsize=8)
    if grid:
        axis.grid(axis=grid, color=GRID, linewidth=0.8, zorder=0)


def _save(figure, output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    _plt().close(figure)
    return output


def _load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


# --- the circuit, read from qiskit --------------------------------------------------------


def circuit_gates(config: ModelConfig) -> tuple[list[dict], int, int]:
    """(gates, n_qubits, n_columns) of the decomposed circuit, in drawing order.

    Each gate: kind ("input", "weight", "cx"), index (feature, weight or CX
    number), qubits, column. Consecutive rotations share a column; every CX gets
    its own, so the ladder reads as a staircase.
    """
    model = build_model(config)
    circuit = model.circuit
    while not {i.operation.name for i in circuit.data} <= {"ry", "cx"}:
        circuit = circuit.decompose()
    inputs = {p: i for i, p in enumerate(model.input_params)}
    weights = {p: i for i, p in enumerate(model.weight_params)}

    gates, column, cx_index = [], -1, 0
    used: set[int] = set()
    previous = None
    for instruction in circuit.data:
        qubits = [circuit.find_bit(q).index for q in instruction.qubits]
        name = instruction.operation.name
        if name == "ry":
            if previous != "ry" or qubits[0] in used:
                column, used = column + 1, set()
            used.add(qubits[0])
            parameter = instruction.operation.params[0]
            if parameter in inputs:
                gates.append({"kind": "input", "index": inputs[parameter], "qubits": qubits,
                              "col": column})
            else:
                gates.append({"kind": "weight", "index": weights[parameter], "qubits": qubits,
                              "col": column})
        else:
            column += 1
            gates.append({"kind": "cx", "index": cx_index, "qubits": qubits, "col": column})
            cx_index += 1
        previous = name
    return gates, circuit.num_qubits, column + 1


def mark_live(gates: list[dict], cov) -> list[dict]:
    """Attach `live` from the coverage analysis: can this gate change the readout?"""
    live_cx = {index for index, _ in cov.live_two_qubit}
    for gate in gates:
        gate["live"] = {
            "input": gate["index"] in set(cov.features_seen),
            "weight": gate["index"] in set(cov.live_weights),
            "cx": gate["index"] in live_cx,
        }[gate["kind"]]
    return gates


def _draw_circuit(axis, gates, n_qubits, n_columns, readout: int, show_live: bool,
                  feature_labels: bool = True) -> None:
    from matplotlib.patches import Arc, Circle, FancyBboxPatch

    axis.set_facecolor(SURFACE)
    axis.axis("off")
    right = n_columns + 1.5
    seen = {g["index"] for g in gates if g["kind"] == "input" and g.get("live", True)}
    for q in range(n_qubits):
        axis.plot([-0.7, right - 0.35], [-q, -q], color=RULE, linewidth=1.2, zorder=1)
        label = f"q{q}"
        if feature_labels:
            label = f"PCA {q + 1}  →  q{q}"
        dim = show_live and q not in seen
        axis.text(-0.9, -q, label, ha="right", va="center", fontsize=8.5,
                  color=DEAD_INK if dim else INK)

    for gate in gates:
        alive = gate.get("live", True) or not show_live
        x = gate["col"]
        if gate["kind"] in ("input", "weight"):
            colour = ORANGE if gate["kind"] == "input" else BLUE
            q = gate["qubits"][0]
            text = f"x{gate['index']}" if gate["kind"] == "input" else f"θ{gate['index']}"
            axis.add_patch(FancyBboxPatch(
                (x - 0.36, -q - 0.3), 0.72, 0.6, boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=TINT[colour] if alive else DEAD_FILL,
                edgecolor=colour if alive else DEAD_EDGE, linewidth=1.1, zorder=3))
            axis.text(x, -q, text, ha="center", va="center", fontsize=7,
                      color=INK if alive else DEAD_INK, zorder=4)
        else:
            control, target = gate["qubits"]
            colour = INK if alive else DEAD_EDGE
            axis.plot([x, x], [-control, -target], color=colour, linewidth=1.4, zorder=2)
            axis.add_patch(Circle((x, -control), 0.09, color=colour, zorder=3))
            axis.add_patch(Circle((x, -target), 0.2, facecolor=SURFACE, edgecolor=colour,
                                  linewidth=1.4, zorder=3))
            axis.plot([x - 0.2, x + 0.2], [-target, -target], color=colour, lw=1.2, zorder=4)
            axis.plot([x, x], [-target - 0.2, -target + 0.2], color=colour, lw=1.2, zorder=4)

    # the measurement on the readout qubit
    mx = n_columns + 0.95
    axis.add_patch(FancyBboxPatch((mx - 0.4, -readout - 0.32), 0.8, 0.64,
                                  boxstyle="round,pad=0.02,rounding_size=0.08",
                                  facecolor=TINT[VIOLET], edgecolor=VIOLET, linewidth=1.4,
                                  zorder=3))
    axis.add_patch(Arc((mx, -readout - 0.12), 0.5, 0.42, theta1=0, theta2=180,
                       color=VIOLET, linewidth=1.3, zorder=4))
    axis.plot([mx, mx + 0.2], [-readout - 0.12, -readout + 0.18], color=VIOLET, lw=1.3,
              zorder=4)
    axis.text(mx + 0.6, -readout, f"⟨Z{readout}⟩", ha="left", va="center", fontsize=10,
              color=INK, fontweight="bold")
    axis.set_xlim(-3.2, n_columns + 2.8)
    axis.set_ylim(-n_qubits + 0.3, 1.35)


def _brackets(axis, spans: list[tuple[float, float, str]], y: float = 0.62) -> None:
    for start, end, text in spans:
        axis.plot([start, start, end, end], [y - 0.1, y, y, y - 0.1], color=MUTED, lw=0.9)
        axis.text((start + end) / 2, y + 0.1, text, ha="center", va="bottom", fontsize=8,
                  color=INK)


def figure_circuit_diagram(config: ModelConfig, output: Path) -> Path:
    """The round-2 circuit, gate by gate, with what each part does."""
    plt = _plt()
    gates, n_qubits, n_columns = circuit_gates(config)
    cov = coverage_module.analyse(config)
    mark_live(gates, cov)
    figure, axis = plt.subplots(figsize=(15, 5.6), facecolor=SURFACE)
    _draw_circuit(axis, gates, n_qubits, n_columns, config.observable_qubit, show_live=False)

    weight_cols = sorted({g["col"] for g in gates if g["kind"] == "weight"})
    input_cols = sorted({g["col"] for g in gates if g["kind"] == "input"})
    spans = [(input_cols[0] - 0.4, input_cols[-1] + 0.4, "① encode\nyour 8 numbers")]
    layer_starts = weight_cols[:-1]
    for k, start in enumerate(layer_starts, 1):
        end = (layer_starts[k] - 1) if k < len(layer_starts) else weight_cols[-1] - 1
        spans.append((start - 0.4, end + 0.4, f"② trainable layer {k}: rotate, then entangle"))
    spans.append((weight_cols[-1] - 0.4, weight_cols[-1] + 0.4, "final\nrotations"))
    spans.append((n_columns + 0.55, n_columns + 1.35, "③ measure"))
    _brackets(axis, spans)

    n_cx = sum(g["kind"] == "cx" for g in gates)
    n_w = sum(g["kind"] == "weight" for g in gates)
    axis.text(-3.1, -n_qubits + 0.05, (
        f"8 qubits  ·  {n_cx} CX gates  ·  {n_w} trainable angles θ  ·  "
        f"readout: Z on qubit {config.observable_qubit}, which every input can reach  ·  "
        "tumour if ⟨Z⟩ is above the threshold"), fontsize=8.5, color=MUTED, va="top")
    legend = [(ORANGE, "RY(x): data in — one PCA feature per qubit, angle in [0, π]"),
              (BLUE, "RY(θ): trainable rotation, learned in training"),
              (INK, "CX: entangles neighbours (● control, ⊕ target)"),
              (VIOLET, "measurement: expectation value of Z, between −1 and +1")]
    for i, (colour, text) in enumerate(legend):
        y = -n_qubits - 0.45 - 0.42 * i
        axis.add_patch(plt.Rectangle((-3.0, y - 0.14), 0.32, 0.28,
                                     facecolor=TINT.get(colour, SURFACE), edgecolor=colour))
        axis.text(-2.5, y, text, fontsize=8, color=INK, va="center")
    axis.set_ylim(-n_qubits - 2.0, 1.45)
    axis.set_title(
        "The quantum classifier: encode 8 image features, apply 3 trainable layers, "
        "read one qubit", loc="left", fontsize=12, color=INK)
    return _save(figure, output)


def figure_light_cone(round1: ModelConfig, round2: ModelConfig, output: Path) -> Path:
    """Which gates can change the answer: round 1 (Z on q0) against round 2 (Z on q7)."""
    plt = _plt()
    panels = []
    for config in (round1, round2):
        gates, n_qubits, n_columns = circuit_gates(config)
        cov = coverage_module.analyse(config)
        panels.append((config, mark_live(gates, cov), n_qubits, n_columns, cov))
    widths = [p[3] for p in panels]
    figure, axes = plt.subplots(2, 1, figsize=(15, 9.2), facecolor=SURFACE,
                                gridspec_kw={"hspace": 0.32})
    for axis, (config, gates, n_qubits, n_columns, cov), name in zip(
            axes, panels, ("Round 1", "Round 2"), strict=True):
        _draw_circuit(axis, gates, n_qubits, n_columns, config.observable_qubit, show_live=True)
        axis.set_xlim(-3.2, max(widths) + 2.8)
        live_cx = len(cov.live_two_qubit)
        axis.set_title(
            f"{name}: readout on qubit {config.observable_qubit} — "
            f"{len(cov.features_seen)} of {cov.n_features} inputs, "
            f"{len(cov.live_weights)} of {cov.n_weights} trainable angles and "
            f"{live_cx} of {cov.n_two_qubit} CX gates can affect the answer",
            loc="left", fontsize=10.5, color=INK)
    figure.text(0.012, 0.015, (
        "Coloured: inside the readout's light cone (can change ⟨Z⟩).  Grey: outside it "
        "(cannot, whatever its value).  Computed by quantum/coverage.py on the circuits "
        "as built."), fontsize=8.5, color=MUTED)
    figure.suptitle("Why round 1 failed on new patients: its readout could only see "
                    "3 of its 8 inputs", x=0.012, ha="left", fontsize=13, color=INK)
    return _save(figure, output)


# --- the pipeline -------------------------------------------------------------------------


def figure_pipeline(root: Path, config: ModelConfig, output: Path) -> Path:
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    plt = _plt()
    lc = _load(root / "artifacts" / "data" / "split.json") or {}
    nct = _load(root / "artifacts" / "nct" / "split.json") or {}

    def counts(split):
        images = split.get("images", {})
        return [len(images.get(k, [])) for k in ("train", "validation", "test")]

    lc_n, nct_n = counts(lc), counts(nct)
    cov = coverage_module.analyse(config)
    stages = [
        ("H&E tissue images", ORANGE,
         f"LC25000 colon: {sum(lc_n):,} images\nsplit by source tile\n"
         f"{lc_n[0]:,} / {lc_n[1]:,} / {lc_n[2]:,}\n\n"
         f"NCT-CRC, other patients:\n{nct_n[0]:,} / {nct_n[1]:,} / {nct_n[2]:,}\n\n"
         "(train / validation / test)"),
        ("ResNet18", BLUE, "pretrained on ImageNet,\nfrozen\n\n512 features\nper image"),
        ("PCA + scaling", BLUE, "8 components,\nscaled to [0, π]\n\nfitted on training\nrows only"),
        ("8-qubit circuit", VIOLET,
         f"RY encoding\nRealAmplitudes ×{config.ansatz_reps}\n{cov.n_two_qubit} CX · "
         f"{cov.n_weights} angles\n\nreadout ⟨Z{config.observable_qubit}⟩"),
        ("Decision", AQUA, "tumour if\n⟨Z⟩ > threshold\n\nelse benign /\nnormal tissue"),
    ]
    figure, axis = plt.subplots(figsize=(15, 5.4), facecolor=SURFACE)
    axis.axis("off")
    width, gap = 2.45, 0.6
    for i, (title, colour, body) in enumerate(stages):
        x = i * (width + gap)
        axis.add_patch(FancyBboxPatch((x, 0), width, 3.2,
                                      boxstyle="round,pad=0.04,rounding_size=0.18",
                                      facecolor=TINT[colour], edgecolor=colour, linewidth=1.5))
        axis.text(x + width / 2, 2.85, title, ha="center", va="center", fontsize=11,
                  color=INK, fontweight="bold")
        axis.text(x + width / 2, 1.45, body, ha="center", va="center", fontsize=8.6,
                  color=INK, linespacing=1.35)
        if i < len(stages) - 1:
            axis.add_patch(FancyArrowPatch((x + width + 0.06, 1.6), (x + width + gap - 0.06, 1.6),
                                           arrowstyle="-|>", mutation_scale=16, color=MUTED,
                                           linewidth=1.5))
    total = len(stages) * (width + gap) - gap
    quantum_x = 3 * (width + gap)
    axis.plot([0, quantum_x - gap], [-0.2, -0.2], color=BLUE, lw=2)
    axis.text(0, -0.45, "classical: computed once per image", fontsize=9, color=INK,
              va="center")
    axis.plot([quantum_x, quantum_x + width], [-0.2, -0.2], color=VIOLET, lw=2)
    axis.text(quantum_x, -0.45, "quantum: simulator or IBM hardware", fontsize=9, color=INK,
              va="center")
    for y, text in ((-1.0, "Training: exact simulation of the circuit (statevector), 20 epochs;"
                           " the epoch kept is chosen on validation data only"),
                    (-1.45, "Testing: simulation on the full test sets, then IBM quantum "
                            "hardware (ibm_kingston) on frozen 100-image subsets")):
        axis.text(0, y, text, fontsize=9, color=MUTED, va="center")
    axis.set_xlim(-0.2, total + 0.2)
    axis.set_ylim(-1.8, 3.6)
    axis.set_title("From a tissue image to a prediction", loc="left", fontsize=13, color=INK)
    return _save(figure, output)


# --- results ------------------------------------------------------------------------------


def figure_results_overview(transfer: dict, output: Path) -> Path:
    """Test ROC-AUC with 95% intervals: quantum round 1, round 2, classical; both datasets."""
    plt = _plt()
    arms = {a["dataset"]: a for a in transfer["arms"]}
    rows = [("Quantum, round 1\nreadout sees 3 of 8 inputs", VIOLET, ""),
            ("Quantum, round 2\nreadout sees all 8", BLUE, " (round 2)"),
            ("Classical: logistic regression\nsame 8 features", AQUA, None)]
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.4), facecolor=SURFACE, sharey=True)
    for axis, dataset in zip(axes, ("LC25000", "NCT-CRC"), strict=True):
        _axes_style(axis)
        axis.axvline(0.5, color=RULE, linestyle=(0, (3, 3)), linewidth=1.2, zorder=1)
        axis.text(0.505, 2.45, "chance", color=MUTED, fontsize=8, va="center")
        for y, (_label, colour, suffix) in enumerate(rows):
            if suffix is None:
                value = arms[dataset]["classical"]["logistic_regression"]["test_auc"]
                ci = None
            else:
                quantum = arms[dataset + suffix]["quantum"]
                value, ci = quantum["test_auc"], quantum.get("test_auc_ci")
            yy = 2 - y
            if ci:
                low, high = (ci["low"], ci["high"]) if isinstance(ci, dict) else ci
                axis.plot([low, high], [yy, yy], color=INK, linewidth=1.3, zorder=2)
                for end in (low, high):
                    axis.plot([end, end], [yy - 0.08, yy + 0.08], color=INK, lw=1.3, zorder=2)
            axis.scatter([value], [yy], s=110, color=colour, edgecolor=SURFACE, linewidth=1.5,
                         zorder=3)
            axis.text(value - 0.012, yy + 0.2, f"{value:.4f}", ha="right" if value > 0.8 else
                      "left", fontsize=9, color=INK)
        axis.set_xlim(0.38, 1.02)
        axis.set_ylim(-0.6, 2.7)
        axis.set_title(f"{dataset}" + ("  (internal test split)" if dataset == "LC25000"
                                        else "  (different patients)"),
                       loc="left", fontsize=10.5, color=INK)
        axis.set_xlabel("test ROC-AUC  (1 = perfect ranking, 0.5 = chance)", color=MUTED,
                        fontsize=9)
    axes[0].set_yticks([2, 1, 0])
    axes[0].set_yticklabels([r[0] for r in rows], fontsize=9, color=INK)
    figure.text(0.01, -0.04, "Whiskers: 95% bootstrap intervals (source-tile groups on "
                "LC25000, images on NCT-CRC). The classical point has no recorded interval.",
                fontsize=8, color=MUTED)
    figure.suptitle("Round 2 fixed the transfer to new patients; classical models still lead",
                    x=0.01, ha="left", fontsize=13, color=INK)
    figure.tight_layout()
    return _save(figure, output)


def figure_round2_training(metrics: dict[str, dict], output: Path) -> Path:
    plt = _plt()
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.4), facecolor=SURFACE)
    for key, record in metrics.items():
        label, colour, marker = DATASET[key]
        epochs = record["epochs"]
        x = [e["epoch"] for e in epochs]
        auc = [e["validation_roc_auc"] for e in epochs]
        loss = [e["train_loss"] for e in epochs]
        best = record["summary"]["best_epoch"]
        axes[0].plot(x, auc, color=colour, marker=marker, markersize=5, linewidth=1.8,
                     label=label, zorder=3)
        axes[0].scatter([best], [auc[best]], s=170, facecolor="none", edgecolor=INK,
                        linewidth=1.5, zorder=4)
        below = key == "lc25000"
        axes[0].annotate(f"{label}: epoch {best} kept, {auc[best]:.4f}",
                         xy=(best, auc[best]), xytext=(0, -20) if below else (-12, 10),
                         textcoords="offset points", ha="center" if below else "right",
                         fontsize=8.5, color=INK)
        axes[1].plot(x, loss, color=colour, marker=marker, markersize=5, linewidth=1.8,
                     label=label, zorder=3)
    for axis, ylabel, title in (
            (axes[0], "validation ROC-AUC", "Validation AUC by epoch (ring: the epoch kept)"),
            (axes[1], "training loss", "Training loss by epoch")):
        _axes_style(axis, grid="y")
        axis.set_xlabel("epoch (counted from 0)", color=MUTED, fontsize=9)
        axis.set_ylabel(ylabel, color=MUTED, fontsize=9)
        axis.set_title(title, loc="left", fontsize=10.5, color=INK)
        axis.set_xticks(range(0, 20, 2))
        axis.legend(frameon=False, fontsize=9, labelcolor=INK)
    figure.suptitle("Round-2 training: 20 epochs each, the epoch kept chosen on validation "
                    "data only", x=0.01, ha="left", fontsize=13, color=INK)
    figure.tight_layout()
    return _save(figure, output)


# --- hardware -----------------------------------------------------------------------------


def hardware_runs(analysis: dict) -> list[dict]:
    """Every round-2 hardware run with its signal retention, qubits, day and arm."""
    runs, seen = [], set()

    def add(dataset, arm, provenance, deviation, label_extra=""):
        job = provenance.get("job_id")
        if job in seen:
            return
        seen.add(job)
        layout = provenance.get("layout") or []
        runs.append({
            "dataset": dataset, "arm": arm, "job_id": job,
            "date": (provenance.get("submitted_at") or "")[:10],
            "submitted_at": provenance.get("submitted_at") or "",
            "layout": layout, "chain": f"qubits {min(layout)}–{max(layout)}" if layout else "?",
            "account": provenance.get("account_profile"),
            "retention": deviation["signal_retention"],
            "deviation": deviation["mean_abs_deviation"], "extra": label_extra,
        })

    for record in analysis.get("round2", []):
        name = record["dataset"]
        for arm, deviation in record["deviations"].items():
            add(name, arm, record["arm_provenance"][arm], deviation)
        control = record.get("same_qubit_control")
        if control:
            add(name, "unmitigated", control["provenance"], control["deviation"],
                "paired control" if not control["exploratory"] else "same-qubit check")
        for diagnostic in record.get("diagnostics", []):
            add(name, "unmitigated", diagnostic["provenance"], diagnostic["deviation"],
                {"qubits-or-day": "qubits-or-day check"}.get(diagnostic.get("question"),
                                                              "same-qubit check"))
    runs.sort(key=lambda r: r["submitted_at"])
    return runs


def figure_hardware_qubits(analysis: dict, output: Path) -> Path:
    plt = _plt()
    runs = hardware_runs(analysis)
    chains = sorted({r["chain"] for r in runs}, key=lambda c: -int(c.split()[1].split("–")[0]))
    chain_colour = dict(zip(chains, (BLUE, ORANGE, AQUA, VIOLET), strict=False))
    figure, axis = plt.subplots(figsize=(12.5, 0.55 * len(runs) + 2.2), facecolor=SURFACE)
    _axes_style(axis)
    axis.axvline(1.0, color=RULE, linewidth=1.2, zorder=1)
    axis.text(1.0, len(runs) - 0.35, "ideal\n(all signal kept)", ha="center", fontsize=8,
              color=MUTED)
    for y, run in enumerate(reversed(runs)):
        colour = chain_colour[run["chain"]]
        marker = "D" if run["arm"] == "mitigated" else "o"
        axis.plot([0, run["retention"]], [y, y], color=GRID, linewidth=1, zorder=1)
        axis.scatter([run["retention"]], [y], s=120, marker=marker, color=colour,
                     edgecolor=SURFACE, linewidth=1.5, zorder=3)
        axis.text(run["retention"] + 0.015, y, f"{run['retention']:.3f}", va="center",
                  fontsize=8.5, color=INK)
        what = "error mitigation (ZNE)" if run["arm"] == "mitigated" else "no mitigation"
        tail = f" · {run['extra']}" if run["extra"] else ""
        day = run["date"][8:10].lstrip("0") + " Oct" if run["date"][5:7] == "10" else run["date"]
        axis.text(-0.02, y, f"{DATASET[run['dataset']][0]} · {day} · {run['chain']} · "
                  f"{what}{tail}", ha="right", va="center", fontsize=8.5, color=INK)
    axis.set_yticks([])
    axis.set_xlim(0, 1.12)
    axis.set_ylim(-0.7, len(runs) + 0.4)
    axis.set_xlabel("share of the ideal signal that reached the readout "
                    "(fitted scale of hardware ⟨Z⟩ on ideal ⟨Z⟩)", color=MUTED, fontsize=9)
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], marker="o", linestyle="", color=chain_colour[c], markersize=9,
                      label=c) for c in chains]
    handles += [Line2D([], [], marker="o", linestyle="", color=MUTED, markersize=8,
                       label="no mitigation"),
                Line2D([], [], marker="D", linestyle="", color=MUTED, markersize=8,
                       label="error mitigation (ZNE)")]
    axis.legend(handles=handles, loc="lower right", frameon=False, fontsize=8.5,
                labelcolor=INK)
    figure.subplots_adjust(left=0.36, right=0.98)
    figure.suptitle(_hardware_headline(runs), x=0.01, ha="left", fontsize=12, color=INK)
    figure.text(0.01, -0.02, "Round 2 on ibm_kingston, 100 frozen test images per run, 4,096 "
                "shots, in the order they ran. The physical qubits are chosen by the compiler "
                "from each day's calibration unless pinned.", fontsize=8, color=MUTED)
    return _save(figure, output)


def _hardware_headline(runs: list[dict]) -> str:
    check = next((r for r in runs if r["extra"] == "qubits-or-day check"), None)
    if check is None:
        return "Hardware: which qubits the circuit lands on changed the signal kept"
    if check["retention"] >= 0.75:
        return "Hardware: the qubits the circuit lands on matter more than error mitigation"
    if check["retention"] <= 0.55:
        return "Hardware: the device had a worse day; error mitigation recovered only a little"
    return "Hardware: both the qubits and the day changed the signal kept"


# --- the story ----------------------------------------------------------------------------


def _hardware_lesson(runs: list[dict]) -> str:
    check = next((r for r in runs if r["extra"] == "qubits-or-day check"), None)
    if check is not None and check["retention"] >= 0.75:
        return "the qubits a circuit lands on mattered more than error mitigation"
    if check is not None and check["retention"] <= 0.55:
        return "a worse day on the device cost more than error mitigation recovered"
    return "where the circuit lands changed how much signal survived"


def figure_project_story(transfer: dict, hardware_r1: dict, analysis: dict | None,
                         output: Path) -> Path:
    import textwrap

    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    plt = _plt()
    arms = {a["dataset"]: a for a in transfer["arms"]}
    lc1 = arms["LC25000"]["quantum"]["test_auc"]
    nct1 = arms["NCT-CRC"]["quantum"]["test_auc"]
    nct_classical = arms["NCT-CRC"]["classical"]["logistic_regression"]["test_auc"]
    nct2 = arms["NCT-CRC (round 2)"]["quantum"]["test_auc"]
    seen = len(arms["NCT-CRC"]["readout_coverage"]["features_seen"])
    disagreements = hardware_r1["deviations"]["unmitigated"]["disagreements"]
    runs = hardware_runs(analysis) if analysis else []
    plain = [r["retention"] for r in runs if r["arm"] == "unmitigated"]
    cards = [
        ("1  Works internally", BLUE, f"{lc1:.4f}", "LC25000 test ROC-AUC",
         f"IBM hardware matched the simulator: {disagreements} of 100 predictions differed"),
        ("2  Fails on new patients", ORANGE, f"{nct1:.4f}", "NCT-CRC test AUC (chance: 0.5)",
         f"classical models on the same 8 features: {nct_classical:.4f}"),
        ("3  Cause found", VIOLET, f"{seen} of 8", "inputs the readout could see",
         "Z on qubit 0 reaches only qubits 0-2; a linear model on those 3 inputs fails "
         "there too"),
        ("4  Fixed, rules set first", BLUE, f"{nct2:.4f}", "NCT-CRC test ROC-AUC, round 2",
         "readout moved to qubit 7, which sees all 8 inputs; classical still ahead"),
        ("5  Real hardware", AQUA,
         f"{max(plain):.2f} vs {min(plain):.2f}" if plain else "-",
         "signal kept on two qubit chains",
         "on good qubits the hardware tracked the simulator closely; "
         + _hardware_lesson(runs)),
    ]
    figure, axis = plt.subplots(figsize=(15.5, 3.9), facecolor=SURFACE)
    axis.axis("off")
    width, gap, height = 2.65, 0.45, 2.4
    for i, (title, colour, big, caption, body) in enumerate(cards):
        x = i * (width + gap)
        axis.add_patch(FancyBboxPatch((x, 0), width, height,
                                      boxstyle="round,pad=0.04,rounding_size=0.18",
                                      facecolor=TINT[colour], edgecolor=colour, linewidth=1.5))
        axis.text(x + 0.14, height - 0.25, title, ha="left", va="center", fontsize=10,
                  color=INK, fontweight="bold")
        axis.text(x + 0.14, height - 0.8, big, ha="left", va="center", fontsize=21, color=INK)
        axis.text(x + 0.14, height - 1.18, caption, ha="left", va="center", fontsize=8,
                  color=MUTED)
        axis.text(x + 0.14, height - 1.45, "\n".join(textwrap.wrap(body, 30)), ha="left",
                  va="top", fontsize=8.6, color=INK, linespacing=1.3)
        if i < len(cards) - 1:
            axis.add_patch(FancyArrowPatch((x + width + 0.05, height / 2),
                                           (x + width + gap - 0.05, height / 2),
                                           arrowstyle="-|>", mutation_scale=15, color=MUTED))
    axis.set_xlim(-0.1, len(cards) * (width + gap))
    axis.set_ylim(-0.1, height + 0.1)
    axis.set_title("The project in five steps", loc="left", fontsize=13, color=INK)
    return _save(figure, output)


# --- entry point --------------------------------------------------------------------------


def produce(root: Path, output_dir: Path) -> dict[str, Path]:
    """Every figure whose inputs exist. Returns {name: path}."""
    from qml_colon.quantum.provenance import ROUND1_CONFIG, load_model_for_weights

    produced: dict[str, Path] = {}
    round2 = root / "artifacts" / "round2"
    weights = round2 / "nct" / "final" / "quantum_weights.npy"
    if not weights.is_file():
        return produced
    _, _, provenance = load_model_for_weights(weights)
    config = provenance.config

    produced["circuit_diagram"] = figure_circuit_diagram(config, output_dir / "circuit_diagram.png")
    produced["light_cone"] = figure_light_cone(ROUND1_CONFIG, config, output_dir / "light_cone.png")
    produced["pipeline_overview"] = figure_pipeline(root, config,
                                                    output_dir / "pipeline_overview.png")

    transfer = _load(root / "artifacts" / "analysis" / "transfer_analysis.json")
    if transfer:
        produced["results_overview"] = figure_results_overview(
            transfer, output_dir / "results_overview.png")
    metrics = {k: _load(round2 / t / "final" / "metrics.json")
               for k, t in (("lc25000", "lc"), ("nct-crc", "nct"))}
    if all(metrics.values()):
        produced["round2_training"] = figure_round2_training(
            metrics, output_dir / "round2_training.png")
    analysis = _load(round2 / "hardware" / "hardware_analysis.json")
    if analysis and analysis.get("round2"):
        produced["hardware_qubits"] = figure_hardware_qubits(
            analysis, output_dir / "hardware_qubits.png")
    hardware_r1 = _load(root / "artifacts" / "analysis" / "hardware_analysis.json")
    if transfer and hardware_r1:
        produced["project_story"] = figure_project_story(
            transfer, hardware_r1, analysis, output_dir / "project_story.png")
    return produced

