# ruff: noqa: E501 -- most of this file is Markdown, whose table rows cannot wrap.
"""Build docs/study/16-hardware-code-and-formulas.md with verbatim snippets.

Snippets are cut from the source by AST spans, so the code and the line numbers
in the document are exactly what is in the repository.
"""

import ast
from pathlib import Path

ROOT = Path(".")
SRC = ROOT / "src" / "qml_colon"


def span(path: Path, name: str) -> tuple[int, int]:
    """Line span of a function, method (Class.method) or top-level name."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    parts = name.split(".")
    body = tree.body
    node = None
    for part in parts:
        node = next(n for n in body if getattr(n, "name", None) == part
                    or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) == part
                                                          for t in n.targets)))
        body = getattr(node, "body", [])
    start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
    return start, node.end_lineno


def snippet(rel: str, name: str | None = None, lines: tuple[int, int] | None = None,
            trim: int | None = None) -> str:
    path = ROOT / rel
    text = path.read_text(encoding="utf-8").split("\n")
    start, end = lines if lines else span(path, name)
    body = text[start - 1:end]
    note = ""
    if trim and len(body) > trim:
        body = body[:trim]
        note = f"\n    # ... continues to line {end}"
        end_shown = start + trim - 1
    else:
        end_shown = end
    return (f"`{rel}`, lines {start}–{end_shown}\n\n```python\n" + "\n".join(body)
            + note + "\n```\n")


def lines_of(rel: str, first: str, last: str) -> tuple[int, int]:
    text = (ROOT / rel).read_text(encoding="utf-8").split("\n")
    a = next(i for i, line in enumerate(text, 1) if line.startswith(first))
    b = next(i for i, line in enumerate(text, 1) if i > a and line.startswith(last))
    return a, b


H = "src/qml_colon/hardware/"
cost_consts = lines_of(H + "cost.py", "MEASURED_SECONDS_PER_SHOT", "}")

doc = []
w = doc.append

w(r"""# 16 — Hardware: the Code, the Files, and the Formulas

This is the one document to have open when you explain the project to your mentor.
Part 1 follows a hardware run through the code, file by file, with the real code.
Part 2 collects every formula the project uses, each tied to the file that
implements it. Part 3 has the numbers to quote and the questions to expect.

Every code block below is copied verbatim from the repository, with its file and
line numbers. If the code changes, rebuild this page rather than editing the snippets:
`.venv\Scripts\python.exe scripts\build_study_16.py` from the repository root.

---

## 16.1 A hardware run in one picture

```
 trained weights + config sidecar          (artifacts/round2/<tag>/final/)
            │  load_model_for_weights()  — the circuit is rebuilt from the sidecar
            ▼
 transpile to ibm_kingston                 quantum/transpile.py
            │  optional: pin physical qubits (initial_layout)
            ▼
 one PUB = circuit + Z observable + 100 parameter rows
            │  build_pub()                hardware/execution.py
            ▼
 cost estimate  →  ledger check against THIS account's live allowance
            │  estimate(), CostLedger.check()   hardware/cost.py
            │  (a run that would breach it is withheld, not submitted)
            ▼
 EstimatorV2 on IBM  (resilience 0 = raw, resilience 2 = ZNE + twirling + TREX)
            │  run_campaign()             hardware/execution.py
            ▼
 100 expectation values ⟨Z₇⟩ + job id + QPU seconds  →  campaign_*.json, ledger, manifest
            ▼
 analysis: deviation from ideal, signal kept, disagreements, paired bootstrap
                                          analysis/round2_hardware.py
```

The driver that strings these together is `run_arm()` in
`hardware/round2_campaign.py` (16.3.9). Without `--submit`, every step runs except
the submission itself, and nothing is spent.

---

## 16.2 The files to know

| file | role | key functions |
|---|---|---|
| `src/qml_colon/credentials.py` | IBM keys from the environment or the gitignored `credentials.local.toml`; one named profile per team member's account; every key redacted from logs | `load_credentials`, `_read_local_section` |
| `src/qml_colon/hardware/backends.py` | connect to IBM Quantum; choose the device (pinned, or least busy) | `_service`, `resolve_backend` |
| `src/qml_colon/hardware/subset.py` | the frozen, class-balanced 100-image test subset that hardware runs on | `draw_subset`, `validate_subset` |
| `src/qml_colon/hardware/plan.py` | the analysis plan, written before any job and never overwritten | `AnalysisPlan.save`, `require_predates` |
| `src/qml_colon/quantum/transpile.py` | compile the circuit to the device's gates and qubits | `transpile_conventional`, `transpile_both` |
| `src/qml_colon/hardware/cost.py` | QPU-time estimate and the budget gate | `estimate`, `CostLedger.check` |
| `src/qml_colon/hardware/execution.py` | build the PUB, set mitigation options, submit, read results and usage | `build_pub`, `_estimator_options`, `run_campaign`, `_usage_seconds` |
| `src/qml_colon/quantum/provenance.py` | weights always travel with the circuit they were trained on | `load_model_for_weights` |
| `src/qml_colon/hardware/round2_campaign.py` | the round-2 driver: accounts, live ceiling, qubit pinning, paired controls | `run_arm`, `ledger_path`, `paired_layout` |
| `src/qml_colon/analysis/round2_hardware.py` | hardware against the simulator; mitigation against its control | `signal_retention`, `deviation_summary`, `mitigation_summary` |
| `src/qml_colon/analysis/hardware_analysis.py` | the paired group bootstrap used for every accuracy comparison | `paired_group_test` |
| `scripts/r2_layout_control.py` | the two exploratory controls (same qubits; qubits or day) | `retention`, `verdict` |
| `src/qml_colon/quantum/coverage.py` | the readout light cone: which inputs, weights and gates can affect ⟨Z⟩ | `analyse` |

Results land in `artifacts/round2/hardware/` (not in git): one `campaign_*.json`
per run, `control_*`/`diagnostic_*` for controls, one `cost_ledger*.json` per
account, and `hardware_analysis.json`.

---

## 16.3 The code, step by step

### 16.3.1 Credentials: which account pays

Keys never live in tracked files. A teammate's own account is a named profile, and
asking for a profile that does not exist is an error, so a run can never silently
charge the wrong account. Every key in the file is registered for redaction, not
only the one in use.

""")
w(snippet("src/qml_colon/credentials.py", "_read_local_section"))
w(snippet("src/qml_colon/credentials.py", "load_credentials"))

w(r"""
### 16.3.2 Connecting to IBM and choosing the device

`_service` opens the IBM Quantum session for the chosen account. `resolve_backend`
either validates a pinned device name (all round-2 mitigated runs used
`ibm_kingston`) or picks the least busy device that passes the filters.

""")
w(snippet("src/qml_colon/hardware/backends.py", "_service"))
w(snippet("src/qml_colon/hardware/backends.py", "resolve_backend"))

w(r"""
### 16.3.3 The frozen evaluation subset

Hardware time is scarce, so each run scores 100 test images, 50 per class, drawn
once with a fixed seed and then frozen. LC25000 reuses round 1's subset, so the
rounds compare on the same images.

""")
w(snippet("src/qml_colon/hardware/subset.py", "draw_subset"))

w(r"""
### 16.3.4 The analysis plan, declared first

The plan (arms, metric, hypotheses) is saved before the first job and can never be
overwritten. The analysis refuses to run if the plan does not predate the earliest
job's completion.

""")
w(snippet("src/qml_colon/hardware/plan.py", "AnalysisPlan.save"))
w(snippet("src/qml_colon/hardware/plan.py", "require_predates"))

w(r"""
### 16.3.5 Transpiling, and pinning the qubits

The circuit is compiled to the device's native gates and connectivity. Without
`initial_layout` the transpiler chooses physical qubits from that day's
calibration. That choice turned out to matter more than error mitigation (16.5),
so controls pin the qubits.

""")
w(snippet("src/qml_colon/quantum/transpile.py", "transpile_conventional"))

w(r"""
### 16.3.6 The cost model and the budget gate

The estimate is calibrated from round 1's measured usage, with a 1.3 safety factor
applied once. Version 1 applied it twice to mitigated runs, so it could never pass
one on a 600 s account. The gate refuses any run whose estimate would take the
account past its ceiling.

""")
w(snippet("src/qml_colon/hardware/cost.py", lines=cost_consts))
w(snippet("src/qml_colon/hardware/cost.py", "estimate"))
w(snippet("src/qml_colon/hardware/cost.py", "CostLedger.check"))

w(r"""
### 16.3.7 Building the job and choosing the mitigation

One PUB (primitive unified bloc) carries all 100 samples: each row is the 8 input
angles followed by the 32 trained weights, so a single job evaluates the whole
subset. The observable `Z₇` is re-mapped onto whichever physical qubit the
transpiler placed virtual qubit 7 on. Resilience 2 switches on zero-noise
extrapolation, readout mitigation (TREX) and gate and measurement twirling.

""")
w(snippet(H + "execution.py", "build_pub"))
w(snippet(H + "execution.py", "_estimator_options"))

w(r"""
### 16.3.8 Submitting and recording

`run_campaign` checks the budget, submits through `EstimatorV2`, waits, and keeps
three things: the 100 expectation values, the job id, and the QPU seconds IBM
charged. With `submit=False` it does everything except the submission.

""")
w(snippet(H + "execution.py", "run_campaign"))
w(snippet(H + "execution.py", "_usage_seconds"))

w(r"""
### 16.3.9 The round-2 driver: one run, end to end

`run_arm` ties it together. Its key lines:
- it loads the weights **with their config sidecar**, so the circuit is the one
  that was trained;
- it opens the session for the **chosen account**;
- it pins the device and, if asked, the qubits, and checks the placement;
- it sets the ceiling from the account's **live** allowance:
  `ceiling = consumed + max(0, remaining − 15 s)`;
- it records the account and qubits on the run, and keeps dry runs and paired
  controls under names that can never overwrite a real run.

""")
w(snippet(H + "round2_campaign.py", "run_arm"))
w(snippet(H + "round2_campaign.py", "ledger_path"))
w(snippet(H + "round2_campaign.py", "paired_layout"))

w(r"""
### 16.3.10 Weights carry their circuit

Every weights file has a `.config.json` sidecar naming its circuit (readout qubit,
reps, encoding). Evaluators build the circuit from it, never from defaults, so
round-1 weights can never be scored on the round-2 circuit by accident.

""")
w(snippet("src/qml_colon/quantum/provenance.py", "load_model_for_weights"))

w(r"""
### 16.3.11 Comparing hardware with the simulator

For each run, the analysis recomputes the ideal (noise-free) values for the same
100 images and compares. Signal retention is the scale of hardware on ideal; the
fitted offset catches a shift; flips up and down count decisions that crossed the
threshold. Mitigation is compared with an unmitigated run on the same images.

""")
w(snippet("src/qml_colon/analysis/round2_hardware.py", "signal_retention"))
w(snippet("src/qml_colon/analysis/round2_hardware.py", "deviation_summary"))
w(snippet("src/qml_colon/analysis/round2_hardware.py", "mitigation_summary"))
w(snippet("src/qml_colon/analysis/hardware_analysis.py", "paired_group_test"))

w(r"""
### 16.3.12 The two controls, with rules fixed before they ran

""")
w(snippet("scripts/r2_layout_control.py", "retention"))
w(snippet("scripts/r2_layout_control.py", "verdict"))

w(r"""
### 16.3.13 The light-cone analysis (why round 2 reads qubit 7)

It perturbs each input, each weight and each CX gate under random draws and
records which ones move ⟨Z⟩. Structural zeros hold for every setting, so a
dependence missed by every draw has probability zero. It reads no data, and
training refuses a readout that cannot see every input.

""")
w(snippet("src/qml_colon/quantum/coverage.py", "analyse"))

# ------------------------------------------------------------------- formulas
w(r"""
---

## 16.4 The formulas

Symbols: $x \in [0,\pi]^8$ is one image's 8 features; $\theta \in \mathbb{R}^{32}$
the trained weights; $f(x;\theta) \in [-1,1]$ the model's output; $t$ the decision
threshold; $S$ the shot count; $N$ the number of images.

### A. Features (`features/reduce.py`)

PCA to 8 components and min–max scaling to $[0,\pi]$, both **fitted on training
rows only**:

$$z = W_8^{\top}(h - \mu_{\text{train}}), \qquad
x_j = \pi \,\frac{z_j - \min_{\text{train}} z_j}{\max_{\text{train}} z_j - \min_{\text{train}} z_j},
\quad x_j \text{ clipped to } [0,\pi]$$

where $h$ is the 512-d ResNet18 feature vector. Why $[0,\pi]$: one encoded qubit
gives $\langle Z\rangle = \cos x_j$, which is one-to-one on $[0,\pi]$. Past $\pi$,
two different features would give the same angle.

### B. The circuit (`quantum/model.py`)

$$R_Y(\alpha) = \begin{pmatrix}\cos\frac{\alpha}{2} & -\sin\frac{\alpha}{2}\\[2pt]
\sin\frac{\alpha}{2} & \cos\frac{\alpha}{2}\end{pmatrix}, \qquad
|\psi(x)\rangle = \bigotimes_{j=0}^{7} R_Y(x_j)\,|0\rangle$$

RealAmplitudes with $r$ repetitions on $n$ qubits (linear entanglement) is
$r$ times [a layer of $R_Y(\theta)$, then the CX ladder
$\mathrm{CX}_{0,1}\mathrm{CX}_{1,2}\cdots\mathrm{CX}_{6,7}$], then one more
$R_Y(\theta)$ layer:

$$\#\theta = n(r+1) = 8\cdot 4 = 32, \qquad \#\mathrm{CX} = (n-1)\,r = 7\cdot 3 = 21$$

(round 1: $r=2$, so 24 weights and 14 CX). The output and the decision:

$$f(x;\theta) = \langle\psi(x)|\,U(\theta)^{\dagger}\,Z_7\,U(\theta)\,|\psi(x)\rangle,
\qquad \hat y = \mathbb{1}\left[f(x;\theta) > t\right]$$

$t = 0$ was declared in advance; the calibrated threshold (section I) is reported
alongside.

### C. Training (`training/loop.py`)

Labels map to the observable's range, $y = 2\,\text{label} - 1 \in \{-1,+1\}$, and the
loss is mean squared error (optionally class-weighted):

$$L(\theta) = \frac{1}{B}\sum_{i=1}^{B} w_{c_i}\,\big(f(x_i;\theta) - y_i\big)^2,
\qquad w_c = \frac{N/(2N_c)}{\operatorname{mean}_c\,[N/(2N_c)]}$$

Why the weights exist: with $\pm1$ targets, the best *constant* prediction under
unweighted MSE is

$$c^{*} = \arg\min_c\; p(c-1)^2 + (1-p)(c+1)^2 = 2p - 1$$

where $p$ is the share of class $+1$. On NCT-CRC, $p = 0.625$ gives $c^{*} = +0.25$,
not 0. Gradients are exact **parameter-shift** derivatives (the qiskit default):

$$\frac{\partial f}{\partial \theta_k} = \tfrac12\Big[f(\theta_k + \tfrac{\pi}{2}) - f(\theta_k - \tfrac{\pi}{2})\Big]$$

Optimiser: Adam, learning rate 0.2, 20 epochs. The epoch kept is the best on
validation ROC-AUC in round 2 (round 1 used validation accuracy).

### D. The readout light cone (`quantum/coverage.py`)

Work backwards from the measurement (the Heisenberg picture):
$O = U^{\dagger} Z_7\, U$. A CX moves Pauli operators like this:

$$\mathrm{CX}\,(Z_t)\,\mathrm{CX} = Z_c Z_t, \qquad \mathrm{CX}\,(X_c)\,\mathrm{CX} = X_c X_t,
\qquad \mathrm{CX}\,(Z_c)\,\mathrm{CX} = Z_c, \qquad \mathrm{CX}\,(X_t)\,\mathrm{CX} = X_t$$

So $Z$ spreads from target to control, and $X$ from control to target.
- **$Z_7$**: qubit 7 is the *last target* of the ladder. Undoing the ladder from its
  last gate, $Z_7 \to Z_6 Z_7 \to Z_5 Z_6 Z_7 \to \cdots \to Z_0 Z_1 \cdots Z_7$, so it reaches every qubit
  within one layer.
- **$Z_0$**: qubit 0 is only ever a control. It spreads only through the $X$ part
  the rotations create, by one qubit per layer, so two layers reach qubits 0–2.

| readout | inputs it can see | live weights | live CX |
|---|---|---|---|
| round 1, $Z_0$, $r=2$ | 3 of 8 (PCA 1–3) | 6 of 24 | 3 of 14 |
| round 2, $Z_7$, $r=3$ | 8 of 8 | 25 of 32 | 21 of 21 |

(The 7 dead weights in round 2 are final rotations on qubits 0–6, after the last
CX, too late to reach qubit 7.)

### E. Measurement and shot noise (`analysis/shot_noise.py`)

Each shot returns $\pm1$, so with $S$ shots the estimate of $f$ has standard error

$$\sigma = \sqrt{\frac{1 - f^{2}}{S}} \;\le\; \frac{1}{\sqrt S} = \frac{1}{\sqrt{4096}} = 0.0156$$

The code uses the worst case $1/\sqrt S$. The decision margin of one sample is
$m = |f - t|$; a sample is "at risk" if $m < 2\sigma$. In round 1 the median margin
was 0.4521, about 29 times $\sigma$.

### F. Hardware cost and budget (`hardware/cost.py`, `hardware/round2_campaign.py`)

$$\widehat{T} = N \cdot S \cdot m_\rho \cdot c \cdot k + T_0, \qquad
c = 2.71\times10^{-4}\ \text{s/shot},\; k = 1.3,\; T_0 = 2\ \text{s},\;
m_0 = 1,\; m_2 = 3.22$$

| run | estimate $\widehat T$ | measured |
|---|---|---|
| resilience 0: $100\cdot4096\cdot1\cdot c\cdot k + 2$ | 146.3 s | 110 s |
| resilience 2: $100\cdot4096\cdot3.22\cdot c\cdot k + 2$ | 466.7 s | 356–357 s |

Gate and ceiling, per account:

$$\text{submit only if}\quad T_{\text{used}} + \widehat T \le C, \qquad
C = T_{\text{used}} + \max\!\big(0,\; R_{\text{live}} - 15\ \text{s}\big)$$

where $R_{\text{live}}$ is what IBM reports as remaining. The Open Plan gives each
account 600 s per **rolling 28 days**.

### G. Error mitigation (IBM resilience level 2)

**Zero-noise extrapolation.** Run the circuit at amplified noise levels
$\lambda \in \{1, 3, 5\}$ (repeating gates as $G\,G^{\dagger}G$ leaves the operation
unchanged but triples its noise), fit a decaying curve to $f(\lambda)$, and read it
at $\lambda = 0$. A linear fit through $\lambda = 1, 3$ gives the intuition:

$$f(0) \approx \frac{3 f(1) - f(3)}{2}$$

IBM tried exponential then linear models and chose exponential for every sample.
Measured on LC25000, as signal kept: 0.467 at $\lambda=1$, 0.408 at 3, 0.365 at 5,
extrapolated to 0.496. **Twirling** randomises Pauli frames around gates, so
coherent errors average into random ones that extrapolation can handle. **TREX**
corrects readout errors.

### H. Hardware against the simulator (`analysis/round2_hardware.py`)

With $g_i$ the ideal value and $h_i$ the hardware value for image $i$:

$$\text{signal kept } s = \frac{\sum_i h_i g_i}{\sum_i g_i^{2}}, \qquad
h_i \approx a\,g_i + b \;\;(\text{fitted slope } a,\ \text{offset } b)$$

$$D = \frac1N\sum_i |h_i - g_i|, \qquad
\text{disagreements} = \sum_i \mathbb{1}\big[(h_i > t) \ne (g_i > t)\big]$$

- **Flips up**: $g_i \le t < h_i$. **Flips down**: $h_i \le t < g_i$. An offset
  $b$ moves flips one way only.
- **Mitigation, on the same images:** reduction $= D_{\text{res}0} - D_{\text{res}2}$,
  relative $= \text{reduction}/D_{\text{res}0}$.

### I. Statistics (`analysis/metrics.py`, `analysis/nct_evaluate.py`, `analysis/hardware_analysis.py`)

$$\text{balanced accuracy} = \tfrac12\left(\frac{TP}{TP+FN} + \frac{TN}{TN+FP}\right),
\qquad \text{ROC-AUC} = P\big(f(x^{+}) > f(x^{-})\big)$$

(AUC 0.5 is chance; it needs no threshold.)

**Group bootstrap** (all intervals): LC25000's 10,000 images come from 506
source tiles, so images are not independent. Each of $B = 2000$ replicates draws
the $G$ groups with replacement and pools their images. The 95% interval is the
2.5% and 97.5% quantiles; on NCT-CRC each image is its own group.

**Paired test** between two runs on the same images. With
$\Delta = \text{acc}_B - \text{acc}_A$ and $\Delta^{*}$ its bootstrap replicates
(same groups for both runs):

$$p = \min\!\Big(1,\; 2\,P^{*}\big(\Delta^{*} \le 0\big)\Big)\ \ \text{if}\ \Delta \ge 0
\quad(\text{else } \Delta^{*} \ge 0)$$

A result is called conclusive only if $p < 0.05$ **and** the interval excludes 0.

**Below chance:** $P(\text{AUC} < 0.5)$ is the share of bootstrap replicates with
AUC below 0.5. Round 1's class-weighted arm scored 1.000, meaning its ranking was
inverted.

**Calibrated threshold:** the $t$ that maximises balanced accuracy **on
validation**, searched over midpoints of 512 score quantiles. NCT-CRC:
$t^{*} = -0.0856$.

**Covariate shift:** $\delta_j = (\bar z^{\text{test}}_j - \bar z^{\text{train}}_j)/\operatorname{sd}^{\text{train}}_j$
per PCA component. The largest shift the round-1 circuit could see was 0.53 SD.

### J. Selection, fixed before results (`round2.py`)

$$\text{chosen} = \arg\min_{\{c\,:\,\text{AUC}_{\text{val}}(c)\,\ge\,\max - 0.005\}}
\big(\#\mathrm{CX},\ \#\theta,\ \text{encoding reps}\big)$$

That is, the highest validation AUC, with anything within 0.005 counted as a tie,
and ties going to the cheapest circuit. Both datasets independently chose
RY ×1, RealAmplitudes ×3, readout $Z_7$.

---

## 16.5 The numbers to quote

**Round 1** (`ibm_marrakesh`, 17 Aug, LC25000, readout $Z_0$): resilience 0 matched
the simulator on all 100 images (0 disagreements, deviation 0.0282, correlation
0.9992), using 111 QPU-seconds. Resilience 2 lowered the deviation by 35%
(0.0182), with no accuracy change (0.98 → 0.97, inconclusive), using 357 s.

**Round 2** (`ibm_kingston`, readout $Z_7$, 100 images, 4,096 shots), in the order
the runs happened:

| run | qubits | account | QPU s | signal kept | deviation | disagreements | accuracy |
|---|---|---|---|---|---|---|---|
| LC25000, res 0, 7 Oct | 55–94 | primary | 110 | 0.850 | 0.0644 | 2 | 0.91 |
| NCT-CRC, res 0, 7 Oct | 55–94 | primary | 110 | 0.851 | 0.0414 | 1 | 0.78 |
| LC25000, res 2, 8 Oct | 0–23 | teammate | 356 | 0.496 | 0.2122 | 2 | 0.93 |
| LC25000, res 0, same-qubit control | 0–23 | teammate | 110 | 0.435 | 0.2382 | 3 | 0.94 |
| LC25000, res 0, qubits-or-day check | 55–94 | primary | 110 | 0.859 | 0.0604 | 0 | 0.91 |
| NCT-CRC, res 2, 8 Oct | 0–23 | teammate 2 | 356 | 0.463 | 0.1420 | 10 | 0.89 |
| NCT-CRC, res 0, paired control | 0–23 | teammate 3 | 110 | 0.423 | 0.1526 | 12 | 0.91 |

Simulator accuracy on these subsets: LC25000 0.91, NCT-CRC 0.79.

**Three sentences:**
- The same circuit, on one device on one day, kept 0.859 of its signal on one chain
  of qubits and 0.435 on another. Placement mattered more than mitigation.
- On the same qubits, mitigation lowered the deviation by 11% (LC25000) and 7%
  (NCT-CRC), with no detectable change in accuracy.
- Hardware accuracy above the simulator's (0.89–0.91 against 0.79) is an artefact.
  On poorer qubits the outputs shift up by about 0.06, which happens to correct a
  miscalibrated zero threshold. At the calibrated threshold it disappears
  (simulator 0.89, paired control 0.86).

---

## 16.6 Commands

```powershell
# which accounts are configured (names only)
.venv\Scripts\python.exe -c "from qml_colon.credentials import available_profiles; print(available_profiles())"

# dry run (spends nothing), then the real run, on a chosen account and device
.venv\Scripts\python.exe -m qml_colon.hardware.round2_campaign --dataset nct-crc --arm mitigated --account teammate2 --backend ibm_kingston
.venv\Scripts\python.exe -m qml_colon.hardware.round2_campaign --dataset nct-crc --arm mitigated --account teammate2 --backend ibm_kingston --submit

# its paired control: no mitigation, the same physical qubits, the same day
.venv\Scripts\python.exe -m qml_colon.hardware.round2_campaign --dataset nct-crc --arm unmitigated --as-control --account teammate3 --backend ibm_kingston --submit

# analysis and figures, from recorded results only
.venv\Scripts\python.exe -m qml_colon.analysis.round2_hardware
.venv\Scripts\python.exe -m qml_colon.analysis.figures
```

---

## 16.7 Questions your mentor may ask, and where the answer is

| question | answer in |
|---|---|
| How does one image become one hardware number? | 16.1; formulas A, B; `build_pub` |
| Why 100 images and 4,096 shots? | cost (F) and shot noise (E): $\sigma = 0.0156$ against a median margin of 0.45 |
| How do you stop overspending? | `estimate`, `CostLedger.check`, live ceiling (F) |
| Why read qubit 7 and not qubit 0? | light cone (D), `coverage.analyse`, figure `light_cone.png` |
| What does error mitigation actually do here? | G; it cut the deviation by 7–11% on the same qubits |
| Why does hardware sometimes beat the simulator? | H (offset and flips up); 16.5, third sentence |
| How do you know it was the qubits and not the day? | the qubits-or-day check: 0.859 against 0.435 on the same day |
| Are the intervals trustworthy with augmented images? | group bootstrap (I) |
| Did you tune on the test set? | selection rule (J); the test split was evaluated once (`round2.evaluate`) |
| Several IBM accounts? | each is a team member's own; one ledger per account (`ledger_path`) |

---

**Previous:** `15-external-validation.md` · **Start:** `00-START-HERE.md`
""")

out = ROOT / "docs" / "study" / "16-hardware-code-and-formulas.md"
out.write_text("".join(doc), encoding="utf-8")
print(out, sum(1 for _ in out.open(encoding="utf-8")), "lines")
