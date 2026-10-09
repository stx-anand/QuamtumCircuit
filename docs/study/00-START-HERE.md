# Study Guide — Hybrid Quantum ML for Colon Histopathology

Sixteen documents covering every part of this project: what was built, how it
works, why each choice was made, and what was found. Written for study and
defence, not as marketing.

**Every number in these documents comes from a recorded artifact or from source
code read directly.** Where something is uncertain or unverified, it says so.

---

## Read in this order

| # | File | What it covers |
|---|---|---|
| 01 | `01-problem-and-dataset.md` | The classification task, LC25000, what the images are |
| 02 | `02-data-leakage-and-splitting.md` | The core methodological problem and the fix |
| 03 | `03-classical-feature-pipeline.md` | ResNet18 → PCA → `[0, π]` scaling |
| 04 | `04-quantum-circuit.md` | **The circuit, gate by gate.** The most important file |
| 05 | `05-training.md` | How the quantum weights are trained |
| 06 | `06-simulation-performance.md` | Simulators, estimators, timing, why not GPU |
| 07 | `07-transpilation-and-hardware.md` | Running on a real IBM quantum computer |
| 08 | `08-statistics.md` | Why the error bars are wide and the results "inconclusive" |
| 09 | `09-results.md` | Every measured result in one place |
| 10 | `10-design-decisions.md` | D1–D11 with alternatives considered |
| 11 | `11-findings-and-bugs.md` | Every real defect found, including the external-validation sprint, and what they teach |
| 12 | `12-code-map.md` | File-by-file walkthrough of the codebase |
| 13 | `13-glossary.md` | Quantum and ML terms used here |
| 14 | `14-viva-questions.md` | Likely examiner questions with answers |
| 15 | `15-external-validation.md` | **The NCT-CRC external validation arm** and its go/no-go gate |
| 16 | `16-hardware-code-and-formulas.md` | **Hardware code walkthrough and every formula**, for explaining the project to a mentor |

If you only have an hour: read **04** (the circuit), **02** (the leakage fix),
and **09** (the results). Those three carry the project. Add **15** if the
examiner is likely to ask whether the result generalises beyond one dataset.

---

## The project in one paragraph

We classify colon tissue images as cancerous (adenocarcinoma) or benign using a
hybrid model: a frozen classical neural network compresses each image to 8
numbers, and an 8-qubit variational quantum circuit classifies those 8 numbers.
The quantum circuit was trained on a simulator and then executed on a real IBM
quantum processor. On 100 held-out images the quantum hardware reproduced the
simulator **exactly** — zero disagreements. Classical baselines on the same 8
features are equally accurate, so we claim no quantum advantage. The project's
other contribution is methodological: LC25000 leaks badly under the standard
random train/test split, and we show how to split it correctly.

Then we tested the whole pipeline on a **different hospital's patients**
(NCT-CRC, patient-disjoint by publication). The classical baselines held at
0.9379 balanced accuracy; **the quantum circuit fell to chance** (ROC-AUC 0.5039).

Tracing why found the project's most important result: the circuit's readout
(`Z` on qubit 0) has a **light cone of three qubits**, so the classifier only ever
used 3 of its 8 inputs. That was enough on LC25000 and not on the new cohort —
even a plain linear model on those three components fails there. We moved the
readout to qubit 7, whose light cone covers all eight, wrote the selection rules
down before running anything, and re-ran both datasets. **The corrected circuit
transfers: test ROC-AUC 0.968** on the external cohort, close to but still below
the classical 0.982. See `04` §4.5a and `15`.

## The headline numbers

| quantity | value |
|---|---|
| Qubits | 8 |
| Trainable quantum parameters | 24 — of which **6** can affect the round-1 output |
| Two-qubit gates in the final circuit | 14 — of which **3** can affect the round-1 output |
| PCA components the round-1 readout can see | **3 of 8** (light cone of Z on qubit 0; see `04` §4.5a) |
| Circuit depth | 13 |
| Validation accuracy (ideal simulator) | 0.9560 |
| Hardware accuracy, unmitigated (100 samples) | 0.9800 |
| Ideal accuracy on those same 100 samples | 0.9800 |
| Prediction disagreements, hardware vs ideal | **0 / 100** |
| Best classical baseline (SVM, full test split) | 0.9790 |
| QPU time consumed | 468 s of a 600 s monthly budget |
| **External cohort (NCT-CRC), 1,974 images** | |
| Best classical: balanced accuracy / ROC-AUC | **0.9379** / 0.9815 |
| Quantum round 1 (Z on q0, sees 3 inputs), ROC-AUC | 0.5039 — chance (weighted arm 0.4501, inverted) |
| **Quantum round 2 (Z on q7, sees all 8), ROC-AUC** | **0.9680**, 95% CI [0.9598, 0.9746] |
| Quantum round 2, balanced accuracy (validation-calibrated threshold) | 0.8774 |
| Round 2 on hardware (`ibm_kingston`), accuracy ideal → hardware | 0.79 → 0.78 (NCT-CRC), 0.91 → 0.91 (LC25000) |
| Same circuit, same device, same day, different physical qubits: signal kept | 0.859 vs **0.435**: placement mattered more than error mitigation |
| Error mitigation on the same qubits: deviation reduced by | 11% (LC25000), 7% (NCT-CRC); no detectable accuracy change |

## What we claim, and what we do not

**We claim:** an 8-qubit hybrid classifier executes on current IBM Heron
hardware with no measurable degradation from ideal simulation, on a real medical
imaging task, under a leakage-controlled protocol; that its original readout
could see only 3 of its 8 inputs, which is why it failed on an independent patient
cohort; and that with the readout corrected **it transfers to that cohort** (test
AUC 0.968), still below its classical controls.

**We do not claim:** quantum advantage, speedup, or better accuracy than
classical methods. The quantum and classical numbers are measured on different
sample sets, their confidence intervals overlap heavily, and the study is not
statistically powered to rank them. Externally the corrected circuit is below
the classical models, outside the intervals. And we do not claim the round-2
configuration is optimal: only what the pre-declared search could find.

That restraint is deliberate and defensible. See `08-statistics.md` for why, and
`14-viva-questions.md` for how to answer an examiner who pushes on it.

---

## How to verify anything in these documents

```powershell
# Regenerate every figure and table, validate provenance, trace every claim
.venv\Scripts\python.exe -m qml_colon.reproduce --all

# Run the full test suite, lint, secret scan and dependency check
.venv\Scripts\python.exe check.py
```

Recorded evidence lives in `artifacts/`, with `artifacts/manifest/manifest.json`
holding a content hash and upstream links for every file. The development
history, including every decision and failure as it happened, is in
`docs/logs.md`.
