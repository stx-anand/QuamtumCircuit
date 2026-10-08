# Figure Guide — presentation notes

One section per figure: what is plotted, the numbers, the single takeaway, and
the questions most likely to come back at you.

Suggested order is the order below — it follows the story: *we made the circuit
runnable → we trained it → we checked it would survive real measurement → we ran
it on hardware → here is what it cost → and here is what happened when we tested
it on patients from a different hospital.*

Figures 1–6 are the internal LC25000 study. **Figure 7 is the external
validation**, and it is the one that changes what the project can claim.

**Figures 9–15 are the overview set for slides**: the pipeline, the circuit, why
round 1 failed, the results, training, hardware, and the whole project in five
steps. Every one regenerates from recorded results, and the circuit pictures are
read from the circuit itself, not drawn by hand.

---

## 1. `circuit_cost.png` — why the experiment was possible at all

**Plotted.** Blue bars (left axis) = transpiled two-qubit gates for three circuit
configurations. Red line (right axis) = implied circuit fidelity at a 0.3%
two-qubit error rate.

| configuration | transpiled 2-qubit gates | implied fidelity |
|---|---|---|
| ZZ feature map + all-to-all entanglement (original plan) | 394 | 0.306 |
| linear entanglement | 42 | 0.881 |
| angle encoding, 1 repetition | **14** | **0.959** |

**Takeaway.** Three design corrections cut circuit cost 28x. The original
configuration would have run at roughly 31% fidelity — the hardware arm would
have returned noise. This figure explains why the later hardware agreement was
achievable at all.

**Why fidelity falls so fast.** Each two-qubit gate multiplies the error: with
error rate p and N gates, fidelity is about (1 − p)^N. At p = 0.003,
0.997^394 ≈ 0.31 while 0.997^14 ≈ 0.96. Two-qubit gates dominate error on
superconducting hardware, so gate count is the quantity that matters.

**Likely questions**

- *Why did all-to-all entanglement cost so much?* IBM's Heron is a heavy-hex
  lattice where each qubit has at most 3 neighbours. All-to-all on 8 qubits needs
  28 qubit pairs, so the compiler inserts SWAP chains to bring distant qubits
  together. Measured on the real device, routing inflated 168 gates to 394 — a
  2.35x penalty on top of the structural cost.
- *Is 0.3% a realistic error rate?* Yes, and our device was better: measured mean
  two-qubit error was 0.00192, giving about 0.973 fidelity at 14 gates.
- *Is this just hyperparameter tuning?* No. Each step was a structural fix:
  matching topology to hardware, fixing the encoding, and removing an encoding
  layer the sweep showed was not helping.

---

## 2. `training_curve.png` — the model learns

**Plotted.** Left: training loss (MSE) per epoch. Right: training and validation
accuracy per epoch, with a dashed line marking the epoch whose weights were kept.

**Numbers.** 20 epochs. Loss 0.5170 → 0.4456. Validation accuracy ranges
0.8043–0.9560, best **0.9560 at epoch 13**.

**Takeaway.** Loss descends and validation accuracy reaches the mid-90s. This is
the "after" picture — the earlier configuration was flat at loss ≈ 1.0 and 0.5716
accuracy, which is chance.

**Why epoch 13, not epoch 19?** Weights are promoted from the best *validation*
epoch, not the final one. Taking the last epoch would let a late overfitting
spike silently become the deployed model.

**Likely questions**

- *Why is the validation curve jagged?* Each epoch draws a fresh random subsample
  of 2,000 training samples, and validation covers 1,410 images from only 75
  prototype groups. Small effective sample size makes the curve noisy. This is
  honest variance, not instability.
- *Why does loss plateau near 0.44 rather than reaching zero?* The output is a
  bounded expectation value in [−1, 1] and the targets are ±1. A confident but
  unsaturated prediction of ±0.7 still contributes loss. Accuracy is the metric
  that matters; loss is the training signal.
- *Only 20 epochs?* Runtime is about 50 minutes, because parameter-shift
  gradients need 48 circuit evaluations per sample. The curve is flat by epoch 13.

---

## 3. `shot_noise.png` — will the result survive real measurement?

**Plotted.** Left: accuracy versus shot count (log₂ x-axis), error bars over 8
repeats, dashed line at the exact statevector accuracy. Right: shot noise
σ = 1/√shots (orange) against the median decision margin (green), both log-scaled.

| shots | σ | accuracy | drop vs exact |
|---|---|---|---|
| 256 | 0.0625 | 0.9394 | +0.0081 |
| 1,024 | 0.0313 | 0.9434 | +0.0041 |
| **4,096** | 0.0156 | 0.9469 | **+0.0006** |
| 16,384 | 0.0078 | 0.9463 | +0.0013 |

Exact statevector accuracy: 0.9475. Median decision margin: **0.4521**.

**Takeaway.** The right panel is the important one: the green line sits far above
the orange one. The median margin (0.4521) is about **29x** the shot noise at
4,096 shots, so sampling barely perturbs the decision.

**Why this figure exists.** A simulator computes expectation values exactly; real
hardware *estimates* them from finitely many measurements. If the model's outputs
clustered near the decision threshold, sampling alone would randomise predictions
— and you would discover that only after spending your QPU budget. This check
costs nothing and runs before any hardware job.

**Likely questions**

- *Why does 16,384 shots look slightly worse than 4,096?* It does not, really:
  0.9463 versus 0.9469 is well inside the error bars. Both are indistinguishable
  from exact.
- *Why not use fewer shots and save budget?* We considered it — 1,024 shots costs
  only 0.0041 accuracy. We stayed at 4,096 because the pre-submission cost
  estimate said the campaign was affordable. See figure 6: that estimate was
  wrong, which makes fewer shots a live option for any repeat run.

---

## 4. `ideal_vs_hardware.png` — the headline result

**Plotted.** Left: scatter of hardware expectation value (y) against ideal
simulator expectation value (x) for each of 100 samples; the dashed diagonal is
exact agreement. Right: histogram of (hardware − ideal) deviations.

| arm | mean abs deviation | correlation with ideal | prediction disagreements |
|---|---|---|---|
| unmitigated | 0.0282 | 0.9992 | **0 / 100** |
| mitigated | 0.0182 | 0.9991 | 1 / 100 |

**Takeaway.** The points sit essentially on the diagonal. Real quantum hardware
reproduced the ideal simulator with **zero classification disagreements across
all 100 samples**.

**The subtle part — present this carefully.** Error mitigation *improved* the
expectation values: mean deviation fell 0.0282 → 0.0182, a 35% improvement,
visible as a narrower histogram. But it *lost* one classification, because one
sample sat near the threshold and moved across it. Mitigation did exactly what it
is designed to do and still did not help accuracy — because the unmitigated arm
was already perfect, so there was no error left to recover and mitigation could
only add variance.

**Likely questions**

- *Isn't zero disagreements suspiciously good?* It follows from figures 1 and 3:
  14 two-qubit gates at 0.00192 error gives about 97% circuit fidelity, and the
  decision margin is roughly 29x the noise. The result is what the two preceding
  checks predicted.
- *Does this show quantum computers are ready for medical imaging?* No. It shows
  that *this* small circuit runs faithfully. It says nothing about larger models,
  and the classical baselines are equally accurate.
- *So when is mitigation worth it?* When the unmitigated arm is measurably
  degraded. Here it cost 3.22x the QPU time for no measurable return.

---

## 5. `accuracy_intervals.png` — why we claim nothing

**Plotted.** Accuracy per arm with 95% confidence intervals, bootstrapped over
**56 prototype groups**, not over 100 images.

| arm | accuracy | 95% CI |
|---|---|---|
| ideal | 0.9800 | [0.9485, 1.0000] |
| unmitigated | 0.9800 | [0.9485, 1.0000] |
| mitigated | 0.9700 | [0.9333, 1.0000] |

**Takeaway.** The intervals overlap almost completely. All three arm comparisons
are **statistically inconclusive** (p = 1.0000, 0.7275, 0.7275). We report no
difference in any direction.

**This is the methodological heart of the project.** LC25000's 10,000 colon
images come from only 500 source tissue tiles, each rotated and flipped about 20
times. Twenty rotations of one tile are **not** twenty independent observations.
Bootstrapping over images would give intervals roughly √20 ≈ 4.5x narrower, and
the one-sample mitigation difference could then have been reported as a
"significant" regression. Resampling groups instead gives honest — wide —
intervals.

**Likely questions**

- *Wide error bars look like a weak result. Why present them?* Because the narrow
  version would be wrong. The width is a true statement about how much
  independent evidence 100 augmented images actually contain.
- *Why do intervals reach 1.0000?* With 56 groups and 98% accuracy, many
  bootstrap resamples contain no errors at all, so the upper bound saturates.
- *Could you narrow them?* Only with more independent tissue, not more
  augmentations of the same tissue. That is a dataset limitation, not an analysis
  choice.

---

## 6. `cost_audit.png` — the honest cost report

**Plotted.** Left: estimated (grey) versus actual (red) QPU seconds per arm, with
the ratio annotated. Right: predicted and actual totals against the 600-second
monthly ceiling (dashed).

| arm | estimated | actual | ratio |
|---|---|---|---|
| unmitigated | 5.3 s | 111 s | 20.9x |
| mitigated | 29.8 s | 357 s | 12.0x |
| **total** | **35.1 s** | **468 s** | **13.33x** |

One campaign consumed **78% of the monthly allocation** against a predicted 6%,
leaving 132 seconds.

**Takeaway.** Our own pre-submission cost model under-predicted actual QPU
consumption by 13.33x. We report it because a cost gate that under-predicts is
worse than no gate: it grants false confidence. The campaign stayed within budget
by margin, not because the guard worked.

**What was wrong.** Two components. Per-shot cost was modelled at 1.20e-05
seconds against a measured 2.71e-04. The resilience-level-2 multiplier was
modelled at 6.0, by multiplying 3 ZNE noise factors by 2 twirling variants; the
measured value is 3.22, meaning the provider shares work across variants. The
model is now recalibrated from measurement with a 1.3x safety factor, and
*refuses* the same campaign at 752 estimated seconds.

**Likely questions**

- *Why include a section about your own mistake?* The roadmap listed a "cloud
  execution cost audit" as a deliverable, and an audit that reports only the
  convenient numbers is not an audit. It is also the single most practically
  useful number for anyone planning a similar experiment on a free tier.
- *Why is the mitigated arm so much more expensive?* Zero-noise extrapolation
  runs the circuit at several amplified noise levels, and twirling adds circuit
  variants. Measured, that is 3.22x the unmitigated cost.
- *What would you do differently?* Calibrate the cost model on one small job
  before planning a full campaign — which is what the recalibrated model now
  encodes.

---

## 7. `transfer_auc.png` — round 1 fails, round 2 transfers

**What it shows.** One panel per dataset. Each arm is a *dumbbell*: hollow circle
at validation ROC-AUC, filled circle at test ROC-AUC, segment between them = the
generalisation gap. Black whiskers are 95% bootstrap intervals. Dotted red line:
chance.

**Read it in one sentence.** Every dumbbell is a dot — validation predicts test —
except the two round-1 quantum arms on NCT-CRC, whose readout saw 3 of 8 inputs;
the round-2 quantum arm sits with the classical ones.

| NCT-CRC arm | validation | test |
|---|---|---|
| quantum, round 1 | 0.7715 | 0.5039 |
| quantum, round 1, weighted | 0.7671 | 0.4501 (inverted) |
| **quantum, round 2** | **0.9654** | **0.9680** |
| logistic regression | 0.9789 | 0.9815 |

**What to say.**

> Our first circuit fell to chance on patients from a different hospital. The
> reason was not quantum: its readout's light cone covered three of its eight
> inputs. Moving the readout fixed it — round 2 sits with the classical models,
> just below them.

**If asked about the purple "inverted" label:** that arm's interval lies
entirely below 0.5. We first read that as a sign of a periodic readout reversing
under shift. A linear classifier on the same three inputs inverts too, so the
reversal belongs to those inputs, not to the circuit.

## 8. `coverage_dose_response.png` — the experiment that proves the cause

**What it shows.** The same circuit with the readout moved from qubit 0 to qubit
7, x-axis labelled with how many of the 8 inputs each readout can see (3 → 8).
Validation ROC-AUC from 3-epoch screens; blue LC25000, orange NCT-CRC (distinct
markers too); dashed lines are each dataset's classical ceiling.

**Read it in one sentence.** On NCT-CRC, letting the readout see more inputs
lifts validation AUC from 0.79 to 0.95; on LC25000, where three inputs were
already enough, it changes almost nothing.

**The honest detail.** Both curves dip at full coverage (qubits 5–7): a readout
that sees everything makes more of the circuit trainable, and in three epochs
that trains less readily. A deeper ansatz recovered it, and that is what was
selected.

**What to say.**

> This is the cause, measured: same circuit, readout moved one qubit at a time.
> The external dataset needed the inputs the original readout could not see.

## 9. `pipeline_overview.png` — from a tissue image to a prediction

**What it shows.** Five boxes: images → ResNet18 → PCA and scaling → the 8-qubit
circuit → the decision, with the split sizes (train / validation / test) of both
datasets. Underneath: which part is classical, which quantum, and where training
and testing happen.

**What to say.**

> A pretrained network turns each image into 512 numbers; we compress them to 8 and
> load one into each qubit. The circuit is trained in simulation and tested both in
> simulation and on IBM's hardware.

## 10. `circuit_diagram.png` — the circuit, gate by gate

**What it shows.** The round-2 circuit exactly as built.
- **Orange boxes** `RY(x)` load the 8 features, one per qubit.
- **Blue boxes** `RY(θ)` are the 32 angles training adjusts.
- **Black ● ⊕** are the 21 CX gates that entangle neighbours, in three staircases.
- **The violet meter** reads `⟨Z⟩` on qubit 7, a number between −1 and +1; above the
  threshold means tumour.

**What to say.**

> Data goes in on the left, three trainable layers mix it, and we read one number
> on the right. Training adjusts only the blue angles.

**If asked why qubit 7:** see figure 11; it is the qubit every input can reach.

## 11. `light_cone.png` — why round 1 failed, in one picture

**What it shows.** The same drawing twice. Coloured gates can change the answer;
grey ones cannot, whatever their values (computed by `quantum/coverage.py`).
- **Round 1** (readout on qubit 0): only 3 of 8 inputs, 6 of 24 angles and 3 of 14
  CX gates are coloured.
- **Round 2** (readout on qubit 7): all 8 inputs and all 21 CX gates are coloured.
  So are 25 of 32 angles; the 7 grey ones are final rotations after the last CX,
  too late to reach qubit 7.

**What to say.**

> In round 1, five of the eight features never reached the answer. That was
> enough on the first dataset and not on new patients. Moving the measurement to
> the end of the staircase lets every input through.

## 12. `results_overview.png` — the result in one chart

**What it shows.** Test ROC-AUC with 95% intervals, both datasets: quantum round 1
(violet), quantum round 2 (blue), logistic regression on the same features
(green). The dashed line is chance.

**Read it in one sentence.** On LC25000 all three are near 0.99. On new patients,
round 1 sits on chance (0.5039), round 2 jumps to 0.9680, and classical is still
ahead (0.9815).

## 13. `round2_training.png` — how the final models trained

**What it shows.** Validation AUC (left) and training loss (right) per epoch, epochs
counted from 0 as in the logs. Rings mark the epoch kept: 9 for LC25000 (0.9949),
16 for NCT-CRC (0.9654).

**The honest detail.** NCT-CRC's curve swings between 0.899 and 0.965. The learning
rate is high for this circuit. A lower rate was not tried, because it was not in
the declared search; the epoch kept was chosen on validation data only.

## 14. `hardware_qubits.png` — where the circuit lands

**What it shows.** Every round-2 hardware run, in the order they ran. Each dot is
the share of the ideal signal that reached the readout (1 = everything).
- **Colour** is the chain of physical qubits: blue 55–94, orange 0–23.
- **Shape** is the mitigation: circle none, diamond error mitigation (ZNE).

**Read it in one sentence.** Blue runs keep about 0.85 on both days, orange runs
about 0.43, and mitigation (diamonds) adds only a little. The qubits matter more
than the mitigation.

**What to say.**

> The compiler picks physical qubits from each day's calibration. The same
> circuit kept 86% of its signal on one chain and 43% on another, on the same day.
> Error mitigation on the same qubits recovered only 7–11% of the error.

**If asked "then why is accuracy sometimes higher on hardware?"** An output shift
on the poorer qubits happens to correct the model's miscalibrated zero threshold.
At the calibrated threshold the advantage disappears (manuscript §3.3b).

## 15. `project_story.png` — the whole project on one slide

Five cards, each with its headline number: works internally (0.9875) → fails on
new patients (0.5039) → cause found (3 of 8 inputs) → fixed under rules set first
(0.9680) → real hardware (signal kept on two qubit chains). The numbers are read
from the results, not typed in.

---

## If you only have three minutes

Show **figure 15** (the project in five steps), then **figure 11** (why round 1
failed: the light cone), **figure 12** (the fix transfers) and **figure 14**
(on hardware, the qubits mattered more than mitigation). That is the whole
argument: an external test exposed a defect no internal check caught, the fix was
measured under rules set first, and real hardware taught a lesson of its own.

For a more technical audience: figure 4 (round 1 ran faithfully on hardware),
figure 7 (validation against test for every arm), figure 8 (the dose-response that
proves the cause).

If the audience is engineering-minded rather than clinical, swap figure 5 for
**figure 1** — the 28-fold gate-count reduction that made hardware execution
possible at all.

## Two sentences worth having ready

> The interesting result is not that a quantum classifier reached 98% — a
> classical SVM on the same features reaches 97.9%. It is that the quantum model
> ran on real hardware with zero disagreements from ideal simulation, once we
> fixed three circuit design choices that cut the gate count 28-fold.

> We also found that the common tutorial pairing of a ZZ feature map with an
> expectation-value readout cannot learn at all, for a structural reason: the
> feature map produces a state whose Pauli-Z expectations are exactly zero.

> And the result we did not expect: our first circuit's readout could only see
> three of its eight inputs. It passed every internal check and failed on a new
> cohort; with the readout moved, it transfers at test AUC 0.97.

> On real hardware, where the circuit landed mattered more than error mitigation:
> the same circuit kept 86% of its signal on one set of qubits and 43% on another,
> on the same day.

---

## One trap to avoid on stage

Do not say the quantum model "beat" the classical baseline. The numbers are
0.9800 (quantum, 100-sample hardware subset) and 0.9790 (classical SVM, full
1,474-image test split). Different sample sets, overlapping intervals. If asked
directly, the correct answer is: *"They are not comparable, and the study is not
powered to rank them."*

**A second trap.** Do not present round 2 as a quantum success story. It is
still below the classical models (AUC 0.968 against 0.982), its configuration was
chosen from a small pre-declared search, and the test splits had been seen in
round 1. The defensible claim: *"a readout that could not see most of its inputs
caused the failure; fixing it, under rules fixed in advance, made the circuit
transfer — not win."*
