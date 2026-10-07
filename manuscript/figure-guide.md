# Figure Guide — presentation notes

One section per figure: what is plotted, the numbers, the single takeaway, and
the questions most likely to come back at you.

Suggested order is the order below — it follows the story: *we made the circuit
runnable → we trained it → we checked it would survive real measurement → we ran
it on hardware → here is what it cost → and here is what happened when we tested
it on patients from a different hospital.*

Figures 1–6 are the internal LC25000 study. **Figure 7 is the external
validation**, and it is the one that changes what the project can claim.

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

## 7. `transfer_auc.png` — the result that changes the conclusion

**What it shows.** Two panels, one per dataset. Each arm gets a *dumbbell*: a
hollow circle at its validation ROC-AUC, a filled circle at its test ROC-AUC,
and a segment joining them. The segment length **is** the generalisation gap.
The thin black whisker on each test point is its 95% bootstrap interval. The
dotted red line at 0.50 is chance.

The NCT-CRC panel carries **two** quantum arms: the pre-declared one and the
class-weighted secondary arm (D13). The classical arms appear once, because they
are identical for both — same split, same features, not re-fitted.

**Read it in one sentence.** Every dumbbell is a dot — validation predicts test —
except the two quantum arms on NCT-CRC, which are long red bars reaching down to
chance and, for the weighted arm, **below** it.

**The numbers.**

| panel | arm | validation | test | gap |
|---|---|---|---|---|
| LC25000 | quantum | 0.9926 | 0.9875 | 0.005 |
| LC25000 | classical (3 arms) | 0.9995–0.9999 | 0.9947–0.9957 | 0.004–0.005 |
| NCT-CRC | **quantum** | **0.7715** | **0.5039** | **0.268** |
| NCT-CRC | **quantum, weighted** | **0.7671** | **0.4501** | **0.317** |
| NCT-CRC | classical (3 arms) | 0.9789–0.9880 | 0.9756–0.9815 | ≈0 |

**The purple "inverted" label.** The weighted arm's 95% interval is
[0.4242, 0.4761] — entirely below chance. All 2,000 bootstrap replicates ranked
below 0.50. That is a stronger statement than "uninformative": the model's
ranking is **backwards** on the new cohort while scoring 0.77 on validation.

If someone asks why that distinction matters: an under-fitted model drifts *to*
0.50 and its interval straddles it (that is the first quantum arm). A model
whose response **flips sign** lands below 0.50 and stays there. A periodic
readout — ours is built from `cos` and `sin` — can flip when a distribution
shift carries samples past a turning point. A linear boundary cannot.

**Why the panel titles give a feature shift.** Above each panel is the largest
per-component displacement between the training split and the test split, in
training standard deviations: **0.16 SD** for LC25000, **0.62 SD** for NCT-CRC.
LC25000's test split is group-disjoint but from the same collection, so the data
barely moves. NCT-CRC's is a different patient cohort from a different archive.
That four-fold difference is the candidate explanation, and putting it in the
title lets the audience see cause and effect in one glance.

**What to say.**

> On held-out data from the same collection, our quantum classifier matches its
> classical controls. On an independent patient cohort it falls to chance, while
> the identical controls on the identical features stay at 0.94. The second
> panel is the one a clinical reader should care about, and only external
> validation reveals it.

**Why AUC and not accuracy.** AUC is threshold-free. A low accuracy could always
be blamed on a badly placed decision boundary; AUC 0.5039 says there is no
ranking left for any boundary to exploit. We verified this directly — a
threshold recalibrated on validation moved balanced accuracy by 0.0003.

**The three explanations we excluded, if asked.**

| "Isn't it just…" | Answer |
|---|---|
| …your leaky validation split? | The classical arms use the *identical* split and lose 0.003–0.012. A leak cannot hit one arm only. |
| …that the features don't transfer? | Classical arms reach 0.976–0.982 test AUC on the same 8 components. |
| …that 24 parameters is too few? | The same circuit reaches validation AUC 0.9926 on LC25000. |

**Be honest about what is unresolved.** We know the circuit fails to transfer.
We have *not* established why. Our hypothesis is that `⟨Z₀⟩` is a **periodic**
function of the inputs — features enter as `RY(xᵢ)`, so the output is built from
`cos` and `sin` — and a half-SD shift can carry samples across a turning point
where the response flattens or inverts, whereas a linear boundary has no turning
points and degrades smoothly. **But** the NCT circuit is also more weakly fitted
(validation AUC 0.77 against 0.99), and an under-fitted model has little robust
structure to transfer either way. These two are not separated by our evidence,
and the manuscript says so.

**If a professor asks "so is this a failure?"** No — it is the most useful result
in the project. A study on LC25000 alone would have reported 0.98 and implied
the model generalises. The external cohort shows it does not. That is exactly
what external validation is for, and reporting it is worth more than another
high number.

## If you only have three minutes

Show **figure 4** (it worked on real hardware), **figure 7** (but it does not
transfer to a new cohort), and **figure 5** (and here is why we claim nothing
from the first). That is the whole argument: a careful engineering path to a
faithful hardware result, followed by the external test that shows what the
internal result does not support.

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

> And the result we did not expect: on an independent patient cohort the quantum
> model falls to chance while the same classical controls on the same features
> hold at 0.94. We can exclude leakage, feature loss and circuit capacity as
> causes; we cannot yet say which of covariate-shift brittleness or
> under-fitting is responsible.

---

## One trap to avoid on stage

Do not say the quantum model "beat" the classical baseline. The numbers are
0.9800 (quantum, 100-sample hardware subset) and 0.9790 (classical SVM, full
1,474-image test split). Different sample sets, overlapping intervals. If asked
directly, the correct answer is: *"They are not comparable, and the study is not
powered to rank them."*

**A second trap, now that figure 7 exists.** Do not present the external result
as proof that quantum machine learning does not work. It is one circuit, one
encoding, one external cohort, and one training budget — and the circuit was
not fitted as well on NCT-CRC as on LC25000, which we cannot separate from
genuine brittleness. The defensible claim is narrow and still interesting:
*"this model, which matched its classical controls internally, did not transfer
to an independent cohort, while those same controls did."*
