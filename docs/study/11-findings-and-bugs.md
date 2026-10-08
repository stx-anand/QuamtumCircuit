# 11 — Findings, Bugs, and What They Teach

Real defects found during development, each with its cause, how it was caught,
and what it would have cost silently. Several are worth presenting: they
demonstrate that the verification machinery actually works rather than existing
on paper.

---

## 11.1 The ZZ feature map could not learn — the main scientific finding

**Symptom.** Training ran 1,250 optimiser steps. Loss started at 0.987 and ended
at 1.004 — completely flat. Validation accuracy reached 0.5716, barely above
chance, while classical baselines on identical features exceeded 0.96.

**First diagnostic — ruling things out cheaply.** Gradients were healthy
(|grad| mean 3.5e-02, max 0.74), so it was not a barren plateau. A direct test
showed the model *could* learn: at learning rate 0.3, 40 steps on 32 fixed
samples drove loss 1.18 → 0.72 and accuracy 0.28 → 0.75. So it could memorise,
but not generalise.

**Second diagnostic — AUC at random weights.** Threshold-free, needs no training,
costs seconds:

| readout | AUC |
|---|---|
| classical logistic probe (same features) | 0.9992 |
| single-qubit Z | 0.521 – 0.549 |
| parity `Z⊗8` | 0.525 – 0.529 |
| sum of Z | 0.525 – 0.546 |

All three Z-basis observables equally blind → **the observable was not the
problem**.

**Root cause.** Measured directly after the feature map, with no ansatz:

```
<Z_0> per sample : -1.6e-17, +9.5e-18, -2.7e-17, -1.9e-17, +5.2e-17
all 2^8 amplitude magnitudes equal?  True  (std 1.46e-17)
```

`ZZFeatureMap` produces a **phase state** — all amplitudes have identical
magnitude, so every Pauli-Z expectation is exactly zero by construction. All the
data lives in phases, and Z-basis measurement cannot see phases.

**Why it happens.** `ZZFeatureMap` was designed for quantum **kernel**
estimation, where the measured quantity is an overlap and *is* phase-sensitive.
Pairing it with an expectation-value readout mixes two different methods from the
same paper. It is a structural mismatch, not a hyperparameter problem.

**Fix.** RY angle encoding — AUC 0.74 at random weights versus 0.55, at half the
circuit cost. Validation 0.5716 → 0.9560.

**Why this is worth presenting.** The pairing appears widely in QML tutorial
material, where poor accuracy is easy to attribute to trainability limits rather
than to a readout that is blind by construction.

**Precision about the claim.** The exact-zero result holds at reps = 1. At
reps = 2 the second Hadamard layer converts some phase back to amplitude, so
`⟨Z⟩` reaches about 0.10 — non-zero, but the AUC evidence shows the leaked signal
is not *useful*. The structural and empirical claims are tested separately.

---

## 11.2 `EstimatorQNN` silently injects shot noise

**Symptom.** A test asserting two identical forward passes are bit-identical
failed: results differed by about 0.04.

**Cause.** `EstimatorQNN` defaults `default_precision = 0.015625` — roughly 4,096
shots of sampling noise — which **overrides** `StatevectorEstimator`'s own exact
default of `0.0`.

**What it would have cost silently.** The "ideal" arm would have been stochastic.
That would have:

- broken the determinism guarantee the training specification requires
- made two runs with the same seed produce different results
- folded sampling noise into the exact baseline that the **entire
  hardware-versus-ideal comparison** is measured against

The hardware arm's headline result — zero disagreements from ideal — would have
been meaningless, because "ideal" would have been noisy.

**Fix.** Request `EXACT_PRECISION = 0.0` explicitly, with a regression test
pinning it and a companion test asserting non-zero precision *does* sample (needed
for the shot-noise bridge).

**Lesson.** A library default can silently override an explicitly chosen
component. The determinism test caught it; nothing else would have.

---

## 11.3 float32 clipping pushed angles past π

**Symptom.** A test asserting `features.max() <= math.pi` failed with
`3.1415927410125732 > 3.141592653589793`.

**Cause.** The clip ran in float32, because scikit-learn preserves the dtype of
the float32 ResNet18 embeddings:

```python
scaled = np.clip(scaled, 0.0, math.pi).astype(np.float64)   # WRONG
```

`float32(π) = 3.1415927410…`, which is **strictly greater than π** in float64.
The emitted artifact contained **15 values above π**.

**Why it matters.** Those are rotation angles past the half-period boundary —
precisely the phase-wrapping failure the `[0, π]` range exists to prevent. Two
distinct feature values could alias onto the same quantum state.

**Fix.** Widen to float64 *before* clipping.

**Lesson.** The bug was invisible at the pipeline's 6-decimal log precision
(`range [0.000000, 3.141593]` looked perfect). Only an exact boundary assertion
caught it.

---

## 11.4 The budget guard never fired on short epochs

**Symptom.** A test expecting `BudgetExceeded` reported `DID NOT RAISE`.

**Cause.** The runtime projection triggered at a fixed `PROJECTION_WINDOW_STEPS =
3`. An epoch with fewer than 3 optimiser steps never reached the trigger.

**Why it matters.** The guard that exists to prevent a runaway training run was
itself the thing that did not run — a silent no-op in exactly the configuration
where someone is most likely to be experimenting.

**Fix.** Clamp the window to the actual step count.

**A second issue it exposed.** Once the projection worked, it correctly halted
*before* training, which made the mid-run budget-exhaustion path untestable.
These are two distinct guarantees — halt-before-committing, and stop-cleanly-when-
exhausted — so `enforce_projection` now allows each to be verified in isolation.

**Lesson.** A guard needs a test that proves it fires, not only one that proves
it does not interfere.

---

## 11.5 The cost model under-predicted by 13.3×

**Symptom.** A campaign estimated at 35.1 s consumed **468 s**.

| arm | estimated | actual | ratio |
|---|---|---|---|
| unmitigated | 5.3 s | 111 s | 20.9× |
| mitigated | 29.8 s | 357 s | 12.0× |
| **total** | **35.1 s** | **468 s** | **13.33×** |

**78% of the monthly allocation consumed against a predicted 6%.**

**Cause.** Two wrong parameters. Per-shot cost modelled at 1.20e-05 s against a
measured 2.71e-04. The resilience-2 multiplier modelled at 6.0 by multiplying 3
ZNE noise factors by 2 twirling variants; measured 3.22, since the provider shares
work across variants.

**Why it matters more than an ordinary estimation miss.** The budget gate did not
fire because the **estimate** was wrong, not the ceiling. A cost gate that
under-predicts is **worse than no gate** — it grants false confidence. The
campaign stayed within budget by margin, not because the guard worked.

**Fix.** Recalibrated from measurement with a 1.3× safety factor, so the model
now errs high. The same campaign would now estimate 752 s and be **refused**. A
regression test asserts the model over-predicts the measured campaign.

**Lesson.** Calibrate a cost model against one small real job before planning a
campaign around it.

---

## 11.6 Tests polluted the production manifest — twice

**Symptom.** Bidirectional manifest validation reported
`artifacts/analysis/shot_noise.json: not in the manifest`. Investigation showed
the recorded `shot_noise` entry pointed at a **pytest temporary directory**.

**Cause.** A test redirected the module's `output_path` but not its manifest
write, so a production provenance record referenced a path destined to be deleted.
The root cause was that `run()` always wrote to the default manifest regardless of
where its outputs went.

**Fix.** Made the manifest path redirectable, and added a regression test
asserting **no artifact resolves outside the repository**.

**The interesting part.** That new test immediately caught the **identical bug in
a second module** — `figures.run(output_dir=...)` had the same defect: files
redirected, manifest not. Two instances of one mistake, the second found by the
guard written for the first.

**Lesson.** Tests that write to shared state need the same isolation discipline as
production code. And a regression test for one instance of a mistake is worth
writing precisely because the mistake is rarely unique.

---

## 11.7 Smaller issues worth knowing

| issue | cause | resolution |
|---|---|---|
| Ingest loaded 500 images instead of 5,000 | `find_image_root()` returned the first directory containing the class folders ("Test Set") rather than their common ancestor | return the common ancestor; the count guard caught it |
| DataLoader workers made extraction 3× slower | Windows `spawn` re-imports the entry module per worker | default `num_workers=0` on win32 |
| `qiskit-ibm-transpiler` could not import | declares `qiskit>=1.4.2,<3.0.0` but imports a private path removed in 2.5.x | pin qiskit 2.4.2 |
| Cloud AI transpilation unavailable | IBM retired the service | graceful degradation caught it; local AI models used instead |
| Two installs went to global Python | bare `python.exe` from the home directory instead of the venv | detectable by pip citing superseded pin versions |
| First reps sweep ranked configurations by noise | 9 optimiser steps at lr 0.05 — not enough to move the model | raised lr to 0.2, extended to ~30 steps |

---

## 11.8 The external-validation sprint

Seven defects, all in code written during the sprint, all found by the
project's own checks or by measuring before concluding.

| # | defect | how it was found | fix |
|---|---|---|---|
| 1 | Test-set count recorded as 1,235 TUM, carried from the literature | counting the archive's zip directory: it holds 1,233 | count from the archive; `EXPECTED_VERIFIED` marks which counts were checked |
| 2 | Gate `report()` indexed the `Interval` dataclass as a tuple | the gate crashed *after* writing its results, exiting 1 (error) instead of 0 (pass) | read `.low` / `.high`; flag intervals that straddle the threshold |
| 3 | Results footer claimed group-level bootstrapping on a dataset where every image is its own group | reading the output of a passing run | footer reports whichever is true, from `n_groups < n_samples` |
| 4 | `training/loop.py` recorded `training_config` under a fixed name, so the NCT run **overwrote the LC25000 entry** | the manifest's bidirectional check, then a direct comparison against `training_run.train_config` | prefix threaded into `train()`; source-parsing tests assert every record call is prefixed |
| 5 | `checkpoint.pt` had silently stopped being recorded at some earlier point | the manifest flagging an unrecorded file | `pipeline.py` records it with `best_epoch` |
| 6 | Two quantum evaluations recorded under one name, orphaning the first | the manifest flagging an unrecorded file | `nct_evaluate` takes an `arm` name, defaulting to the output file's stem |
| 7 | Manuscript claims traced from shell measurements had no recorded source | the claim tracer reporting them untraceable | `analysis/transfer_analysis.py` — a reproducible stage producing every such number |

Defects 4, 5 and 6 share one root cause: **a stage that writes a fixed artifact
name, reused for a second dataset or arm.** Fixing each instance was not
enough; the fix that held was a test that parses every module's source and
fails if any `record_entry` / `record_artifact` call is not namespaced.

### Two false positives in the checker itself

The claim tracer rejected two numbers that were in fact correct:

- **Double rounding.** 0.5192502… is correctly written `0.5193`, but the
  artifact stores it rounded to 6 places as `0.51925`, which re-rounds to
  `0.5192`. String matching failed a correct claim. Fixed by numeric matching
  within half a unit of the claim's last digit — with tests that transposed
  digits and off-by-one values are still rejected.
- **Section references.** `(§2.10)` was read as a measurement. Only possible once
  section numbering passed x.9.

### One hypothesis that was wrong

When the first NCT arm plateaued near 0.70 validation accuracy, the obvious
explanation was a misplaced decision threshold on an imbalanced split. A
threshold-free probe settled it in seconds: the fraction of samples above zero
(0.6362) already matched the class prior (0.6388), and calibration bought two
points. The weakness was in the ranking. The plausible explanation was not the
true one — the same lesson as §11.1, learned again.

---

## 11.9 The readout light cone — the most consequential finding

Found during an exploration of follow-up ideas, by asking whether the circuit
actually used all eight features. It did not.

| | round 1 (Z on qubit 0) |
|---|---|
| inputs that can affect the output | 3 of 8 (`x[0..2]`) |
| weights that can affect the output | 6 of 24 |
| CX gates that can affect the output | 3 of 14 |

**Why it survived so long.** Every check the project had was about *correctness
of the circuit as built*: gradients against finite differences, ranges,
determinism, transpilation equivalence. None asked whether the circuit *used its
inputs*. On LC25000 three components carried 0.993 of the 0.9995 AUC available,
so the results looked right. The study documents even said the single-qubit
readout depended on "the light cone feeding it" without measuring that light
cone.

**What it invalidated.** The information match of the classical controls; the
"0.62 SD covariate shift" cited for the quantum arm (component 5, outside the
cone; the largest visible shift is −0.53 SD on component 0); the
periodicity-under-shift explanation of the external failure (control B: a linear
model on components 0–2 inverts too); and the reps sweep, which had been run
through the 3-feature bottleneck.

**The general lesson.** Test what a model *depends on*, not only what it
computes. A coverage check is now part of the training stage.

**And a second defect it exposed.** Weight files did not record their circuit.
Fixing the readout would have changed a default, and every evaluator — which
rebuilt circuits from defaults — would have silently scored round-1 weights with
the round-2 circuit. Configuration now travels with the weights, before any
default was allowed to move.

---

## 11.10 Hardware, second pass: what the mitigated runs exposed

**The cost gate could never pass a mitigated run.** It applied its 1.3 safety
factor twice for resilience 2 (1.69× overall): 606 s for a run measured at 357 s,
more than a whole 600 s allowance. The gate looked as if it was being careful;
in fact it made the planned run impossible. Fixed (applied once, 467 s), with a
test that each measured round-1 run is over-estimated by the factor exactly once.

**QPU usage was never recorded.** An accessor mismatch with the runtime library
left the local ledger at zero, in round 1 too. The live allowance from IBM kept
the gate correct. Fixed and backfilled from IBM; usage is now read at completion.

**A dry run deleted a real record.** Dry runs clean up after themselves, and one
reused the real file name, deleting the record of a run the gate had withheld.
Dry runs and paired controls now have names that can never collide with a run.

**The data package was never committed.** An unanchored `data/` line in
`.gitignore`, meant for the datasets, also matched `src/qml_colon/data/`.
Everything passed locally, because the files were on disk. A fresh clone could not
import them, and GitHub's first CI run failed. Found by running the CI steps
against a clean clone. `requires-python` also said 3.10 while the code needs 3.11
(`tomllib`).

**Placement looked like a mitigation failure.** Against its declared pair, the
LC25000 mitigated run deviated more than 3× as much as the unmitigated one. The
job's own ZNE records showed the loss came before extrapolation, and the two runs
had landed on different physical qubits. Two controls, each declared before it
ran, settled it: on one device on one day, chain 55–94 kept 0.859 of the signal
and chain 0–23 0.435. On the same qubits, mitigation lowered the deviation by 7–11%.

**Hardware "beat" the simulator.** On the poorer qubits, NCT-CRC hardware accuracy
(0.89–0.91) exceeded the noise-free model's (0.79), and the declared secondary
comparison read +0.11, p < 0.001. The cause was an output shift (+0.06) meeting a
zero threshold the model is known to sit away from: all 12 flips went upward.
At the validation-calibrated threshold the gain disappears.

**An overclaim of ours.** After the first control we wrote that the choice of
qubits halved the signal, but that control had changed the qubits and the day
together. We declared the check that separates them, ran it, and only then was
the sentence true.

## 11.11 What this record is for

Six of these defects would have silently corrupted a published result:

- the ZZ encoding would have produced a chance-level model attributed to
  "quantum models are hard to train"
- the `EstimatorQNN` precision default would have made the ideal baseline noisy
- the float32 clip would have put rotation angles past the phase boundary
- the cost model would have granted false confidence about budget
- qubit placement would have been reported as error mitigation making things worse
- an output shift would have been reported as mitigation improving accuracy

None were found by inspection. Each was found by a test asserting a specific,
checkable property — range containment, determinism, guard activation, or
over-prediction — or by a control declared before it ran.

That is the argument for the test suite's existence, and it is a more honest
thing to present than a claim that the code was written correctly first time.

---

**Next:** `12-code-map.md`
