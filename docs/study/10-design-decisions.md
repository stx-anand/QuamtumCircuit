# 10 — Design Decisions (D1 – D11)

Each decision records what was chosen, why, what alternatives were rejected, and
what evidence supports it. These were written in the design document before or
during implementation, then updated when measurement contradicted them.

The full originals are in
`openspec/changes/add-hybrid-qml-colon-classifier/design.md`.

---

## D1 — Recover prototype groups from a published clustering

**Decision.** Use the LC25000-clean published grouping as the primary source, with
a validated embedding-clustering fallback.

**Why.** LC25000 filenames carry no prototype identity, so grouping must be
reconstructed. A published, peer-reviewed grouping produced for exactly this
problem is far more defensible than one we invent.

**Rejected:**

- *Random split* — ~99% leakage probability; invalidates every number.
- *Split on filename index ranges* — assumes Augmentor emitted contiguous blocks
  per prototype; unverified and silently wrong if false.
- *De-duplicate to 500 images* — discards the augmentation that stabilises
  gradient descent, and 500 samples is too few.

**Measured.** 506 groups, mean size 19.76, median 20, no group spanning both
classes. Matches the structural prior closely enough to adopt; the fallback was
never needed.

**Amended after measurement.** The group-size ceiling was raised 40 → 60. Three
real groups exceed 40 (140 images, 1.4%), and a ceiling of 40 would have rejected
a sound grouping. The threshold was wrong, not the data.

**Consequence.** The effective independent sample count is ~506, not 10,000. This
drives D7.

---

## D2 — CPU simulation is primary; GPU is benchmark-gated

**Decision.** Default to CPU. The GPU path is available only after a recorded
benchmark shows it beating CPU on the actual circuit and batch shape.

**Why.** Two independent reasons. There is no Windows `qiskit-aer-gpu` wheel at
all. More decisively, at 8 qubits the state is 256 complex amplitudes (~4 KB), so
kernel-launch latency is comparable to the entire CPU computation — the GPU is
expected to **lose**.

**Rejected:** dual-boot Linux (same physics, same expected outcome); building Aer
from source on Windows (unsupported, and does not change the overhead analysis);
assuming the original plan was right and going GPU-first.

**Verified.** Aer's CPU estimator is 3.7× faster on forward but **1.5× slower on
backward**, and backward is ~98% of training cost. The current choice is correct
by measurement.

**Reframing.** "GPU acceleration" is not the lever for this workload. D3 is.

---

## D3 — Attack throughput with batching and epoch subsampling

**Decision.** Batch parameter-shift evaluations; subsample each epoch to 2,000
training samples; disable input gradients.

**The arithmetic.** 24 weights × 2 evaluations = 48 per sample, plus 16 more with
input gradients, plus 1 forward — about 65 circuit evaluations per sample per
step.

**Partially revised by measurement.** The *mitigations* were right, but the
premise that batching would collapse a per-call overhead term turned out to be
moot: the primitive already batches across samples internally. Measured, backward
cost is flat from batch 32 to 256. **Batch size is a memory choice, not a speed
one.** The real levers are fewer samples per epoch and fewer parameters.

**Input gradients disabled** because nothing upstream is trainable — about 25% of
evaluations computed and discarded. The capability remains and is tested.

**Rejected:** SPSA gradients (2 evaluations per step regardless of parameter
count, but the noisy estimate muddies the trainability discussion); full-batch
epochs (3.5× the cost for no accuracy benefit at this scale).

---

## D4 — Single-qubit Pauli-Z observable

**Decision.** Measure `Z` on one designated qubit, not the 8-qubit parity
`Z⊗Z⊗…⊗Z`.

**Why.** An 8-fold parity expectation decays roughly as the **product** of all
eight qubits' readout and gate fidelities. On real hardware that drives the
signal toward zero and swamps the classification margin — exactly the regime
where the hardware arm would return noise rather than a result. A single-qubit Z
depends on one readout channel and degrades gracefully. Since the hardware
comparison is the contribution, the observable is chosen for **hardware
survivability**.

**Secondary benefit.** Cerezo et al. (2021) showed global observables induce
barren plateaus even in shallow circuits while local ones provably do not at
logarithmic depth. At 8 qubits this is a bonus, not a motive.

**Rejected:** parity (the tutorial default, and the worst choice for noisy
execution); a weighted sum of single-qubit Z terms (more signal, but more
measurement bases and more QPU time).

**Tested, not assumed.** Under the ZZ feature map all three Z-basis observables
scored AUC 0.52–0.55, which ruled the observable *out* as the cause of the
training failure and pointed at the encoding.

**What this decision missed, found later.** "One designated qubit" became qubit
0 by default, and its light cone was never measured. On a linear CX ladder with
`RealAmplitudes(reps=2)`, `Z` on qubit 0 reaches qubits 0–2 only: the classifier
saw 3 of its 8 inputs, with 6 of 24 weights and 3 of 14 CX gates live. The
decision was right about *which kind* of observable and wrong — by omission —
about *where*. `Z` on qubit 7 keeps everything D4 wanted (one readout channel, a
local observable) and sees all eight inputs, at the cost of putting all 14 CX
gates inside the light cone. Round 2 (`fix-readout-light-cone`, R1) makes that
change; see `04-quantum-circuit.md` §4.5a.

---

## D5 — Three estimator tiers with an explicit shot-noise bridge

**Decision.** Train against an exact statevector estimator; evaluate on a
shot-based simulator at the planned hardware shot count; then run hardware.

**Why.** Training is exact and noiseless; hardware is sampled and noisy. Jumping
between them conflates shot noise, device noise, and mitigation into one
unexplained drop. The middle tier isolates the first.

It also catches cheaply a model whose decision margin is smaller than the shot
noise — a cheap failure to find on a simulator, an expensive one to find on a
QPU.

**Measured.** Median margin 0.4521 against σ = 0.0156 at 4,096 shots — a ratio of
about 29×. Accuracy loss from sampling alone: 0.0006.

---

## D6 — Resolve the backend programmatically

**Decision.** Select the device at run time via least-busy selection filtered to
the Heron family and a minimum qubit count. No hardcoded names. A pinned name in
configuration is validated against the account before submission.

**Why.** The original plan named `ibm_montecarlo`, which **does not exist** on
this account. Fleet composition also changes over a long project, so a name valid
in week 1 may be retired by week 16. Hardcoding produces a late failure after the
whole pipeline has run.

**Vindicated by measurement.** Observed queue depths at enumeration: `ibm_fez`
24,874, `ibm_kingston` 7, `ibm_marrakesh` 0. A four-order-of-magnitude spread
makes least-busy selection materially important, not cosmetic.

---

## D7 — Statistics at the group level, not the image level

**Decision.** Compute every confidence interval and significance test by
bootstrapping over **prototype groups**. Report the number of independent groups
alongside every metric.

**Why.** Twenty rotations of one tile are not twenty independent observations.
Per-image bootstrapping would report intervals roughly √20 ≈ 4.5× too narrow,
manufacturing significance that is not there.

**Rejected:** the standard per-sample bootstrap — conventional, easy, and wrong
for this dataset's structure.

**Consequence, accepted in advance.** With ~56–77 groups the honest intervals are
wide, and all three hardware comparisons come out inconclusive. That is the
correct and publishable finding.

---

## D8 — Split 70/15/15 by group, frozen before modelling

**Decision.** Groups assigned 70/15/15, stratified by class, seeded, written to
an immutable manifest whose hash is recorded in every downstream artifact.

**Why.** Freezing before modelling is what makes the pre-declared analysis plan
meaningful. Hashing the manifest into downstream artifacts makes an accidental
re-split detectable rather than silent.

**Realised.** 354 / 75 / 77 groups → 7,116 / 1,410 / 1,474 images. (The design
quoted 350/75/75 for an even 500 groups; with 506 real groups the ratio was
applied proportionally.)

---

## D9 — Repository layout

**Decision.** One directory per pipeline stage under `src/qml_colon/`: `data`,
`features`, `quantum`, `training`, `hardware`, `analysis`, `manifest`.

**Why.** Stage boundaries match capability boundaries in the specification, so
each specification maps to a directory and each scenario has an obvious home in
`tests/`.

---

## D10 — Linear entanglement, to match the heavy-hex topology

**Decision.** Use `entanglement="linear"` for **both** the feature map and the
ansatz, replacing Qiskit's `"full"` default.

**Why.** Heron is a heavy-hexagonal lattice of degree ≤ 3. All-to-all
entanglement on 8 qubits demands 28 qubit pairs, so the transpiler inserts SWAP
chains. Since two-qubit gates dominate error, that routing overhead compounds the
very cost it is paying for.

**Measured on the real `ibm_marrakesh` coupling map:**

| | full | linear |
|---|---|---|
| raw depth / 2q gates | 86 / 168 | 38 / 42 |
| transpiled depth / 2q gates | 746 / **394** | 111 / **42** |
| routing multiplier | 2.35× | **1.00×** |

Structural reduction is 4×, but the **realised** reduction after routing is
**9.4×**. Implied fidelity at 0.3% error: **0.306** versus **0.881**.

**Applied to the feature map as well as the ansatz.** The feature map contributed
112 of the original 168 two-qubit gates, so entangling only the ansatz would have
landed at ~126 and delivered a fraction of the benefit. A regression test asserts
both.

**Consequence.** A circuit that already maps cleanly gives AI transpilation a
tractable starting point — which is why task 8's comparison measured genuine
optimisation rather than SWAP cleanup.

---

## D11 — RY angle encoding, not ZZFeatureMap

**Decision.** Encode with RY angle encoding, replacing `ZZFeatureMap`.
`feature_map="zz"` is retained so the failure stays reproducible.

**Why.** `ZZFeatureMap` at reps=1 prepares a **phase state**: Hadamards followed
by phase gates leave all 2ⁿ amplitude magnitudes exactly equal, so every Pauli-Z
expectation is identically zero and a Z-basis readout is **provably blind** to the
data. Measured directly: `⟨Z₀⟩ ≈ 1e-17` for every sample.

**Consequence confirmed.** Training run 6.8 could not converge: loss flat across
1,250 optimiser steps, validation 0.5716 against a classical 0.979.

**The observable was ruled out first.** AUC at random weights, threshold-free:

| readout | AUC |
|---|---|
| classical logistic probe | 0.9992 |
| single-qubit Z | 0.521 – 0.549 |
| parity `Z⊗8` | 0.525 – 0.529 |
| sum of Z | 0.525 – 0.546 |

All three Z-basis observables equally blind, so no observable rescues a phase
encoding.

**Root cause is a method mismatch.** `ZZFeatureMap` comes from Havlíček et al.
(2019), where it serves **quantum kernel estimation** — overlaps
`|⟨φ(x)|φ(x′)⟩|²`, which *are* phase-sensitive. Pairing it with an
expectation-value readout combines two different methods from the same paper.

**Measured effect of the change** (same ansatz and weights, encoding only):

| encoding | depth | 2q gates | AUC at random weights |
|---|---|---|---|
| ZZFeatureMap | 38 | 42 | 0.5465 ± 0.0274 |
| **RY angle** | **16** | **21** | **0.7419 ± 0.1368** |

Better signal at half the circuit cost. Validation accuracy 0.5716 → 0.9560.

**Rejected:**

- *Quantum kernel method (QSVM)* — uses `ZZFeatureMap` as designed and is
  phase-sensitive, but discards the whole TorchConnector/EstimatorQNN pipeline
  and costs O(n²) circuit evaluations for a 7k training split.
- *Deepen the ansatz to invert the phase encoding* — faithful to the original
  plan but fights the encoding: more gates, worse hardware fidelity, and the
  sweep already showed deeper ranking worse.
- *Run both kernel and variational arms* — strongest scientifically, but roughly
  doubles remaining engineering and QPU budget against a 600 s/month ceiling.

---

## Assumptions recorded alongside the decisions

| # | assumption | status |
|---|---|---|
| A1 | QPU access is budget-constrained | **RESOLVED** — Open Plan, ~600 s/month, 3 Heron devices |
| A2 | Classical stages re-run rather than imported | held; re-running is minutes on the GPU |
| A3 | Target venue *Quantum* or *PRX Quantum* | formatting deferred |
| A4 | reps = 2 as a starting point, tuned later | **superseded** — sweep selected fm reps 1 |

---

**Next:** `11-findings-and-bugs.md`

---

## D12 — External validation as a second arm, not a migration

**Decision.** Keep the LC25000 result and **add** NCT-CRC as an external
validation arm. Do not migrate the data layer.

**Context.** The mentor's objection was that LC25000 is a leaky dataset and
publishing on it is poor value. Five days were available, with roughly 90% of the
work complete on LC25000.

**Why not migrate.** The LC25000 work *is* the leakage contribution — the
demonstration that a widely used dataset inflates results under the standard
random split, and that group-disjoint splitting fixes it. Migrating would
discard the finding to answer a different question. Adding a second arm answers
the generalisation question while keeping the methodological one.

**Why it was affordable.** The data layer is the only part that differs.
`features/nct_pipeline.py` imports `features.extract` and `features.reduce`
unmodified; `analysis/baselines.py` and `training/pipeline.py` gained an
`artifact_prefix` parameter (default `""`) so one code path serves both datasets
and no LC25000 call site changed. Everything is additive: all 265 pre-existing
tests still pass.

**Alternatives considered.**

| option | why not |
|---|---|
| Migrate entirely to NCT-CRC | discards the leakage finding; not feasible in 5 days |
| Keep LC25000 only | cannot support any cross-cohort claim |
| Use LC25000-clean's published splits only | already done; does not address cohort shift |

---

## D13 — Class-weighted loss on NCT-CRC only, declared in advance

**Decision.** Add an opt-in `class_weighted` flag to `TrainConfig`, **default
off**. Use it for the NCT-CRC arm as a declared secondary run; never for
LC25000.

**Why.** The training targets map labels `{0, 1}` to `{-1, +1}` and the loss is
MSE against `⟨Z₀⟩ ∈ [-1, 1]`. For a majority fraction `p`, the loss-optimal
*constant* predictor sits at `2p − 1`:

| dataset | majority `p` | constant optimum | decision threshold |
|---|---|---|---|
| LC25000 | ~0.50 | ~0.00 | 0.0 |
| NCT-CRC | 0.625 | **+0.25** | 0.0 |

So on NCT-CRC an unweighted run is pulled 0.25 toward the majority class before
any feature is considered. This was **measured, not assumed**: mean `⟨Z₀⟩` on
the validation split at the epoch-2 checkpoint was **+0.192**.

Inverse-frequency weights, normalised to mean 1, move that optimum to 0 — where
the threshold actually is. Normalising matters: without it the weighted arm
would also be a different-effective-learning-rate arm, and the comparison
between the two would be confounded.

**Why default off.** LC25000 is within 2.6 pp of balanced. Weighting it would
change an already-recorded result for no reason. A test asserts the default.

**Why this is not result-fitting.** The first NCT run uses the **pre-declared**
configuration unchanged and its result is reported. The weighted run is a
second, separately reported arm, tuned and selected on the **validation** split
with the test split sealed — the same discipline the reps sweep used on
LC25000. Both arms appear in the results table.

**What it does not fix.** Weighting addresses the loss bias from imbalance. It
does not address ranking quality. At the epoch-2 checkpoint the validation
ROC-AUC was 0.778 against 0.98 for the classical arms on identical features, and
AUC is threshold- and weight-independent. If the weighted arm's AUC does not
move, the honest conclusion is that the 24-parameter circuit under-fits this
cohort — which is a reportable finding about the method's limits, not a bug.

**Outcome (recorded after the run; the paragraphs above are unchanged).** The
weighting did what it was designed to do: validation mean `⟨Z₀⟩` moved from
+0.192 to −0.018. Validation AUC did not move (0.7671 against 0.7715), so by the
rule stated above the circuit under-fits this cohort — and that part of the
prediction held. What the rule did not anticipate is the test result: AUC 0.4501
with a 95% interval of [0.4242, 0.4761], **entirely below chance**. Under-fitting
predicts a drift to 0.50, not a consistent inversion. So the outcome is both:
the circuit under-fits, *and* what it does learn reverses sign on the external
cohort. See `15-external-validation.md` §15.6b.

Selection note: D13 declared promotion on balanced accuracy, which peaked at
epoch 4, while validation AUC peaked at epoch 9 (0.797). The declared metric was
kept; switching to AUC selection after seeing this would have been post hoc.

---

## D14 — Readout on qubit 7 (round 2)

**Decision.** Measure `Z` on qubit 7 — the end of the CX ladder — instead of
qubit 0. Fixed by argument, not searched (OpenSpec change
`fix-readout-light-cone`, R1).

**Why.** `Z` on qubit 0 has a light cone of qubits 0–2: the classifier used 3 of
8 inputs. `Z` travels from target to control through a CX, and the ladder is
undone last gate first in the Heisenberg picture — the same direction — so `Z_7`
reaches every qubit within one entangling layer. Same circuit, same gate count,
all 8 inputs visible.

**Trade-off accepted.** Every gate becomes live, so more hardware noise reaches
the answer. Measured: deviation from ideal 2.3× round 1's, accuracy unchanged. That
comparison is also confounded by device, date and physical qubits; the qubits alone
can matter more: on one device on one day, the same circuit kept 0.859 of its signal on one chain of physical qubits and 0.435 on another (`07`).

**Selected with it, on validation only:** RealAmplitudes reps 3 (21 CX, 32
weights), encoding reps 1, on both datasets independently.

**Outcome.** NCT-CRC test AUC 0.5039 → **0.9680**; LC25000 unchanged (0.9873).
