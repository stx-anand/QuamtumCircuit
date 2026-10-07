## Context

See `proposal.md` — Why, for motivation. Design-relevant constraints:

- **Repository is empty.** `C:\project` contains no source. The ResNet18 extraction and PCA stages described as complete are not in this repo, and `quantum_features.npy` / `quantum_labels.npy` are not present. They must be imported or re-run.
- **Host is Windows 11**, Ryzen 7 8845HS, RTX 4060 (8 GB), 32 GB RAM.
- **`qiskit-aer-gpu` publishes `manylinux_2_17_x86_64` wheels only.** There is no Windows GPU build. ([Aer getting started](https://qiskit.github.io/qiskit-aer/getting_started.html), [PyPI](https://pypi.org/project/qiskit-aer-gpu))
- **The problem is 8 qubits — a 256-amplitude state.** Simulation cost is dominated by per-circuit Python/primitive overhead, not linear algebra.
- **LC25000's 10,000 colon images derive from 500 source tiles** (250 per class) via ±25° rotations and horizontal/vertical flips. ([Borkowski et al., arXiv:1912.12142](https://arxiv.org/pdf/1912.12142); leakage quantified in [LC25000-clean, MICCAI'24 DEMI](https://github.com/GeorgeBatch/LC25000-clean))
- **`qiskit-machine-learning` 0.9.0** (Dec 2025) supports `qnn_circuit`, `EstimatorQNN`, and `TorchConnector`; Python ≥ 3.10.
- Hardware access tier and QPU budget were not specified. See *Assumptions*.

## Goals / Non-Goals

**Goals:**

- Produce accuracy numbers whose generalization claim survives the LC25000 augmentation structure.
- Make the training run fit a realistic wall clock on this specific machine, by attacking the actual bottleneck.
- Keep the hardware campaign bounded, pre-registered, and fully traceable to job IDs.
- Make ideal-vs-hardware and mitigated-vs-unmitigated the primary scientific contribution.
- Test whether the result survives a change of patient cohort, which no split of a single dataset can (D12).

**Non-Goals:**

- Claiming quantum advantage. Design assumes classical baselines will match or beat the quantum model on this dataset.
- Scaling beyond 8 qubits, or beyond colon tissue. The external cohort (D12) is
  colorectal tissue too, restricted to its tumour and normal-mucosa classes; its
  seven other tissue classes are out of scope.
- Migrating the study to a different dataset (D12 adds a second arm instead).
- Training the ResNet18 backbone. It stays frozen; features are precomputed once.
- Real-time or production inference.

## Decisions

### D1: Recover prototype groups from a published clustering, with a validated fallback

**Decision.** Primary: adopt the prototype clustering published by LC25000-clean, which identified the source-tile groups for exactly this leakage problem. Fallback if unusable: cluster within each class into 250 clusters using embeddings from a vision model, then validate against the structural prior — 250 clusters per class, ~20 members each, and members of a cluster related by rotation/flip.

**Why.** LC25000 filenames (`colonca1.jpeg` … `colonca5000.jpeg`) carry no prototype identity, so grouping must be reconstructed. Using an externally published, peer-reviewed grouping is far more defensible in a manuscript than a grouping we invent. The fallback exists because we should not block on an external artifact remaining available.

**Alternatives rejected.** *Random split* — the status quo, ~99% leakage probability, invalidates every number. *Split on filename index ranges* — assumes Augmentor emitted contiguous blocks per prototype; unverified and silently wrong if false. *De-duplicate to 500 images and skip grouping* — throws away the augmentation that makes gradient descent stable, and 500 samples is too few.

**Consequence that propagates everywhere:** the effective independent sample count is **~500, not 10,000**. This drives D7.

**Calibrated against the real grouping (2026-08-16).** `lc25000_image_groups.csv`
from LC25000-clean was obtained and validated against the ingested working set.
The colon subset resolves to **506 groups** (249 adenocarcinoma, 257 benign),
mean size 19.76, median 20, min 1, max 53. No group spans both class labels.
The distribution matches the ~20-per-prototype structural prior closely enough
to adopt the grouping as primary; the fallback path is not needed.

Two threshold consequences, decided on this evidence rather than a priori:

- The group-size ceiling is **60**, not the 40 originally specified. Only 3
  groups (140 images, 1.4%) exceed 40, and they are merged clusters — the
  *conservative* direction, since over-merging keeps correlated images on one
  side of the split. A ceiling of 40 would have rejected a sound grouping.
- Groups smaller than 5 members (6 singletons, 8 groups of size ≤ 3) **warn and
  are recorded** rather than failing. Over-splitting is the direction that
  actually leaks, so it is surfaced for audit, but 6 images out of 10,000 is
  not grounds to block the pipeline.

### D2: CPU simulation is the primary path; GPU is an opt-in, benchmark-gated experiment

**Decision.** Default `AerSimulator` on CPU. The GPU path is available only under WSL2 with CUDA passthrough, and only after a recorded benchmark shows it beating CPU on the actual circuit and batch shape. If the benchmark loses, the GPU arm is dropped and that result is reported.

**Why.** Two independent reasons. First, there is no Windows `qiskit-aer-gpu` wheel, so the roadmap's Phase 3 cannot run natively at all. Second, and more decisive: at 8 qubits the statevector is 256 complex amplitudes. cuStateVec kernel-launch latency is on the order of the entire CPU computation, so the GPU is expected to *lose*. Buying WSL2 setup cost for a likely regression is a bad trade unless measured.

**Alternatives rejected.** *Dual-boot Linux* — high cost, same 8-qubit physics, same expected outcome. *Build Aer from source on Windows with CUDA* — unsupported, brittle, and does not change the overhead analysis. *Assume the roadmap is right and plan GPU-first* — this is what the benchmark gate exists to prevent.

**Reframing:** "GPU acceleration" is not the lever for this workload. D3 is.

### D3: Attack throughput with parameter broadcasting and epoch subsampling, not hardware

**Decision.** Batch every shifted-parameter circuit evaluation into a small number of PUBs using the estimator's parameter-broadcasting support, rather than issuing one call per sample. Subsample each epoch to a fixed number of training samples (default 2,000, drawn fresh per epoch from training groups) instead of sweeping all ~7,000. Disable input gradients for the primary training configuration.

**Why — the arithmetic.** With `RealAmplitudes(8, reps=2)` there are 24 weights. Parameter-shift needs 2 evaluations per parameter: 48 per sample for weights, plus 16 more if input gradients are on, plus 1 forward pass. That is **~65 circuit evaluations per sample per step**. Over 10,000 samples × 20 epochs that is **13 million circuit evaluations**. The math per circuit is microseconds; the per-call primitive overhead is a fraction of a millisecond to a millisecond. Unbatched, that overhead alone lands in the tens of hours — which is exactly where the roadmap's 12–48 hour estimate comes from. Batching collapses the overhead term; subsampling cuts the count.

Input gradients are disabled because nothing upstream is trainable — ResNet18 is frozen and PCA/MinMax are fitted transforms — so gradients with respect to inputs are computed and discarded. That is 16 of 65 evaluations, ~25%, for nothing. The model must still *support* input gradients (`quantum-model` spec requires it, and a test verifies it against finite differences); this is a training-config choice, not a capability removal.

**Alternatives rejected.** *SPSA instead of parameter-shift* — 2 evaluations per step regardless of parameter count, dramatically cheaper, but the noisy gradient estimate muddies the barren-plateau discussion the manuscript wants. Keep as a documented contingency if wall clock overruns. *Full-batch every epoch* — no accuracy benefit at this scale to justify 3.5× the cost.

### D4: Single-qubit Pauli-Z observable, chosen for hardware noise robustness

**Decision.** Use a single-qubit `Z` observable on one designated qubit as the primary output, not the 8-qubit parity `Z⊗Z⊗…⊗Z`.

**Why.** The expectation of an 8-fold parity observable decays roughly as the product of all eight qubits' readout and gate fidelities. On current hardware that pushes the measured signal toward zero and swamps the classification margin — precisely the regime where the hardware arm would produce noise rather than a result. A single-qubit Z depends on one readout channel and the light cone feeding it, so it degrades far more gracefully. Since the hardware comparison is the contribution (see Non-Goals), the observable should be chosen for hardware survivability.

**Alternatives rejected.** *Parity observable* — the common tutorial default and it uses all qubits' information, but it is the worst choice for the noisy execution this study is built around. *Weighted sum of single-qubit Z terms* — more signal, more measurement bases, more QPU time; keep as a secondary arm if budget allows.

### D5: Three estimator tiers, with an explicit shot-noise bridge

**Decision.** Train against an exact statevector estimator. Before touching hardware, evaluate the trained model against a shot-based noisy simulator at the shot count the hardware arm will use. Then run hardware.

**Why.** Training is exact and noiseless; hardware is sampled and noisy. Jumping straight from one to the other conflates three separate effects — shot noise, device noise, and mitigation — into a single unexplained accuracy drop. The shot-noise simulator arm isolates the first, so the hardware comparison can attribute the rest. It also catches a model whose decision margin is smaller than the shot noise at the planned shot count, which is a cheap failure to discover on a simulator and an expensive one to discover on a QPU.

### D6: Resolve the backend programmatically; treat `ibm_montecarlo` as unverified

**Decision.** Select the target device at run time via least-busy selection filtered to the Heron processor family and a minimum qubit count. Record the resolved name. No device name in source. A pinned name in config is validated against the account's device list before submission and fails fast if absent.

**Why.** `ibm_montecarlo` could not be verified against IBM's published Heron fleet — documented Heron devices include `ibm_fez`, `ibm_kingston`, `ibm_aachen`, and `ibm_torino`. ([IBM QPU information](https://quantum.cloud.ibm.com/docs/en/guides/qpu-information)) Hardcoding an unverified name produces a late failure after the whole pipeline has run. Fleet composition also changes over a 24-week study, so a name valid at week 1 may be retired by week 16.

### D7: Statistics at the group level, not the image level

**Decision.** Compute all confidence intervals and significance tests by bootstrapping over **prototype groups**, not over images. Report the number of independent groups alongside every metric.

**Why.** Twenty rotations of one tissue tile are not twenty independent observations. Per-image bootstrapping over a 1,500-image test split would report intervals roughly `sqrt(20)` ≈ 4.5× too narrow, manufacturing significance that is not there. With ~75 test groups the honest intervals are wide — which is the correct and publishable finding, and a reviewer at *Quantum* or *PRX Quantum* will check exactly this.

**Alternatives rejected.** *Standard per-sample bootstrap* — conventional, easy, and wrong for this dataset's structure.

### D8: Split at 70/15/15 by group, frozen before modelling

**Decision.** 350 train / 75 validation / 75 test groups (~7,000 / ~1,500 / ~1,500 images), seeded and written to an immutable manifest hashed into every downstream artifact. The hardware evaluation subset is drawn from the test split only, class-balanced, and frozen before the first job.

**Why.** Freezing before modelling is what makes the pre-declared analysis plan in the `evaluation` spec meaningful. Hashing the manifest into downstream artifacts makes an accidental re-split detectable rather than silent.

### D10: Linear entanglement, to match the heavy-hex topology

**Decision.** Use `entanglement="linear"` for **both** the ZZ feature map and
the RealAmplitudes ansatz, replacing qiskit's `"full"` default.

**Why.** Heron is a heavy-hexagonal lattice with degree ≤ 3, chosen to suppress
cross-talk. All-to-all entanglement on 8 qubits demands 28 qubit pairs, so the
transpiler must insert SWAP chains to bring non-adjacent qubits together. Since
two-qubit gates are the dominant error source on superconducting hardware, that
routing overhead compounds precisely the cost it is paying for.

**Measured, not predicted** (transpiled locally against the real `ibm_marrakesh`
Heron r2 coupling map at `optimization_level=3`; no QPU time consumed):

| | full | linear |
|---|---|---|
| raw depth / two-qubit gates | 86 / 168 | 38 / 42 |
| transpiled depth / two-qubit gates | 746 / **394** | 111 / **42** |
| routing multiplier | 2.35× | **1.00×** |

The structural reduction is 4×, but the *realised* reduction after routing is
**9.4×**, because linear entanglement maps onto heavy-hex with zero routing
overhead while full pays a 2.35× SWAP penalty on top of its structural cost.
Implied circuit fidelity at 0.3% two-qubit error: **0.306 (full) versus 0.881
(linear)** — the difference between a destroyed classification margin and a
workable one, before mitigation is applied at all.

**Applied to the feature map as well as the ansatz.** The feature map
contributes 112 of the original 168 two-qubit gates, so wiring entanglement to
the ansatz alone would land at ~126 and deliver a fraction of the benefit. A
regression test asserts both.

**Consequence for D5 and the transpilation arms.** A circuit that already maps
cleanly gives the AI transpilation passes (`AIRouting`,
`AIPauliNetworkSynthesis`) a tractable starting point, so task 8's comparison
measures genuine optimisation rather than SWAP cleanup. It also raises the
unmitigated hardware arm's baseline, which is what makes the mitigation
comparison in task 11.3 interpretable.

**Alternatives rejected.** *Full entanglement* — qiskit's default and more
expressive per layer, but unexecutable here at useful fidelity. *Circular /
pairwise* — intermediate cost; worth revisiting in task 6.7 if linear proves
underexpressive, which the validation accuracy will show.

### D11: RY angle encoding, not ZZFeatureMap

**Decision.** Encode with RY angle encoding (data re-uploading across reps),
replacing `ZZFeatureMap`. `feature_map="zz"` is retained so the failure stays
reproducible as a reported result.

**Why.** `ZZFeatureMap` at `reps=1` prepares a *phase state*: Hadamards followed
by phase gates leave all 2^n amplitude magnitudes exactly equal, so every
Pauli-Z expectation is identically zero and a Z-basis readout is provably blind
to the data. Measured directly after the feature map, `<Z_0> ~ 1e-17` for every
sample. The ansatz's only route to a signal is learning to rotate phase into
amplitude, which a shallow `RealAmplitudes` cannot do.

Training run 6.8 confirmed the consequence: loss flat at ~1.0 across 1,250
optimiser steps, best validation 0.5716 against a classical 0.979.

**The observable was ruled out first.** AUC of the raw expectation at random
weights, threshold-free and requiring no training:

| readout | AUC |
|---|---|
| classical logistic probe (same 8 features) | 0.9992 |
| single-qubit Z (D4) | 0.521–0.549 |
| parity Z⊗8 | 0.525–0.529 |
| sum of Z | 0.525–0.546 |

All three Z-basis observables are equally blind, so no choice of observable
rescues a phase encoding.

**Root cause is a method mismatch, not a tuning problem.** `ZZFeatureMap` comes
from Havlíček et al. (2019), where it serves *quantum kernel estimation* —
overlaps `|<φ(x)|φ(x')>|²`, which are phase-sensitive. Pairing it with an
expectation-value readout combines two different methods from the same paper.
The original roadmap specified that pairing.

**Measured effect of the change**, same ansatz and weights, encoding only:

| encoding | depth | two-qubit gates | AUC at random weights |
|---|---|---|---|
| ZZFeatureMap | 38 | 42 | 0.5465 ± 0.0274 |
| **RY angle** | **16** | **21** | **0.7419 ± 0.1368** |

Better signal at half the circuit cost, which compounds with D10 to further
reduce the hardware burden.

**Alternatives rejected.** *Quantum kernel (QSVM)* — uses `ZZFeatureMap` as
designed and is phase-sensitive, but discards the TorchConnector/EstimatorQNN
pipeline already built and costs O(n²) circuit evaluations for a 7k training
split. *Deepen the ansatz to invert the phase encoding* — faithful to the
roadmap but fights the encoding: more gates, worse hardware fidelity, and the
reps sweep already showed deeper ranking worse. *Run both arms* — strongest
scientifically, but roughly doubles the remaining engineering and QPU budget
against a 600 second/month Open Plan ceiling.

### D12: External validation as an additive second arm, not a migration

**Decision.** Keep the LC25000 study and add NCT-CRC (Kather et al., Zenodo
record 1214456) as an external-validation arm: train on `NCT-CRC-HE-100K`, test
on `CRC-VAL-HE-7K`, which the authors publish as a separate patient cohort. Use
the two classes matching the existing task — `TUM` (label 1) and `NORM`
(label 0). Reuse `features.extract` and `features.reduce` unchanged, fitting PCA
and the scaler on NCT training rows only. Namespace every NCT artifact and
manifest record `nct_`, so nothing on the LC25000 side can be overwritten.

**Why.** Group-disjoint splitting (D1, D8) removes the augmentation leak, but
every LC25000 tile comes from one collection — one scanner, one laboratory, one
cohort. No split of it can test whether the model learned tissue morphology or
that collection's acquisition. NCT-CRC's published train/test division is
patient-disjoint, and because it is the authors' division rather than ours, it
cannot have been chosen favourably. Raised by the project mentor with five days
of project time remaining.

**Alternatives rejected.** *Migrate to NCT-CRC* — discards the leakage
contribution, and was not feasible in five days. *Keep LC25000 only* — cannot
support any cross-cohort claim. *Use all nine NCT-CRC tissue classes* — a
different task, not comparable with the LC25000 result.

**Go/no-go gate, declared before NCT features existed.** The arm proceeds to
quantum training only if the best classical arm reaches balanced accuracy
≥ 0.85 on the patient-disjoint holdout. The classical arms bound the
representation: every arm consumes the same 8 numbers. Balanced accuracy rather
than accuracy, because the holdout is 62.46% TUM. Exit codes 0 / 2 / 1 separate
a pass, a clean stop (itself a reportable finding), and an error.

**Known limitation, recorded in the split manifest.** NCT-CRC filenames carry no
patient identifiers (A6), so the train/validation division inside the training
archive is one group per image. The validation score is optimistic; the test
score, measured on the authors' separate cohort, is not.

**Outcome.**

| | result |
|---|---|
| Archives | both MD5-verified in full; class counts read from the zip directories (test set TUM 1,233 / NORM 741 — the literature figure of 1,235 was wrong) |
| Split | train 19,618 / validation 3,462 / test 1,974 |
| PCA variance retained | 48.47% (LC25000: 50.31%) |
| Gate | **passed** — logistic regression 0.9379 balanced accuracy, 95% CI [0.9258, 0.9488] |
| Quantum arm, configuration unchanged from LC25000 | validation AUC 0.7715; **test AUC 0.5039**, CI [0.4766, 0.5303] — chance |
| Classical arms, validation → test AUC change | −0.0025 to +0.0124 |
| Largest per-component covariate shift | train → test 0.62 SD (LC25000: 0.16 SD); train → validation 0.033 SD |

The representation transfers; the circuit does not. Validation gave no warning
because it shares the training distribution. Three explanations are excluded:
validation leakage (the classical arms share the identical split), loss of
signal in the features (classical arms reach 0.98 test AUC on them), and circuit
capacity (the same circuit reaches 0.9926 validation AUC on LC25000). D13
records the second arm.

### D13: Opt-in class-weighted loss and selection metric, default off

**Decision.** Add `class_weighted` (inverse-frequency class weights, normalised
to mean 1) and `selection_metric` (`accuracy` | `balanced_accuracy` |
`roc_auc`) to the training configuration. Both default to the earlier behaviour —
unweighted loss, selection on accuracy — so the LC25000 run is unaffected. Train
the NCT quantum arm a second time with `class_weighted=True` and
`selection_metric="balanced_accuracy"`, as a separately reported secondary arm
writing to its own directory and `nct_weighted_` namespace.

**Why.** Targets are `{-1, +1}` and the loss is MSE against `<Z_0> ∈ [-1, 1]`.
For majority fraction `p` the loss-minimising *constant* output is `2p − 1`:
about +0.05 on LC25000, **+0.25** on NCT-CRC, while the decision threshold is 0.
The first NCT arm's validation mean `<Z_0>` was +0.192, so the bias was
measured, not inferred. Normalising the weights to mean 1 keeps the effective
learning rate unchanged, so the second arm differs from the first in its
objective only. Promoting on raw accuracy under a 62/38 split rewards majority
prediction and would partly undo the weighting.

**Declared before any test number.** The configuration was derived, implemented,
tested, and recorded before the test split was read. **Disclosure:** the test
split was then opened once, to diagnose the first arm at an interim checkpoint —
a departure from the single-read discipline used on LC25000. No configuration
was changed afterwards.

**Pre-stated interpretation:** if validation AUC does not move, the circuit
under-fits this cohort.

**Outcome.**

| | pre-declared arm | class-weighted arm |
|---|---|---|
| validation mean `<Z_0>` | +0.192 | **−0.018** |
| validation AUC | 0.7715 | 0.7671 |
| **test AUC** | 0.5039 | **0.4501** |
| 95% CI | [0.4766, 0.5303] | **[0.4242, 0.4761]** |
| P(AUC < 0.5) over 2,000 resamples | 0.382 | **1.000** |

The weighting did what it was built to do — the output re-centred on the
threshold — and transfer got worse. Validation AUC did not move, so by the
pre-stated rule the circuit under-fits this cohort; that part held. The rule did
not anticipate a test interval entirely below chance. Under-fitting drifts to
0.5; it does not flip consistently. A sign inversion is what a periodic readout —
products of `cos x_i` and `sin x_i` over `[0, π]` — predicts under a shift that
carries samples past a turning point, and what a linear decision function cannot
produce. Supported, not established; see *Open Questions*.

Selection note: balanced accuracy peaked at epoch 4 and validation AUC at
epoch 9 (0.797). The declared metric was kept; switching after seeing this
would have been post hoc.

### D9: Repository layout

```
src/qml_colon/
  data/          ingest, prototype grouping, splitting, manifest
  features/      resnet extraction, PCA, scaling
  quantum/       circuit construction, QNN assembly, transpilation
  training/      torch connector, loop, checkpointing, budget guard
  hardware/      backend resolution, PUB construction, job records
  analysis/      metrics, comparisons, group bootstrap, figures
  manifest/      artifact hashing and provenance verification
  nct_validation.py  one-command external-validation driver (D12)
configs/         pinned experiment configs
scripts/         archive counting; the D13 secondary arm
artifacts/       gitignored; content-addressed outputs (artifacts/nct/ for D12)
manuscript/      paper source, generated figures and tables
tests/
```

**Why.** Stage boundaries match capability boundaries in the specs, so each spec maps to a directory and each scenario has an obvious home in `tests/`.

## Assumptions

Recorded for review; each is a place where a wrong guess changes the plan.

- **A1. RESOLVED 2026-08-16.** Access is the **IBM Quantum Open Plan** (free
  tier, ~10 minutes of QPU time per month). Three Heron r2 devices are visible,
  all 156 qubits: `ibm_fez`, `ibm_kingston`, `ibm_marrakesh`. No device named
  `ibm_montecarlo` exists on the account, confirming D6. Observed queue depths
  at enumeration were 24,874 / 7 / 0 respectively — a four-order-of-magnitude
  spread that makes least-busy selection materially important, not cosmetic.
  The hardware campaign is therefore scoped to ~100 test samples × 2 resilience
  arms and must fit inside 600 QPU-seconds per month; resilience level 2
  multiplies shot cost via ZNE, so the cost estimate in task 10.12 is a hard
  gate rather than a formality. Recorded in the run manifest under
  `ibm_account` and `qpu_budget`.
- **A2.** The completed ResNet18 and PCA stages will be re-run rather than imported, because their outputs predate the grouping contract and carry no group IDs. Re-running is ~10,000 forward passes of a frozen ResNet18 on an RTX 4060 — minutes, not hours. This is the cheapest way to get a clean provenance chain.
- **A3.** Target venue is *Quantum* or *PRX Quantum*; formatting work is deferred to Phase 6 and does not constrain earlier phases.
- **A4.** `ZZFeatureMap` reps = 2 and `RealAmplitudes` reps = 2 as starting
  points, tuned during Phase 3 within the compute budget. Entanglement topology
  is **no longer** an open tuning question — it was resolved to `linear` on
  measured evidence; see D10. Task 6.7 tunes reps, and may revisit circular or
  pairwise topology only if validation accuracy shows linear is underexpressive.
- **A5.** `NCT-CRC-HE-100K` and `CRC-VAL-HE-7K` come from separate patient
  cohorts. This is the dataset authors' statement and the basis of every external
  claim; it must be confirmed from the primary paper before submission
  (`manuscript/related-work.md` lists it for verification).
- **A6.** No patient identifiers are distributed with NCT-CRC: `TCGA` in the
  filenames is a constant literal across all 7,180 entries of the test archive.
  Patient-level grouping within an archive is therefore impossible; the
  consequence is recorded in D12.

## Risks / Trade-offs

- **Prototype grouping cannot be reliably recovered** → Fall back to embedding clustering validated against the ~20-members-per-group prior; if that also fails validation, report results on a de-duplicated 500-image dataset with the reduced statistical power stated plainly. Do not fall back to a random split.
- **Classical baselines match or beat the quantum model** → Expected, and pre-declared as such. The contribution is the hardware/mitigation analysis and, after D12, the external transfer result. The framing does not depend on winning.
- **The representation does not transfer to the external cohort** → The D12 gate stops the arm before quantum training and the negative result is reported. *Did not materialise:* best classical balanced accuracy 0.9379.
- **The quantum arm fails to transfer while the classical arms hold** → Report it as the finding, with the explanations excluded, rather than tune toward a better number. *Materialised* (D12, D13).
- **Test-split discipline erodes under time pressure** → Declare each arm's configuration before reading test, and disclose any diagnostic read. One diagnostic read occurred and is disclosed in D13.
- **Wall clock overruns despite batching** → Escalation ladder, in order: reduce epoch subsample, reduce ansatz reps, switch to SPSA gradients. Budget guard in the `hybrid-training` spec halts before a run silently consumes a week.
- **Group-level intervals are too wide to distinguish arms** → This is a real possibility with ~75 test groups. Mitigation is to report it honestly as inconclusive; the `evaluation` spec requires exactly that. Increasing the test group count trades against training data.
- **QPU queue latency stretches Phase 4 past its 4-week window** → Submit early and asynchronously, persist job IDs, and make analysis resumable from stored results so waiting never blocks other work.
- **AI transpiler service unavailable or changed** → The conventional preset-pass-manager arm is the control and always runs; the AI arm degrades to "unavailable" rather than failing the run.
- **Shot noise exceeds the decision margin** → Detected on the simulator in D5 before QPU time is spent; response is to increase shots or revisit the observable.
- **Credentials leaking into committed artifacts or logs** → Covered by the credential-hygiene requirements in the `reproducibility-package` spec; manifests redact, and a repository scan runs in CI.

## Migration Plan

No existing system to migrate. Sequencing constraint: prototype grouping and the frozen split must land **before** any feature artifact is consumed by a model, because every downstream artifact is hashed against the split manifest. Re-running the classical stages under the grouping contract (A2) is therefore the first implementation step, not an optimization.

Rollback: all stages are content-addressed and re-runnable from raw images; there is no stateful service to roll back.

## Open Questions

- Which specific vision-model embedding to use for the fallback clustering in D1 — only relevant if the published grouping proves unusable, and it does not change the specs or the task breakdown.
- Whether to add the weighted multi-qubit observable as a secondary arm (D4) — decided in Phase 4 based on remaining QPU budget.
- Exact figure set and journal template — Phase 6, does not constrain earlier work.
- **Brittleness or under-fitting?** Neither NCT quantum arm reached a strong
  external fit (validation AUC about 0.77, against 0.9926 on LC25000). Separating
  a periodic-readout failure under covariate shift from plain under-fitting
  needs a circuit trained to a strong fit — validation AUC near 0.95 — on the
  external training distribution and then tested. Out of scope for the five-day
  sprint in which D12 and D13 were made.
