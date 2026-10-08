# Session Log — 2026-08-16

Working record of the hybrid QML colon-histopathology project: what was built,
what was decided, and what broke along the way. Organised by task group, with
findings called out where they changed a decision.

**State:** 102 / 107 tasks complete. Groups 1–5 and 7 done; group 6 complete
except the deferred WSL GPU arm (6.5/6.6) and a re-run of 6.8 under the new
encoding. 182 tests passing; lint, secret scan, and pinned-dependency check
green. Environment pinned to qiskit 2.4.2 (see §6).

---

## Results at a glance

Everything a report or manuscript needs, consolidated. Sections below give the
derivation and the evidence for each number.

> **Two datasets.** Everything in this section refers to **LC25000** (the
> internal, leakage-controlled arm) unless stated otherwise. The **NCT-CRC**
> external-validation arm is summarised immediately below and detailed in §9–§10.

### External validation at a glance (NCT-CRC, added 2026-10-05)

| | |
|---|---|
| Source | Kather et al., Zenodo `1214456` — `NCT-CRC-HE-100K` (train) + `CRC-VAL-HE-7K` (test) |
| Why | The two sides are **patient-disjoint by publication**; LC25000 cannot support a cross-cohort claim |
| Task | `TUM` (adenocarcinoma epithelium, label 1) vs `NORM` (normal mucosa, label 0) — same label codes as LC25000 |
| Images | 25,054 used: train 19,618 / validation 3,462 / **test 1,974** |
| Majority-class rate on test | **0.6246** — so balanced accuracy is reported, not raw accuracy |
| Patient grouping *within* a set | **not possible** — no patient IDs are distributed; one group per image |
| Pipeline | frozen ResNet18 -> PCA(8) -> MinMax `[0, pi]`, **code unmodified**, PCA re-fitted on NCT train rows |
| PCA variance retained | **48.47%** (LC25000: 50.31%) |
| **Best classical, external holdout** | **0.9379 balanced accuracy**, CI [0.9258, 0.9488] (logistic regression) |
| Day-1 gate (pre-declared >= 0.85) | **PASSED** |
| Quantum round 1, external holdout | AUC 0.5039 — chance (weighted arm 0.4501, inverted) |
| **Cause** | **readout light cone: Z on qubit 0 saw 3 of 8 inputs** (§19) |
| **Quantum round 2, external holdout** | **AUC 0.9680**, CI [0.9598, 0.9746] — transfers (§23) |
| Round 2 on hardware | accuracy unchanged, deviation from ideal 2.3× round 1's (§24) |

**Three findings.**

1. The 8-component representation **transfers across cohorts** — 0.9379 balanced
   accuracy for the best classical arm.
2. The round-1 quantum arm **did not**, and the cause was structural: its
   readout's light cone covered PCA components 0–2 only. A linear model on those
   three components inverts on the external cohort too (control B, §20), so the
   periodicity account first written up is **withdrawn**.
3. With the readout moved to qubit 7 and the rest selected on validation under
   rules recorded first (§19.6), **the circuit transfers**: test AUC 0.9680 on the
   external cohort, still below classical (0.9815). On hardware the larger light
   cone added noise but not errors (§24).

### Dataset and protocol

| | |
|---|---|
| Source | LC25000 colon subset, 10,000 images (5,000 adenocarcinoma / 5,000 benign), 768x768 RGB |
| Prototype groups | 506 (249 aca, 257 benign), mean 19.76 members, median 20 |
| **Effective independent samples** | **~506, not 10,000** — every image is a rotation/flip of a source tile |
| Split (group-disjoint, 70/15/15) | train 354 groups / 7,116 images; val 75 / 1,410; test 77 / 1,474 |
| Class balance per split | within 2.6 pp of 50/50 |
| Grouping source | LC25000-clean published clustering (MICCAI'24 DEMI) |

### Feature pipeline

| | |
|---|---|
| Backbone | ResNet18, ImageNet weights, head replaced by identity, frozen |
| Throughput | 10,000 images in ~1.8 min on RTX 4060 (~95 img/s) |
| Reduction | PCA 512 -> 8 components, **50.31% variance retained**, fitted on train only |
| Scaling | MinMax to `[0, pi]`, fitted on train only |
| Clipped values | 23 total — train 6 (max overshoot 3.3e-07, float noise), val 7 (0.244), test 10 (0.454) |

### Final model

| | |
|---|---|
| Qubits | 8 (one per PCA component) |
| Encoding | RY angle, 1 rep, linear entanglement (design D11) |
| Ansatz | RealAmplitudes, 2 reps, linear entanglement (design D10) |
| Trainable weights | 24 |
| Observable | single-qubit Pauli-Z on qubit 0 (design D4) |
| Depth / two-qubit gates | 13 / **14** |
| Estimator | `StatevectorEstimator`, `default_precision = 0.0` (exact) |

### Accuracy (LC25000, group-disjoint split)

| arm | split | accuracy | 95% CI (group-level) | AUC |
|---|---|---|---|---|
| logistic regression | test | 0.9640 | [0.9361, 0.9866] | 0.9957 |
| **SVM (RBF)** | test | **0.9790** | [0.9575, 0.9946] | 0.9956 |
| MLP | test | 0.9654 | [0.9399, 0.9866] | 0.9947 |
| quantum (D11 angle) | **validation** | **0.9560** | pending | pending |
| quantum (ZZ encoding, superseded) | validation | 0.5716 | — | — |

**Not yet comparable.** The classical figures are test-split; the quantum figure
is validation. The test split stays sealed until the evaluation stage, so the
head-to-head belongs to group 11. Confidence intervals resample prototype
**groups**, not images (design D7) — a per-image bootstrap would be ~4.5x too
narrow.

### Hardware circuit cost — cumulative effect of three decisions

| configuration | two-qubit gates | transpiled 2q | implied fidelity @ 0.3% |
|---|---|---|---|
| ZZFeatureMap + full entanglement (original roadmap) | 168 | 394 | 0.306 |
| + linear entanglement (D10) | 42 | 42 | 0.881 |
| + angle encoding, 1 rep (D11 + sweep) | **14** | — | **~0.959** |

Routing multiplier on real Heron hardware: **1.00** for linear (zero SWAP
overhead), **2.35** for full.

### IBM Quantum account

| | |
|---|---|
| Plan | Open (free), instance `project1`, ~600 QPU-seconds/month |
| Visible devices | `ibm_fez`, `ibm_kingston`, `ibm_marrakesh` — all Heron r2, 156 qubits |
| Queue depths at enumeration | 24,874 / 7 / 0 |
| `ibm_montecarlo` (named in roadmap) | **does not exist** on this account |

### Findings worth reporting

1. **LC25000 leaks catastrophically under a random split** — ~20 augmented
   siblings per source tile give ~99% probability of duplicates straddling an
   80/20 random split. Our 96–98% classical figures are *lower* than much of the
   published literature precisely because the split is honest.
2. **`ZZFeatureMap` + expectation-value readout cannot learn.** The feature map
   prepares a phase state (all 2^n amplitude magnitudes equal), so every Pauli-Z
   expectation is identically zero. Single-qubit Z, parity, and sum-of-Z all
   scored AUC 0.52–0.55 against a classical probe's 0.9992. Root cause is a
   method mismatch: ZZFeatureMap was designed for kernel estimation, where
   overlaps are phase-sensitive. Switching to RY angle encoding moved validation
   accuracy 0.5716 -> 0.9560.
3. **Full entanglement is unexecutable on heavy-hex.** All-to-all needs 28 qubit
   pairs against a degree-3 lattice, costing a 2.35x SWAP penalty *on top of* its
   4x structural cost — 9.4x worse in total, measured on real hardware.
4. **AI transpilation adds nothing once topology matches hardware.** Both arms
   identical (ratio 1.00). Under the original full entanglement it would have
   shown a large but illusory win, undoing self-inflicted routing damage.
5. **`EstimatorQNN` silently injects shot noise** (`default_precision = 0.015625`,
   ~4096 shots) overriding `StatevectorEstimator`'s exact 0.0 — which would have
   made the "ideal" arm stochastic and corrupted the mitigation baseline.
6. **GPU is the wrong lever at 8 qubits.** A 256-amplitude state is ~4 KB;
   Aer's CPU estimator is 3.7x faster on forward but 1.5x *slower* on backward,
   and backward is ~98% of training cost.
7. **Deeper is not better.** In both sweeps the largest configuration ranked at
   or near the bottom while costing the most.

### Reproducibility

| | |
|---|---|
| Environment | Python 3.12.10, qiskit 2.4.2, qiskit-aer 0.17.2, qiskit-machine-learning 0.9.0, qiskit-ibm-runtime 0.45.1, torch 2.13.0+cu130 |
| Seeds | 20260816 (split, training), 0 (PCA/scaler) |
| Provenance | `artifacts/manifest/manifest.json` — every artifact hashed with upstream links |
| Tests | 200 passing; lint, secret scan, pinned-dependency check green |


---

## 0. Planning

Started from an empty `C:\project` (only `claude.exe`), no OpenSpec root, no
registered stores. Initialised OpenSpec with the `spec-driven` schema and
created the change `add-hybrid-qml-colon-classifier`.

**Artifacts produced:**

| Artifact | Contents |
|---|---|
| `proposal.md` | Why, what changes, 6 capabilities, impact |
| `specs/` | 6 delta specs (data-pipeline, quantum-model, hybrid-training, hardware-execution, evaluation, reproducibility-package) |
| `design.md` | 9 decisions (D1–D9), 4 assumptions, risks, migration plan |
| `tasks.md` | 13 groups, 107 tasks mapped to the 24-week roadmap |

`openspec validate --strict` passes.

### Three findings that changed the plan before any code was written

**F1 — LC25000 leaks catastrophically under a random split.** All 10,000 colon
images are rotation/flip augmentations of **500 source tiles** (250 per class),
~20 near-duplicates each. A random 80/20 split places semantic duplicates of the
same tile in train and test with ~99% probability. This drove design D1
(prototype-group recovery) and D7 (group-level statistics), and it means the
effective independent sample count is **~500, not 10,000**.

**F2 — `qiskit-aer-gpu` has no Windows build.** Wheels are
`manylinux_2_17_x86_64` only. The roadmap's Phase 3 could not run natively on
the stated Windows 11 host. Drove D2.

**F3 — GPU statevector simulation will not help at 8 qubits.** The state is 256
amplitudes (~4 KB); cuStateVec launch overhead exceeds the whole CPU cost. The
real bottleneck is per-circuit primitive overhead across ~13M parameter-shift
evaluations, which is a batching problem. Drove D3, and reframed "GPU
acceleration" as the wrong lever for this workload.

Two smaller calls: the roadmap's `ibm_montecarlo` backend could not be verified
(→ D6, programmatic resolution), and a single-qubit Pauli-Z observable was
chosen over the tutorial-default 8-qubit parity for hardware noise robustness
(→ D4).

---

## 1. Scaffolding and environment (7/7)

Repo layout per D9, `.gitignore`, pinned `pyproject.toml`, `versioncheck`,
`credentials` + `secretscan`, `check.py` + GitHub Actions CI, literature notes.

**Environment as found:** Python 3.12.10, qiskit 2.5.2, qiskit-aer 0.17.2,
qiskit-machine-learning 0.9.0, torch 2.13.0 (CPU-only), scikit-learn 1.9.0,
numpy 2.5.2, RTX 4060 Laptop 8 GB, driver 610.88 (CUDA UMD 13.3).

**Issues hit:**

- *Every remembered version pin was stale.* Queried PyPI instead: real versions
  were `qiskit-ibm-runtime` 0.49.0, `qiskit-ibm-transpiler` 0.18.0,
  `torchvision` 0.28.0, `pandas` 3.0.5, `matplotlib` 3.11.1, `pillow` 12.3.0.
- *Dependency conflict.* `qiskit-ibm-transpiler` depends on `qiskit-serverless`,
  which caps `qiskit-ibm-runtime<0.46.0`. Resolved by pinning
  `qiskit-ibm-runtime==0.45.1`. Recorded as a comment in `pyproject.toml` so the
  pin is not naively raised later.
- *Secret scanner initially flagged its own test fixtures.* Added
  `# pragma: allowlist secret` line-level opt-out rather than excluding test
  files from scanning — a real leak is as likely to land in a test as anywhere.
- The scanner was verified against **planted** secrets, not just observed to
  pass; a scanner that never fires proves nothing.

**Environment decisions:** a project `.venv` was created and is the only
supported environment. `qiskit-aer-gpu` is declared in an optional `gpu` extra
with a `sys_platform == 'linux'` marker, so `versioncheck` reports it as
*skipped* on Windows instead of failing.

---

## 2. Leakage-safe data foundation (10/10)

The group the original roadmap did not budget for, and the one everything
downstream depends on.

**Dataset:** downloaded via kagglehub (`javaidahmadwani/lc25000`), 1.76 GB, no
authentication required. 768×768 RGB JPEG, as specified.

**Finding — the Kaggle mirror ships a pre-made leaky split.** The archive is
partitioned into `Test Set` and `Train and Validation Set`. That partition is a
*random* split of augmented images, i.e. exactly the leakage this project exists
to avoid. The loader pools both directories (9,000 + 1,000 per class pair) and
discards the vendor split entirely. Filenames (`colonca1` … `colonca5000`) carry
no prototype identity, confirming D1's rejection of index-range splitting.

**Prototype grouping.** Obtained the published LC25000-clean clustering
(`kaggle/lc25000_image_groups.csv`) and mapped it onto the working set by
filename stem. Colon subset resolves to:

| metric | value |
|---|---|
| groups | 506 (249 adenocarcinoma, 257 benign) |
| size mean / median | 19.76 / 20 |
| size min / max | 1 / 53 |
| groups spanning both labels | 0 |

**Artifact change — group-size ceiling 40 → 60.** The originally specified
ceiling of 40 would have *rejected the published, peer-reviewed grouping*: 3
groups (140 images, 1.4%) exceed 40. The spec caught something real, but what it
caught was a threshold written before the distribution was known.

The asymmetry that justified the change: an **over-merged** group keeps
correlated images on one side of the split — it costs statistical efficiency but
never leaks. An **over-split** prototype puts correlated images on both sides,
which is the error that inflates accuracy. The ceiling was guarding the harmless
direction while nothing guarded the harmful one. Resolution (user-approved):
raise the ceiling to 60, and add a warn-and-record check for groups smaller
than 5. Nine such groups exist, all in the `colon_n` clustering tail; they are
recorded in the manifest for audit rather than blocking the pipeline.
`specs/data-pipeline/spec.md` and design D1 were updated with the observed
distribution as the calibration basis.

**Frozen split** (seed 20260816, stratified by class, 70/15/15 by group):

| split | groups | images | class balance |
|---|---|---|---|
| train | 354 | 7,116 | 49.2 / 50.8 |
| validation | 75 | 1,410 | 52.6 / 47.4 |
| test | 77 | 1,474 | 51.4 / 48.6 |

Group-disjointness verified across every split pair. Balance is within 2.6
percentage points of 50/50, inside the 5-point tolerance.

D8 quotes 350/75/75 for an even 500 groups; with 506 real groups the stated
70/15/15 ratio was applied proportionally and the realised counts recorded.

**Immutability verified in practice**, not just asserted: re-running with a
different seed exits 1 and leaves the original `split.json` intact; re-running
with the same seed is idempotent. Downstream stages verify the working-set hash
and refuse a stale split.

---

## 3. Feature pipeline (8/8)

Frozen ResNet18 (head → `Identity`) → PCA to 8 components → MinMax to `[0, π]`,
both transforms fitted on the 7,116 training samples only.

**Throughput.** 10,000 images in ~1.8 min on the RTX 4060 at ~95 img/s.

*DataLoader workers are counterproductive here:* 94.7 img/s at `num_workers=0`
versus 30.5 at 4. Windows `spawn` re-imports the entry module per worker, and it
deadlocks outright when the entry point is not an importable module. Default is
now 0 on win32.

**Results.**

- Explained variance: **50.31%** across 8 components (512 → 8 is 64×
  compression). This caps what the quantum model can discriminate and is a
  number reviewers will ask about.
- Emitted `quantum_features.npy (10000, 8)`, `quantum_labels.npy`,
  `quantum_groups.npy`, `quantum_keys.npy`. The group array travels with the
  features so downstream statistics can resample prototypes, per D7.

**Bug found by test 3.6 — float32 clipping overshot π.** `np.clip` ran in
float32 (sklearn preserves the embeddings' dtype), so clipping to π produced
`float32(π) = 3.1415927410…`, which is **strictly greater than π** in float64.
The first emitted artifact contained **15 values above π** — rotation angles
past the half-period boundary, precisely the phase-wrapping failure the `[0, π]`
range exists to prevent. Invisible at the pipeline's 6-decimal log precision.
Fixed by widening to float64 *before* the clip; artifacts regenerated, max now
exactly π with zero values over.

**Clip magnitude added to the manifest.** Counts alone cannot distinguish two
very different phenomena:

| split | clipped | worst overshoot | interpretation |
|---|---|---|---|
| train | 6 | 3.26e-07 | float32 rounding, benign |
| validation | 7 | 0.244 | genuine extrapolation |
| test | 10 | 0.454 | ~14% of the π range |

Training data lands in range by construction; the held-out overshoots are real
distribution statements about unseen prototypes and belong in Methods.

---

## 4. Quantum model (8/8)

8-qubit circuit: `zz_feature_map(reps=2)` + `real_amplitudes(reps=2)` composed
via `qnn_circuit`, single-qubit Pauli-Z observable, `EstimatorQNN` over
`StatevectorEstimator`.

**Structure** — matches D3's arithmetic exactly:

| metric | value |
|---|---|
| inputs / weights | 8 / 24 |
| depth / size | 38 / 112 (was 86 / 280 under `full`; see D10 below) |
| two-qubit gates | 42 (was 168) |
| param-shift evals (weights) | 48 |
| param-shift evals (inputs) | 16 |

**Bug — `EstimatorQNN` silently injects shot noise.** Its `default_precision`
defaults to **0.015625** (~4096 shots), overriding `StatevectorEstimator`'s own
exact `0.0`. Caught by the determinism test: two identical forward passes
differed by ~0.04.

This was the most consequential find of the session. Design D5's attribution
logic requires the ideal arm to be *exact* so that shot noise, device noise, and
mitigation can be separated. A stochastic "ideal" baseline would have made
training non-deterministic (violating the `hybrid-training` spec) and smeared
sampling error into the reference the entire hardware comparison is measured
against. Fixed by requesting `EXACT_PRECISION = 0.0` explicitly, with a
regression test, plus a companion test asserting non-zero precision *does*
sample — needed for the shot-noise bridge in group 9.

**Gradient tolerance — my error, not the model's.** Input gradients missed a
1e-6 tolerance at 1.52e-06. Rather than loosen the tolerance, a convergence
study confirmed the deviation falls as **exactly O(h²)** with no roundoff floor:

| h | input deviation | weight deviation |
|---|---|---|
| 1e-3 | 1.519e-04 | 2.798e-08 |
| 1e-4 | 1.519e-06 | 2.796e-10 |
| 1e-5 | 1.518e-08 | 7.442e-12 |

That is textbook central-difference truncation, so the analytic gradients are
correct and the step was simply too coarse. Inputs need a finer step than
weights because features enter the ZZ feature map through products `x_i·x_j`,
inflating higher derivatives (`max|∂/∂input| = 2.33` vs `0.168` for weights).
Step is now 1e-5, with the evidence table recorded in the test.

### Entanglement topology — resolved to linear (design D10)

Initially built with qiskit's `entanglement="full"` default, giving 168
two-qubit gates at depth 86. Flagged as a concern, then resolved on measured
evidence after the user argued the heavy-hex routing case.

*Implementation gap found while acting on it:* `config.entanglement` was wired
only to `real_amplitudes`, not to `zz_feature_map`. Since the feature map
contributes 112 of the 168 two-qubit gates, switching only the ansatz would have
landed at ~126 rather than 42 — a fraction of the intended benefit. Both now
honour the setting, with a regression test asserting it.

**Measured against the real `ibm_marrakesh` Heron r2 coupling map**
(`optimization_level=3`, basis `cz, id, rz, sx, x`; transpilation is local, no
QPU time consumed):

| | full | linear |
|---|---|---|
| raw depth / two-qubit gates | 86 / 168 | 38 / 42 |
| transpiled depth / two-qubit gates | 746 / **394** | 111 / **42** |
| routing multiplier | 2.35× | **1.00×** |

The structural reduction is 4×, but the realised reduction after routing is
**9.4×**: linear maps onto heavy-hex with zero routing overhead, while full pays
a 2.35× SWAP penalty *on top of* its structural cost. Implied circuit fidelity
at 0.3% two-qubit error is **0.306 (full) versus 0.881 (linear)**.

Current model: depth 38, size 112, 42 two-qubit gates. Recorded in the manifest
under `quantum_model` and `entanglement_study`. A4 amended — topology is settled;
6.7 tunes reps only, and revisits circular/pairwise solely if validation
accuracy shows linear is underexpressive.

---

## 4b. Hybrid training (group 5, 13/13)

`TorchConnector` binding, parameter broadcasting, per-epoch subsampling,
checkpoint/resume, deterministic seeding, the wall-clock budget guard,
structured metric logging, and best-validation model selection.

**Throughput measured — D3's premise partially revised.**

| batch | fwd/sample | bwd/sample |
|---|---|---|
| 32 | 2.01 ms | 124 ms |
| 128 | 2.63 ms | 146 ms |
| 256 | 2.66 ms | 152 ms |

Batching is **already saturated at batch 32**; 8x wider buys nothing. Backward
is `48 shifts x 2.6 ms` plus ~19% overhead — irreducible parameter-shift work,
not per-call overhead. D3's *mitigations* (subsampling) were right, but its
premise that batching would collapse an overhead term is moot: the primitive
already batches across samples internally. Batch size is a memory choice, not a
speed one. Projection: 2,000 samples x 20 epochs ~ 1.6 h, far better than the
roadmap's 12–48 h, largely thanks to D10.

**Two bugs, both mine, both caught by tests:**

- The budget guard **silently never fired** when an epoch had fewer steps than
  `PROJECTION_WINDOW_STEPS`. The guard that exists to prevent a runaway run was
  itself the thing that did not run. Window now clamps to the actual step count.
- The pre-flight projection (5.8) and the mid-run budget stop (5.9) could not be
  tested independently, because a working projection always halted first.
  `enforce_projection` separates them; production leaves it on.

**Test-split guard.** `access("test")` raises rather than returning data, so the
seal is enforced rather than observed. Every run records zero test reads.

## 4c. Simulator benchmarking and tuning (group 6: 6.1–6.4, 6.7)

**6.1–6.4.** CPU is the recorded default; the GPU path is refused without a
recorded benchmark, keyed to a circuit signature so a result for one topology or
batch shape never authorises another. Windows reports the missing manylinux
wheel explicitly instead of an opaque `ImportError`.

**6.7 reps sweep — first attempt was worthless.** Every configuration landed at
or below chance. Not a barren plateau: gradients were healthy (|grad| mean
3.5e-02, max 0.74) and a direct test showed the model *could* learn (lr=0.3, 40
steps, loss 1.18 -> 0.72). The sweep was simply **underpowered — 9 optimiser
steps at lr=0.05**. Learning rate raised to 0.2 and the sweep re-run at 30
steps:

| fm | ans | weights | 2q | val_acc |
|---|---|---|---|---|
| 1 | 1 | 16 | 21 | 0.5199 |
| **1** | **2** | **24** | **28** | **0.5965** |
| 2 | 1 | 16 | 35 | 0.5851 |
| 2 | 2 | 24 | 42 | 0.5801 |
| 2 | 3 | 32 | 49 | 0.5638 |

Deeper is not better: the largest configuration ranks last while costing 3.5x
the cheapest. Consistent with the expressibility-induced barren plateau
literature.

## 4d. Classical baselines (group 7, 6/6)

Three control arms on the identical 8-D features and identical group split,
with input identity asserted against recorded hashes rather than assumed.

| arm | accuracy | 95% CI (group-level) | AUC |
|---|---|---|---|
| logistic regression | 0.9640 | [0.9361, 0.9866] | 0.9957 |
| **svm_rbf** | **0.9790** | [0.9575, 0.9946] | 0.9956 |
| mlp | 0.9654 | [0.9399, 0.9866] | 0.9947 |

**The PCA compression is not a bottleneck** — even a linear classifier reaches
96.4% on 8 components. These are honest numbers under a group split; the ~100%
figures common in the LC25000 literature come from augmented siblings straddling
the split, and the Discussion must pre-empt that comparison.

D7's cost is visible: intervals span ~±2.5pp because they resample 77 prototype
groups, not 1,474 images. A per-image bootstrap would report ~±1pp — narrower,
conventional, and wrong. A test constructs correlated groups and asserts the
group interval is >2x wider.

## 4e. Training run 6.8 failed to converge — root cause found

**The run.** 20 epochs x 2,000 samples, 1.2 h, `fm=1/ans=2`. Loss started at
0.987 and ended at 1.004 — **flat across all 1,250 optimiser steps**. Best
validation 0.5716 against classical 0.979.

For MSE against ±1 targets, loss ~ 1.0 means the output sits at zero. This was a
failure to converge, not merely underperformance, and warranted diagnosis before
any hardware campaign was built on it.

**Diagnosis, cheapest test first.** AUC of the raw expectation at random weights
is threshold-free and needs no training:

| readout | AUC at random weights |
|---|---|
| classical logistic probe (same features) | **0.9992** |
| single-qubit Z (D4) | 0.521–0.549 |
| parity Z⊗8 | 0.525–0.529 |
| sum of Z | 0.525–0.546 |

All three observables equally blind — so the observable was not the bottleneck.

**Root cause: `ZZFeatureMap` prepares a PHASE state.** Measured directly after
the feature map, with no ansatz:

```
<Z_0> per sample : -1.6e-17, +9.5e-18, -2.7e-17, -1.9e-17, +5.2e-17
all 2^8 amplitude magnitudes equal? True  (std 1.46e-17)
```

Every amplitude has identical magnitude, so **every Pauli-Z expectation is
exactly zero by construction**. All data lives in phases, and Z-basis
measurement is provably blind to phases.

*Precision on this claim:* the exact-zero result holds for `reps=1`, which is
Hadamards followed by phase gates only. At `reps=2` the interleaved second
Hadamard layer converts a little phase back into amplitude, so `<Z>` becomes
non-zero (up to ~0.10 on our data) — but the AUC evidence above shows the leaked
signal is not *useful*: 0.55 versus 0.9992 for a classical probe on the same
features. The structural argument and the empirical one are tested separately.

The ansatz's only route to a signal is learning to rotate phase into amplitude,
which a shallow `RealAmplitudes` cannot do — hence a loss pinned at 1.0.

**Interpretation.** `ZZFeatureMap` comes from Havlíček et al. (2019), where it
serves **quantum kernel estimation** — overlaps `|<φ(x)|φ(x')>|²`, which *are*
phase-sensitive. Pairing it with an expectation-value readout mixes two
different methods from the same paper. The roadmap specified that pairing, and
it is structurally impaired regardless of hyperparameters. This is a genuine,
publishable finding: much QML tutorial code makes the same pairing.

Recorded in the manifest under `encoding_readout_mismatch`.

**Resolution (design D11, user-approved): keep the variational architecture,
switch the encoding.** RY angle encoding places data directly in the Z basis.
Measured on the same validation samples:

| encoding | depth | 2q gates | AUC at random weights |
|---|---|---|---|
| ZZFeatureMap | 38 | 42 | 0.5465 ± 0.0274 |
| **RY angle (D11)** | **16** | **21** | **0.7419 ± 0.1368** |

Better signal at **half the circuit cost** — which also helps the hardware arm.
`feature_map="zz"` is retained so the failure stays reproducible as a reported
result.

## 4f. Re-run under D11 — the encoding fix works

**Reps sweep, angle encoding** (30 steps per configuration, lr 0.2):

| fm | ans | 2q gates | val_acc |
|---|---|---|---|
| 1 | 1 | 7 | 0.8887 |
| **1** | **2** | **14** | **0.9553** |
| 2 | 1 | 14 | 0.8199 |
| 2 | 2 | 21 | 0.8667 |
| 2 | 3 | 28 | 0.9014 |

Every configuration now clears 0.82, against 0.52–0.60 under ZZ. The winner is
also nearly the cheapest. `DEFAULT_FEATURE_MAP_REPS` lowered to 1 to match the
trained weights.

**Training run 6.8 (angle encoding), 20 epochs x 2,000 samples, ~50 min:**

| | ZZ encoding | angle encoding (D11) |
|---|---|---|
| loss | flat 0.987 → 1.004 | 0.517 → 0.436 |
| train accuracy | 0.53 | 0.91 |
| **validation accuracy** | **0.5716** | **0.9560** |

Loss now descends instead of sitting at the origin. Best epoch 13. Test split
untouched (zero reads).

**Cumulative effect on the hardware circuit.** Two-qubit gate count across the
session: 168 raw / 394 transpiled (original ZZ + full) → 42 (D10 linear) → **14**
(D11 angle at the selected reps). At a 0.3% two-qubit error rate the implied
circuit fidelity moves from 0.306 to roughly 0.959 — the difference between an
unreadable hardware arm and a usable one.

## 4g. Transpilation arms (group 8, 6/6)

Two arms against `ibm_marrakesh` (Heron r2):

| arm | depth | 2q gates | size |
|---|---|---|---|
| untranspiled | 16 | 21 | 61 |
| conventional | 54 | 21 | 215 |
| AI (local) | 54 | 21 | 215 |

*(measured at fm=2/ans=2, before the reps default was lowered)*

**Cloud AI transpilation is retired.** IBM returns "AI transpilation on the
cloud is currently not available". The graceful-degradation path (8.4) caught it
as designed. The **local** AI models work — fetched from HuggingFace and run
offline — so the AI arm is live with local passes primary and cloud retained as
fallback.

**Null result with an identified cause.** The two arms are identical
(ratio 1.00 on both depth and two-qubit count). After D10 the circuit already
routes onto heavy-hex at multiplier 1.00, so there are no SWAPs for AI routing
to remove. Under the original `full` entanglement the AI arm would have shown a
large apparent win — but it would have been undoing routing damage we inflicted
ourselves. Fixing the topology first converted a flattering artifact into an
honest finding: **AI transpilation adds nothing when the ansatz topology already
matches the hardware topology.**

## 4h. Shot-noise bridge (group 9, 3/3)

The gate before any QPU time is spent (design D5): does the decision margin
survive sampling? Evaluated on 400 validation samples with the trained weights;
the test split stays sealed.

Exact statevector accuracy **0.9475**. Decision margin `|<Z> - threshold|`:
mean 0.4395, median 0.4521, 10th percentile 0.1210.

| shots | sigma | accuracy | drop vs exact | flipped | within 2 sigma |
|---|---|---|---|---|---|
| 256 | 0.0625 | 0.9394 ± 0.0051 | +0.0081 | 2.1% | 10.5% |
| 1024 | 0.0313 | 0.9434 ± 0.0033 | +0.0041 | 0.8% | 6.0% |
| **4096** | 0.0156 | 0.9469 ± 0.0021 | **+0.0006** | 0.25% | 1.8% |
| 16384 | 0.0078 | 0.9463 ± 0.0018 | +0.0012 | 0.13% | 1.0% |

**PASS.** The median margin (0.452) is roughly **29x** the shot noise at 4,096
shots, so sampling barely perturbs the decision. Any accuracy loss observed on
hardware is therefore attributable to *device* noise rather than shot noise —
which is exactly the attribution D5 exists to make possible.

**Budget lever for group 10.** The drop is negligible well below the planned
shot count: 1,024 shots costs only 0.0041 accuracy and 256 shots only 0.0081.
Against a 600 QPU-second monthly ceiling, dropping from 4,096 to 1,024 shots
buys roughly 4x more samples or arms for the same spend. Worth deciding
deliberately when the cost estimate in task 10.12 is computed.

The module exits non-zero when the margin does not survive, so it functions as
an executable gate rather than advisory output.

## 4i. Hardware campaign harness (group 10: 10.3-10.7, 10.10-10.14)

Built and verified by a dry run that spends nothing. Submission requires an
explicit `--submit`, because 600 QPU-seconds per month is not refundable.

**Dry run against `ibm_marrakesh` (Heron r2, queue 0):**

```
model      : 14 two-qubit gates, depth 13, 24 weights
subset     : 100 samples frozen, 50/50 balance, 56 prototype groups
circuit    : transpiled depth 46, 2q 14      <- routing multiplier 1.00
calibration: mean two-qubit error 0.00192
plan       : declared 2026-08-17T14:27:32Z
```

**Cost estimate:**

| arm | resilience | multiplier | estimate |
|---|---|---|---|
| unmitigated | 0 | x1.0 | 5.3s |
| mitigated | 2 | x6.0 | 29.8s |
| **total** | | | **35.1s (6% of the 600s ceiling)** |

The x6 on the mitigated arm is ZNE's 3 noise factors times 2 twirling variants.
Resilience level 2 is a materially different experiment, not the same run with a
flag set — which is why the cost gate is a hard check rather than bookkeeping.

At 6% of budget the campaign could run ~17 times, so the shot-count trade-off
identified in group 9 does not bind. Staying at 4,096 shots, where sampling
error is negligible (+0.0006 accuracy).

**Fidelity outlook.** Mean two-qubit error 0.00192 on the physical qubits
actually used implies roughly **97.3% circuit fidelity** at 14 gates, before any
mitigation. The original roadmap configuration (394 transpiled gates) would have
given ~0.31. The compounding of D10, D11 and the reps sweep is what makes a
hardware arm viable at all.

**Safety properties, each covered by a test:**

- dry run is the default; `--submit` is required to spend anything
- the evaluation subset is frozen before any result exists; a different seed is
  refused outright
- the analysis plan cannot be re-declared, and must timestamp before the
  earliest job completion
- a submission that would breach the ceiling is withheld, and already-collected
  results are preserved
- unpaired arms refuse to yield a mitigation lift; a surviving arm reports alone
- a subset sample whose prototype group appears in train or validation is
  rejected as a leak

## 4j. Hardware execution — results (tasks 10.8, 10.9)

Submitted 2026-08-17 to `ibm_marrakesh` (Heron r2). Both arms completed.

| arm | job id | status |
|---|---|---|
| unmitigated (resilience 0) | `da1hqpe3kjvs7386osog` | DONE |
| mitigated (resilience 2) | `da1hrq4dedkc73er2hl0` | DONE |

**Three arms on the identical 100 test samples:**

| arm | accuracy | mean \|dev from ideal\| | correlation with ideal | disagreements |
|---|---|---|---|---|
| ideal (statevector) | 0.9800 | — | 1.0000 | — |
| **unmitigated (hardware)** | **0.9800** | 0.0282 | 0.9992 | **0 / 100** |
| mitigated (hardware) | 0.9700 | 0.0182 | 0.9991 | 1 / 100 |

**The unmitigated hardware arm reproduced the ideal simulator exactly** — zero
disagreements across 100 samples at correlation 0.9992. That is the payoff from
driving the circuit to 14 two-qubit gates against a measured 0.19% gate error.

**The mitigation result is subtle.** ZNE *improved the expectation values*: mean
deviation from ideal fell 0.0282 -> 0.0182, a 35% reduction, which is precisely
what it is designed to do. But *accuracy* fell 0.98 -> 0.97 because a single
sample near the threshold flipped. The -0.01 "lift" is one sample in 100; with
56 prototype groups the group-level interval is far wider, so the pre-declared
plan requires reporting this as **inconclusive**, not as "mitigation hurt".

The underlying observation is worth stating in the manuscript: mitigation
improved the continuous quantity it targets while the thresholded metric moved
the other way. When the unmitigated arm already sits at ceiling, mitigation has
no headroom to recover and can only add variance.

### Cost model error — a 13.3x underestimate

| arm | estimated | actual | ratio |
|---|---|---|---|
| unmitigated | 5.3s | **111s** | 20.9x |
| mitigated | 29.8s | **357s** | 12.0x |
| **total** | **35.1s** | **468s** | **13.3x** |

**468 of 600 monthly QPU-seconds consumed (78%), leaving 132s.** The campaign
was predicted to cost 6% of budget and cost 78%.

The budget gate did not fire because the *estimate* was wrong, not the ceiling —
the one failure mode a cost gate must not have, since it grants false confidence
rather than no confidence. The campaign stayed under budget by luck, not by the
guard working.

Recalibrated from the measurement:

| parameter | before | after |
|---|---|---|
| seconds per shot | 1.2e-05 | 2.71e-04 (measured) x 1.3 safety |
| resilience-2 multiplier | 6.0 (3 ZNE factors x 2 twirling) | 3.22 (measured) x 1.3 safety |
| per-PUB overhead | 0.35s | 2.0s |

The 6.0x figure came from multiplying ZNE noise factors by twirling variants;
the provider evidently shares work across them. The same campaign now estimates
752s and would be **refused**. With 132s remaining, only 256 or 512 shots fit a
repeat run this month.

## 4k. Analysis and statistical validation (group 11, 10/10)

Plan ordering verified first: declared 14:27:32Z, earliest job completion
14:42:41Z. The plan genuinely predates the results.

**Accuracy with group-level intervals (56 prototype groups behind 100 samples):**

| arm | accuracy | 95% CI | balanced acc | F1 | AUC |
|---|---|---|---|---|---|
| ideal | 0.9800 | [0.9485, 1.0000] | 0.9800 | 0.9804 | 0.9868 |
| unmitigated | 0.9800 | [0.9485, 1.0000] | 0.9800 | 0.9804 | 0.9856 |
| mitigated | 0.9700 | [0.9333, 1.0000] | 0.9700 | 0.9703 | 0.9840 |

**All three paired comparisons are INCONCLUSIVE**, and that is the correct
scientific outcome rather than a disappointment:

| comparison | difference | 95% CI | p |
|---|---|---|---|
| unmitigated vs ideal | +0.0000 | [0.0000, 0.0000] | 1.0000 |
| mitigated vs ideal | -0.0100 | [-0.0326, 0.0000] | 0.7275 |
| mitigated vs unmitigated | -0.0100 | [-0.0326, 0.0000] | 0.7275 |

Every interval spans zero. With 56 independent prototype groups, a one-sample
difference cannot be distinguished from noise. Design D7 predicted exactly this
and the pre-declared plan committed to reporting it as inconclusive — the
alternative, a per-image bootstrap, would have produced intervals roughly 4.5x
narrower and might have manufactured a "significant" 1% regression out of a
single flipped sample.

**Transpilation (tasks 11.7, 11.8).** Only the conventional arm was executed on
hardware, so accuracy cannot be compared across transpilation arms; this is
stated explicitly rather than glossed. Circuit-level metrics are reported for
both and are identical (ratio 1.00). Calibration-implied circuit fidelity at 14
two-qubit gates and 0.19% gate error is ~0.973, consistent with the observed
zero disagreements.

**Figures and tables (task 11.10)** regenerate from recorded artifacts alone:
`manuscript/figures/{ideal_vs_hardware,accuracy_intervals,training_curve}.png`
and `manuscript/tables.md`.

## 4l. Reproducibility package (group 12, 7/7)

One command — `python -m qml_colon.reproduce --all` — rebuilds every figure and
table from recorded artifacts, validates provenance in both directions, traces
manuscript claims, and checks the environment against the pins. It exits
non-zero on any failure, so it functions as a gate.

```
[regenerate]  4 output(s) rebuilt
[manifest]    every entry resolves; every artifact is recorded
[claims]      hardware numbers trace to job ids
              ['da1hqpe3kjvs7386osog', 'da1hrq4dedkc73er2hl0']
[environment] all pinned dependencies match
PASS
```

**Bidirectional manifest validation found three real gaps** the forward-only
check had missed: `shot_noise.json`, `cost_ledger.json` and `checkpoint.pt` were
all on disk with no manifest entry. Recorded.

**A test had polluted the production manifest.** The `shot_noise` entry pointed
at a **pytest temp directory**: the test redirected `output_path` but not the
manifest write, so a production provenance record pointed at a path that would
be reaped. Root cause was that `run()` always wrote to the default manifest.
Fixed by making the manifest path redirectable, and a regression test now
asserts no artifact resolves outside the repository.

**That regression test immediately caught the same bug in a second module.**
`figures.run(output_dir=...)` had the identical defect — files redirected,
manifest not. Fixed the same way. Two instances of one mistake, the second
found by the guard written for the first.

**Claim traceability** is deliberately blunt: any number with two or more
decimals in the manuscript must appear in a recorded artifact, with rounding
tolerance so prose may quote 0.98 for a recorded 0.9800. It is designed to catch
numbers typed from memory, which is the failure mode that matters.

## 4m. Manuscript draft (group 13: 13.1-13.4)

`manuscript/manuscript.md` drafted with Abstract, Introduction, Methods,
Results, Discussion, Limitations and Reproducibility, plus six figures and three
generated tables. Every quantitative claim traces to a recorded artifact.

**Cost audit is a first-class section**, not an appendix. `cost_audit.json` was
created as a recorded artifact so the estimate-vs-actual figures, the
recalibration parameters and the 394 -> 42 -> 14 gate progression are traceable
like any other result.

**Figures** (all regenerate from artifacts alone):

| file | content |
|---|---|
| `circuit_cost.png` | two-qubit gates and implied fidelity across the three design corrections |
| `training_curve.png` | loss and accuracy per epoch, selected epoch marked |
| `shot_noise.png` | accuracy versus shot count; margin against shot noise |
| `ideal_vs_hardware.png` | per-sample hardware versus ideal, and deviations |
| `accuracy_intervals.png` | accuracy per arm with group-level intervals |
| `cost_audit.png` | estimated versus actual QPU cost, and budget consumed |

**Traceability found two checker gaps, not manuscript errors.** Ten numbers were
initially flagged untraceable. All were genuinely recorded, in
`cost_audit.json` and in the manifest — neither of which the checker was
reading. Two fixes: the manifest is now a claim source (it is the record of
every stage's evidence), and a recorded fraction now backs the same quantity
stated as a percentage. A third gap: JSON drops trailing zeros, so a recorded
`752.4` did not match a claim of `752.40`. Claims are now scanned strictly
(2+ decimals) while sources are scanned permissively.

**The advantage-claim audit caught a real error in the draft.** The manuscript
twice asserted "classical baselines match or exceed the quantum model". The
recorded numbers say otherwise: quantum 0.9800 on the 100-sample hardware subset
against classical 0.9790 on the full test split. The claim was unsupported —
and conveniently self-deprecating, which is its own kind of inaccuracy. Both
statements were rewritten to say what is true: the figures are measured on
different sample sets, their group-level intervals overlap, and the numerical
ordering is not evidence of anything.

## 5. Blockers resolved

### IBM Quantum access (task 1.5)

Key supplied by the user, stored in gitignored `credentials.local.toml`.

*First attempt failed.* Direct IBM Cloud API probing separated the two possible
causes: IAM token exchange returned **200 (key valid)**, but the account had
**zero resource instances** — no Qiskit Runtime service instance existed. The
provider's own message (`'No matching instances found for the following
filters: .'`) reads like a filter bug rather than missing setup, so the tool now
detects this case and says so directly.

*Gap found:* outside a git repository, `secretscan`'s fallback walk did not
honour `.gitignore`, so it would have flagged the very file designed to hold the
key. Added an explicit skip list for credential-local files.

After the user created a free instance:

| device | qubits | family / rev | queue |
|---|---|---|---|
| ibm_fez | 156 | Heron r2 | 24,874 |
| ibm_kingston | 156 | Heron r2 | 7 |
| **ibm_marrakesh** | 156 | Heron r2 | **0** |

Two results worth keeping. **`ibm_montecarlo` does not exist on the account** —
the roadmap's named backend is confirmed fictional, vindicating D6. And the
queue spread is **four orders of magnitude**, which makes least-busy selection
materially important rather than cosmetic.

**Assumption A1 resolved:** IBM Quantum Open Plan, ~600 QPU-seconds/month.
Recorded in the manifest under `ibm_account` and `qpu_budget`. Consequence:
resilience level 2 multiplies shot cost via ZNE, so the cost estimate in task
10.12 is a hard gate, not a formality.

### CUDA (task 3.1)

The user's first install went into **global Python, not the project venv** —
diagnosed from pip citing `qiskit-ibm-runtime==0.49.0`, a pin already superseded
by 0.45.1 in the venv. Reinstalled `torch 2.13.0+cu130` into `.venv`;
`torch.cuda.is_available()` is now `True` there.

Channels were verified rather than guessed: `cu130` and `cu126` both carry
torch 2.13.0 with torchvision 0.28.0. **`cu128` tops out at torch 2.11.0 and
`cu129` at 2.9.0** — using either would break the pin.

`--force-reinstall` dragged networkx to 3.6.1, breaking
`qiskit-ibm-transpiler`'s hard `networkx==2.8.5` pin; restored.

`versioncheck` was extended to accept a PEP 440 local build tag (`+cu130`)
against a bare pin while surfacing the variant, since the CUDA and CPU builds
are both torch 2.13.0 but differ in device availability and numerics.

Guidance written to `docs/cuda-setup.md`, which separates the two GPU questions:
PyTorch CUDA (worth doing, native Windows) versus `qiskit-aer-gpu` under WSL2
(expected to lose at 8 qubits; only worth it to publish the negative result).

---

## 6. Known issues carried forward

**`qiskit-ibm-transpiler 0.18.0` cannot import against qiskit 2.5.2.** It
declares `qiskit>=1.4.2,<3.0.0` but imports
`qiskit.synthesis.linear.linear_matrix_utils`, a private path qiskit 2.5.2
removed (the function now lives at package level). Upstream packaging bug.

Affects task 8.2 (AI transpilation) only. Options when we get there: pin qiskit
to 2.4.x — which matches the roadmap's stated `qiskit~=2.4` — or shim the
import, or let the AI arm degrade to unavailable, which spec 8.4 already
provides for. Leaning toward the 2.4.x pin.

~~**Two-qubit gate count (168)**~~ — resolved to 42 via linear entanglement
(design D10); see group 4.

**Explained variance 50.31%** — not a defect, and no longer a suspected
bottleneck: classical baselines reach 96–98% on these same 8 components. Still
worth stating in Methods as a ceiling on what any model can discriminate.

**6.8 must be re-run** under the D11 angle encoding. The recorded run used
ZZFeatureMap and did not converge; its weights artifact is superseded.

**6.5 / 6.6 (WSL GPU arm)** remain deferred. Beyond the missing Windows wheel,
training uses `qiskit.primitives.StatevectorEstimator` — the reference
primitive, which has no GPU support on any platform — so a WSL install alone
would change nothing without also swapping the estimator. Measured: Aer's CPU
estimator is 3.7x faster on forward but 1.5x *slower* on backward, and backward
is ~98% of training cost, so the current choice is correct.

---

## 7. Commands

All commands use the project venv. **Never bare `python.exe` from the home
directory** — two installs went to global Python this session, each time
detectable by pip citing pin versions that did not match the venv.

```powershell
.venv\Scripts\python.exe check.py                          # scan + lint + versions + tests
.venv\Scripts\python.exe -m qml_colon.versioncheck         # pinned deps
.venv\Scripts\python.exe -m qml_colon.secretscan           # committed credentials

.venv\Scripts\python.exe -m qml_colon.data.pipeline        # ingest -> group -> freeze split
.venv\Scripts\python.exe -m qml_colon.features.pipeline    # extract -> reduce -> scale

.venv\Scripts\python.exe -m qml_colon.training.benchmark   # simulator throughput + GPU gate
.venv\Scripts\python.exe -m qml_colon.training.tuning      # reps sweep (6.7)
.venv\Scripts\python.exe -m qml_colon.training.pipeline    # full training (6.8)

.venv\Scripts\python.exe -m qml_colon.analysis.baselines   # classical control arms
.venv\Scripts\python.exe -m qml_colon.analysis.shot_noise  # shot-noise gate (exits 1 on fail)
.venv\Scripts\python.exe -m qml_colon.hardware.campaign    # DRY RUN, spends nothing
.venv\Scripts\python.exe -m qml_colon.hardware.campaign --submit   # spends QPU time
.venv\Scripts\python.exe -m qml_colon.hardware.backends    # enumerate IBM devices
```

Artifacts land in `artifacts/` (gitignored); provenance in
`artifacts/manifest/manifest.json`.

**Key artifacts**

| path | contents |
|---|---|
| `artifacts/data/split.json` | frozen group-disjoint split (immutable) |
| `artifacts/features/quantum_features.npy` | (10000, 8) in `[0, pi]` |
| `artifacts/features/quantum_groups.npy` | prototype group per image, for D7 statistics |
| `artifacts/training/quantum_weights.npy` | 24 trained weights, best-validation epoch |
| `artifacts/training/metrics.json` | per-epoch loss and accuracy |
| `artifacts/analysis/baselines.json` | classical arms with group-level CIs |
| `artifacts/analysis/reps_sweep.json` | full sweep, winners and losers |
| `artifacts/benchmarks/simulator.json` | CPU throughput, keyed by circuit signature |
| `artifacts/analysis/shot_noise.json` | shot-noise sweep and margin verdict |
| `artifacts/analysis/evaluation_subset.json` | frozen 100-sample hardware subset |
| `artifacts/analysis/analysis_plan.json` | pre-declared arms, metric, threshold |
| `artifacts/hardware/campaign.json` | job records, expectations, calibration |
| `artifacts/hardware/cost_ledger.json` | cumulative QPU seconds against the ceiling |

## 8. Next

**Group 9 — shot-noise bridge (unblocked).** Evaluate the trained weights on a
shot-based simulator at the shot count group 10 will use, and confirm the
decision margin survives sampling. The last cheap check before spending Open
Plan QPU seconds; catching margin collapse here costs nothing, catching it on
hardware costs the monthly budget.

**Group 10 — hardware execution.** Backend resolution and pinned-name validation
(10.1/10.2) are already done. Remaining: calibration snapshots, the frozen
evaluation subset, PUB construction, matched resilience-0 and resilience-2 arms,
job provenance, cost accounting against the 600 second/month ceiling, and the
pre-declared analysis plan.

**Groups 11–13.** Analysis and statistical validation, the reproducibility
package, and the manuscript.

**Deferred.** 6.5 / 6.6 — the WSL GPU arm. Worth doing only to publish the
negative result; see §6 for why it would change nothing functionally.

### Open questions for the write-up

- The quantum model's **test** accuracy is still unmeasured by design. Until
  group 11 runs, no quantum-versus-classical claim can be made.
- With ~77 test groups, group-level intervals are wide (~±2.5 pp). If the
  quantum and classical arms land within a couple of points of each other, the
  honest conclusion may be "inconclusive" rather than a ranking — the evaluation
  spec already requires that outcome to be reported as such.
- The cheapest swept configuration (7 two-qubit gates, val 0.8887) is a fallback
  if QPU budget gets tight in group 10.

---

# Session Log — 2026-10-05 (external validation sprint)

Context: the mentor's objection is that LC25000 is a leaky dataset and
publishing on it costs more effort than it saves. Five days available. Decision
taken: **keep the LC25000 result and add NCT-CRC as an external validation arm**
rather than migrate the data layer. The LC25000 pipeline is untouched —
everything below is additive, and all 265 pre-existing tests still pass.

## 9. NCT-CRC external validation — Day 1

### 9.1 Why this dataset

| | LC25000 (existing) | NCT-CRC (new) |
|---|---|---|
| Source | 500 tiles, augmented ×20 | 86 slides, 100k tiles |
| Patient split | not possible | **published, patient-disjoint** |
| Our split | group-disjoint by prototype | authors' train/test boundary |
| Test set | 2,000 images, ~77 groups | `CRC-VAL-HE-7K`, 1,974 images |
| Leakage risk | high without grouping | none across the published boundary |

`NCT-CRC-HE-100K` becomes the training pool, `CRC-VAL-HE-7K` the test set. The
two come from **disjoint patient cohorts**, which is the entire reason for the
exercise: it is an external-cohort generalisation result, not another internal
split.

Binary task, to match the existing one: `TUM` (colorectal adenocarcinoma
epithelium) versus `NORM` (normal colon mucosa). The other seven tissue classes
are not extracted.

### 9.2 Verified counts — and a correction

Counted from each archive's own central directory, not from the paper:

| Set | TUM | NORM | Total |
|---|---|---|---|
| `CRC-VAL-HE-7K` (test) | **1,233** | **741** | **1,974** |
| `NCT-CRC-HE-100K` (train) | 14,317 (unverified) | 8,763 (unverified) | 23,080 |

**Correction to an earlier figure in this session.** I first wrote the test set
as TUM 1,235 / NORM 741, carried from the literature. The archive contains
1,233 TUM `.tif` files. The constant in `nct_crc.py` is now the counted value,
and `EXPECTED_VERIFIED` names which figures have actually been checked against
an archive — the training counts are still from the paper and get verified when
that archive extracts.

This matters beyond tidiness: `ingest_set(strict=True)` refuses to load when the
count disagrees, so a wrong constant is a hard stop, not a silent drift.
**[Corrected 2026-10-07: this was false when written. Strict mode printed a NOTE
and continued; the actual guard was `scripts/nct_count_archive.py`. Strict mode
now fails the stage — see §19.]**

Majority-class rate on the test set is **0.6246** (always-TUM). Accuracy alone
would make a degenerate classifier look passable, which is why the gate below
uses balanced accuracy.

### 9.3 No patient identifiers are distributed

Filenames look like `TUM-TCGA-YYKLKLPC.tif`. `TCGA` is a constant literal in all
7,180 entries — a source label, not a patient ID; the trailing block is an
opaque per-tile code. There is therefore **no way to group tiles by patient
within** either archive.

Consequence, recorded honestly rather than papered over:

- Across the published boundary, patient disjointness holds — that is the
  authors' guarantee and the one the external-validation claim rests on.
- Within the training pool, the train/validation split is **one group per
  image**. Tiles from the same slide can land on both sides, so the *validation*
  score is optimistic in the same way LC25000's would be.
- The **test** score is the one that carries the claim, and it is clean.

`split.grouping_method` records `one-group-per-image (no patient IDs
distributed)` so the limitation travels with the artifact into the manifest.

### 9.4 What was built (all additive)

| Module | Size | Purpose |
|---|---|---|
| `data/nct_crc.py` | 425 lines | Selective TUM/NORM extraction, ingest, split, validation |
| `data/fetch.py` | 277 lines | Resumable segmented downloader with MD5 verification |
| `features/nct_pipeline.py` | 161 lines | Features — reuses `extract`/`reduce` **unchanged** |
| `analysis/nct_gate.py` | 211 lines | Day-1 go/no-go with a pre-declared rule |
| `nct_validation.py` | 126 lines | One-command driver; the gate is a hard stop |
| `scripts/nct_count_archive.py` | 66 lines | Count archive contents without extracting |
| `tests/test_nct_crc.py` | 19 tests | Split logic against synthetic records |
| `tests/test_nct_gate.py` | 15 tests | The decision rule and its boundary |
| `tests/test_fetch.py` | 29 tests | Segment coverage, assembly guards, MD5 |

`analysis/baselines.py` gained an `artifact_prefix` parameter (default `""`) so
the same three control arms run against the `nct_`-namespaced artifacts. No
second copy of the baseline code exists, and the LC25000 call site is unchanged.

Artifacts land in `artifacts/nct/`, never overwriting the LC25000 run.

### 9.5 The feature pipeline is reused, not rebuilt

Same frozen ResNet18, same PCA to 8 components, same MinMax to `[0, π]`, PCA
fitted on NCT training rows only. This is deliberate: altering the
representation for the second dataset would make the two results incomparable,
and the comparison is the point.

A convenient property of this dataset — the tiles are **224×224 RGB**, exactly
ResNet18's native input, so no resize happens (LC25000's 768×768 images are
downsampled). Verified on real files: `mode=RGB size=(224, 224)`, uint8.

Smoke-tested on 64 real TIFFs through the unmodified extractor:
`(64, 512) float32` on `cuda`, all finite. **The extractor needed no change for
TIFF input.**

### 9.6 The Day-1 gate — declared before the numbers existed

`analysis/nct_gate.py`:

- **Metric:** balanced accuracy (not accuracy — see the 0.6246 majority rate)
- **Threshold:** **0.85**, best of the three classical arms
- **Evaluated on:** the 1,974-image patient-disjoint holdout
- **PASS** → train the quantum arm (Day 2)
- **STOP** → write it up as a negative transfer result; do not spend Day 2

Rationale, as recorded in the module: below 0.85 the 8-component representation
does not separate TUM from NORM well enough on patient-disjoint data for a
quantum-versus-classical comparison to carry information.

The exit code distinguishes the three outcomes: `0` pass, `2` clean stop,
`1` could not be evaluated. A STOP returns a decision record rather than raising
— it is a result to report, not a crash. Arms at or below 0.55 balanced accuracy
are flagged as degenerate even when another arm clears the bar.

### 9.7 Download — single stream was 5× too slow

Measured 0.68 MB/s on a single `curl` connection: **4.6 hours** for the 11.69 GB
training archive. My earlier 15–20 minute estimate was wrong by an order of
magnitude.

Zenodo does honour range requests (`Accept-Ranges: bytes`, verified 206 response
with `Content-Range ... /11690284003`). `data/fetch.py` fetches 8 ranges
concurrently: **3.3 MB/s, ETA ~58 min.** Each segment is its own part file, so
an interruption resumes per segment rather than from zero, and the assembled
file is MD5-checked against the published digest before use.

`CRC-VAL-HE-7K.zip` verified in full:
`md5 2fd1651b4f94ebd818ebf90ad2b6ce06`, 800,276,929 bytes, 7,180 files.

Minor waste: 304 MB from the aborted single-stream run was seeded into
`.parts-NCT-CRC-HE-100K` while the module expects `.parts-NCT-CRC-HE-100K.zip`,
so it was not reused. Worth ~90 seconds at the new rate; not worth restarting a
working download to reclaim.

### 9.8 Status

- [x] Test archive downloaded, MD5 verified, TUM/NORM extracted
- [x] Ingest verified against the archive on real data — 1,974 records
- [x] Feature extraction verified on real TIFFs, on CUDA
- [x] Gate written with the rule pre-declared
- [x] 327 tests pass (265 pre-existing + 62 new), ruff clean
- [ ] Training archive downloading (~58 min)
- [ ] Full feature pass (~4.4 min for 25,054 images)
- [ ] **Run the gate**

### 9.9 Plan

| Day | Work |
|---|---|
| 1 (today) | Download, ingest, features, **gate** |
| 2 | Quantum training + analysis + figures, if the gate passes |
| 3 | Fold into manuscript and study docs |
| 4–5 | Presentation prep; hard freeze on new work |

### 9.10 Commands

```bash
# fetch (resumable; safe to re-run)
python -m qml_colon.data.fetch

# ingest + split
python -m qml_colon.data.nct_crc

# features -> artifacts/nct/
python -m qml_colon.features.nct_pipeline

# the Day-1 gate: exit 0 = proceed, 2 = stop, 1 = could not evaluate
python -m qml_colon.analysis.nct_gate
```

### 9.11 Open risks

- **Training counts unverified.** 14,317 / 8,763 come from the paper. If the
  archive disagrees, `ingest_set(strict=True)` stops the run **[corrected
  2026-10-07: it did not at the time — see §19]**; fixing it is a
  one-line constant change, as it was for the test set.
- **Validation score will be optimistic.** No patient grouping is possible
  within the training pool (§9.3). Model selection may be mildly over-fitted to
  slide-level texture. The test score is unaffected.
- **The gate may fail.** 8 PCA components of an ImageNet-pretrained backbone
  transferring to a different scanner, stain protocol and cohort is a real
  question, not a formality. A STOP is a publishable finding and the plan treats
  it as one.

---

## 10. NCT-CRC Day-1 gate — **PASSED**

Both archives downloaded and verified:

| Archive | Size | MD5 | Verified |
|---|---|---|---|
| `CRC-VAL-HE-7K.zip` | 800,276,929 B | `2fd1651b4f94ebd818ebf90ad2b6ce06` | full |
| `NCT-CRC-HE-100K.zip` | 11,690,284,003 B | `6fd702d11df6292bc054397ae038a464` | full |

11.69 GB in **30.9 min at 6.31 MB/s average** over 8 segments — against 0.68 MB/s
measured on a single connection, a 9× speedup. Both published digests are now
pinned in full in `fetch.py`; a 16-hex-character prefix would match a corrupt
file on its first half.

### 10.1 Archive counts — training figures confirmed

```
NCT-CRC-HE-100K  (11.69 GB)
  NORM      8763  matches EXPECTED
  TUM      14317  matches EXPECTED
  total    23080
```

So only the **test** constant had been wrong (1,235 → 1,233, §9.2). Both sets
are now counted from their archives and `EXPECTED_VERIFIED` lists both.

### 10.2 The split

| split | n | TUM |
|---|---|---|
| train | 19,618 | 62.0% |
| validation | 3,462 | 62.0% |
| **test** | **1,974** | **62.5%** |

25,054 images total. Validation is exactly 15% of the 23,080-image training
pool, stratified. The test split is the authors' `CRC-VAL-HE-7K` untouched.
Split manifest hash `cdb843fb0ae4`.

### 10.3 Features

Feature extraction over all 25,054 images on the RTX 4060, through the
**unmodified** `features.extract`: `(25054, 512)` on `cuda`.

PCA to 8 components, fitted on the 19,618 training rows only:

| | LC25000 | NCT-CRC |
|---|---|---|
| Explained variance (8 components) | 0.5031 | **0.4847** |
| Fit samples | 7,116 | 19,618 |
| Values clipped to `[0, π]` | 23 | 14 |

The two datasets compress almost identically — 8 components capture roughly half
the ResNet18 variance in both. Feature artifact hash `e42f9c19d6b5`.

### 10.4 The gate result

```
  rule (pre-declared): best classical balanced_accuracy >= 0.85
  evaluated on:        1974 CRC-VAL-HE-7K images
  majority-class rate: 0.6246

    logistic_regression      0.9379  <-- best
    mlp                      0.9251
    svm_rbf                  0.9175

  best 95% CI: [0.9258, 0.9488]

  VERDICT: PASS -- proceed to the quantum arm (Day 2).
```

Full table on the patient-disjoint holdout:

| arm | accuracy | 95% CI | balanced acc | F1 | ROC-AUC |
|---|---|---|---|---|---|
| logistic_regression | 0.9412 | [0.9301, 0.9509] | **0.9379** | 0.9529 | 0.9815 |
| mlp | 0.9326 | [0.9220, 0.9433] | 0.9251 | 0.9466 | 0.9766 |
| svm_rbf | 0.9225 | [0.9108, 0.9341] | 0.9175 | 0.9379 | 0.9756 |

Exit code 0. Decision recorded in `artifacts/nct/gate.json`.

### 10.5 What this result means

**The representation transfers across cohorts.** A frozen ImageNet-pretrained
ResNet18 compressed to 8 principal components separates tumour from normal
colonic mucosa at 0.9379 balanced accuracy on **different patients, a different
institution, a different scanner and a different staining batch**. This is the
claim LC25000 alone could not support, and it was a genuinely open question
going in — the gate existed precisely because the answer could have been no.

Two observations worth putting in the write-up:

1. **The numbers drop, as they should.** Best classical balanced accuracy is
   0.9379 on NCT-CRC versus 0.9790 accuracy on the LC25000 group-disjoint test
   split. That ~4-point gap is the measurable cost of crossing cohorts, and its
   existence is evidence the external set is doing real work rather than being a
   second sample of the same distribution.

2. **The ranking flips.** SVM was the strongest arm on LC25000; logistic
   regression is strongest here, and SVM is now weakest. Relative baseline
   ordering is not stable across domains, which is a caution against reading
   much into small gaps between arms on any single dataset — the same caution
   that applies to any quantum-versus-classical gap we report.

Both arms of the project are now live: an internal leakage-controlled result and
an external cross-cohort one.

### 10.6 Two defects found and fixed

**(a) `Interval` is not subscriptable.** My gate `report()` indexed the
confidence interval as `interval[0]`, but `metrics.Interval` is a dataclass with
`.low` / `.high`. The gate crashed *after* writing `baselines.json` — so no
measurement was lost, but the pipeline exited 1 (error) where it should have
exited 0 (pass). Fixed to use `as_row()`, with three regression tests, including
one asserting the interval actually renders.

The gate now also states explicitly when the interval **straddles** the
threshold — point estimate above, lower bound below — rather than reporting a
bare pass. Not triggered by this result (0.9258 > 0.85), but a gate that can
only say "pass" is not measuring evidence.

**(b) A provenance note that was false on the new dataset.**
`metrics.results_table()` unconditionally printed:

> *Intervals are percentile bootstrap over prototype GROUPS, not images
> (design D7): augmented siblings are not independent observations.*

On NCT-CRC every image is its own group, so the bootstrap is an ordinary
image-level bootstrap and there are no augmented siblings. The footer now
reports whichever is actually true, chosen from `n_groups < n_samples`. This is
the kind of error that would have survived into the manuscript as a claim about
rigour the code was not providing.

### 10.7 Status

- [x] Both archives downloaded and MD5-verified in full
- [x] Counts confirmed against both archives
- [x] Split built: 19,618 / 3,462 / 1,974, test boundary preserved
- [x] Features extracted on all 25,054 images, pipeline unmodified
- [x] **Gate PASSED** — 0.9379 balanced accuracy, CI [0.9258, 0.9488]
- [x] 330 tests pass, ruff clean across `src/ tests/ scripts/`
- [x] Secret scan clean; manifest and claim traceability still validate
- [ ] Quantum arm training on NCT-CRC (running, ~50 min expected)
- [ ] Paired quantum-versus-classical comparison on the external cohort
- [ ] Fold into manuscript and `09-results.md`

---

## 11. The quantum arm on NCT-CRC — diagnosis before conclusion

### 11.1 The pre-declared run plateaued

Running `nct_validation --train` with the configuration unchanged from LC25000
(20 epochs x 2,000 samples, batch 32, lr 0.2, unweighted MSE, promotion on raw
validation accuracy):

| epoch | loss | train acc | val acc |
|---|---|---|---|
| 0 | 0.9345 | 0.6270 | 0.6973 |
| 1 | 0.8206 | 0.6770 | 0.6967 |
| 2 | 0.7757 | 0.7045 | 0.7057 |
| 3 | 0.8057 | 0.6915 | 0.6831 |
| 4 | 0.8038 | 0.6915 | 0.7057 |
| 5 | 0.8176 | 0.6810 | 0.7048 |
| 6 | 0.8465 | 0.6585 | 0.6860 |
| 7 | 0.7809 | 0.7005 | **0.7077** |
| 8 | 0.7867 | 0.6910 | 0.6863 |
| 9 | 0.8073 | 0.6825 | 0.6993 |
| 10 | 0.7966 | 0.6975 | 0.6999 |

Flat near 0.70 against a 0.6246 majority-class rate, with the loss oscillating
rather than descending after epoch 2. On LC25000 the same configuration was at
0.9440 by **epoch 0**, so this is a different regime, not slower progress along
the same path.

### 11.2 First hypothesis, and why it was wrong

The obvious explanation was threshold placement: the decision rule is
`<Z_0> > 0`, natural for a balanced problem, and NCT-CRC is 62.5% TUM. A probe
on the epoch-2 checkpoint settled it in seconds:

| measurement | value |
|---|---|
| fraction of samples scoring above 0 | 0.6362 |
| class prior (TUM) | 0.6388 |
| balanced accuracy at threshold 0 | 0.7109 |
| balanced accuracy at calibrated +0.1441 | 0.7292 |
| **ROC-AUC** | **0.7782** |

The fraction above zero matched the class prior almost exactly — the threshold
was already well placed — and calibration bought two points. **The weakness was
in the ranking, not the boundary.** Hypothesis rejected on measurement.

### 11.3 The decisive comparison: the same circuit on LC25000

The circuit is identical in both arms — 8 qubits, 24 weights, 14 two-qubit
gates, depth 13, observable `Z_0`. Evaluating the **LC25000-trained** weights on
LC25000 validation:

| | LC25000 validation | NCT-CRC validation (epoch-2) |
|---|---|---|
| n | 1,410 | 3,462 |
| class prior | 0.5262 | 0.6388 |
| `<Z_0>` mean | **−0.0112** | **+0.1922** |
| `<Z_0>` min / max | −0.9742 / +0.8831 | −0.6529 / +0.9599 |
| accuracy @ 0 | 0.9560 | 0.6973 |
| balanced accuracy @ 0 | 0.9558 | 0.7109 |
| **ROC-AUC** | **0.9926** | **0.7782** |

**This rules out the two easy explanations.**

- **Not circuit capacity.** The same 24 parameters reach ROC-AUC 0.9926 on
  LC25000. Whatever limits the NCT arm, it is not expressivity.
- **Not the features.** The three classical arms reach ROC-AUC 0.9756–0.9815 on
  the *same* NCT 8 components. The signal is present and separable.

What differs is the **output distribution**. On LC25000, `<Z_0>` is centred at
−0.011 and uses nearly the full `[-1, 1]` range. On NCT-CRC it is displaced to
+0.192 with the negative half compressed to −0.65. That displacement is not
incidental: it is what unweighted MSE against targets in `{-1, +1}` does on an
imbalanced split.

### 11.4 The mechanism, stated exactly

Targets map labels `{0, 1}` to `{-1, +1}`, and the loss is `MSE(<Z_0>, target)`.
For majority fraction `p`, the loss-minimising **constant** predictor is:

```
argmin_c  p(c − 1)² + (1 − p)(c + 1)²   =>   c* = 2p − 1
```

| dataset | `p` | `c*` | decision threshold |
|---|---|---|---|
| LC25000 | 0.526 | +0.053 | 0.0 |
| NCT-CRC | 0.625 | **+0.250** | 0.0 |

So on NCT-CRC the loss pulls every output toward +0.25 before a single feature
is considered, while the decision boundary stays at 0. Predicted mean +0.250;
**measured mean +0.192.** The model is fighting its own objective.

On LC25000 `c* = +0.053` — close enough to zero that the effect is invisible,
which is exactly why this never surfaced in the original arm.

### 11.5 The correction, declared before it was run

Design decision **D13**. Inverse-frequency class weights, normalised to mean 1:

| | NORM | TUM |
|---|---|---|
| train count | 7,357 | 12,261 |
| weight | 1.25 | 0.75 |

Normalisation to mean 1 matters: without it the loss scale changes and the
weighted arm would also be a different-effective-learning-rate arm, confounding
the comparison. With these weights the constant-predictor optimum moves to
**exactly 0.0**, which is where the threshold sits — verified algebraically in
`tests/test_class_weighting.py` for several imbalance ratios.

Two further changes, both opt-in and both default-off so LC25000 is untouched:

- `selection_metric` — `accuracy` (default, as LC25000 used),
  `balanced_accuracy`, or `roc_auc`. Promoting on raw accuracy under 62/38
  rewards majority prediction and would partly undo the weighting.
- Balanced accuracy and ROC-AUC are now recorded **every epoch**. They cost
  nothing — the validation outputs already exist — and AUC is the only one of
  the three independent of both the threshold and the class balance.

### 11.6 What this does and does not promise

Weighting fixes a demonstrated bias in the objective. It does **not** directly
improve ranking, and ranking is where the gap is: AUC is invariant to both
thresholds and class weights applied post hoc. The weighted run tests whether
the displaced objective was *also* distorting the optimisation path.

If the weighted arm's AUC stays near 0.78, the conclusion is that this circuit
under-fits this cohort under the training budget available — a reportable
finding about the method's limits, recorded as such rather than tuned away.
Both arms are reported either way.

### 11.7 A provenance defect found on the way

`training/pipeline.py` had been parameterised with an `artifact_prefix`, but
`training/loop.py` had not — and `loop.py` records `training_simulator`,
`training_seeds` and `training_config` under fixed names at training **start**.
Launching the NCT run therefore **overwrote the LC25000 `training_config` entry**
in the shared manifest: it read `budget_hours: 12.0` where the LC25000 run used
4.0.

Nothing was lost — the authoritative values survive inside
`training_run.train_config` — but the provenance record was silently describing
the wrong run, which is precisely the failure the manifest exists to prevent.

Fixed by threading the prefix into `train()`. `tests/test_artifact_namespacing.py`
adds 14 tests that parse each module's source and assert every `record_entry` /
`record_artifact` call uses an f-string carrying the prefix — checking the
invariant directly rather than by running a 65-minute job to discover a
collision. One of them asserts `training_config` still matches the
`training_run` it describes.

The manifest restore was deliberately **deferred** until the training process
released the file: editing it mid-run would have been lost on the job's own
save.

---

## 12. The quantum arm collapses on the external cohort

### 12.1 A disclosure about the order these were done in

The test split was opened for **diagnosis** at the epoch-11 checkpoint, before
the pre-declared run had finished. That is a deviation from the discipline used
on LC25000, where test was read once at evaluation, and it must be visible
rather than tidied away.

What protects the result:

- The class-weighted arm (**D13**) and the `selection_metric` option were
  specified, implemented, tested and written into the design-decision record
  **before** any test number was computed. The reasoning was the measured
  `+0.25` loss bias and the validation plateau — nothing from the test split.
- Threshold calibration is fitted on **validation** only; a test-fitted
  threshold is refused by construction and by test.
- **No configuration is changed on the basis of what follows.** The weighted
  arm runs exactly as already declared.

Anything tuned after this point would be test-informed, and nothing is.

### 12.2 The measurement

Epoch-11 weights, evaluated on the sealed `CRC-VAL-HE-7K` split (1,974 images):

| arm | validation AUC | **test AUC** | drop |
|---|---|---|---|
| **quantum (epoch 11)** | 0.7715 | **0.5039** | **0.2677** |
| logistic regression | 0.9789 | 0.9815 | −0.0025 |
| SVM (RBF) | 0.9880 | 0.9756 | +0.0124 |
| MLP | 0.9870 | 0.9766 | +0.0104 |

The quantum arm is **at chance** on the external cohort — balanced accuracy
0.4954, AUC 0.5039 — while the three classical arms trained on the *same* rows
and consuming the *same* 8 features lose essentially nothing.

Threshold calibration cannot rescue it, and that is the point of reporting AUC:
0.5039 means there is no ranking to threshold.

| rule | accuracy | balanced accuracy |
|---|---|---|
| `<Z_0> > 0` (pre-declared) | 0.5193 | 0.4954 |
| `<Z_0> > +0.0741` (validation-calibrated) | 0.4904 | 0.4957 |

### 12.3 What it is not

**Not validation leakage.** The obvious suspect was the one-group-per-image
train/validation division (§9.3): tiles from one slide on both sides. But the
classical arms share that division exactly, and their validation-to-test drop is
between −0.003 and +0.012. Validation is a fair proxy for test *for them*. A
leaky split cannot explain a collapse in one arm only.

**Not the features.** The classical arms reach 0.976–0.982 test AUC on the same
8 components. The signal transfers.

**Not circuit capacity.** The identical circuit — 8 qubits, 24 weights, 14
two-qubit gates, depth 13 — reaches validation AUC 0.9926 on LC25000.

### 12.4 The control that sharpens it

Covariate shift between the split each model was fitted on and the split it is
scored on, in units of training standard deviation per PCA component:

| arm | max |shift| | val AUC | test AUC | drop |
|---|---|---|---|---|
| quantum, LC25000 | **0.156 SD** | 0.9926 | 0.9875 | +0.005 |
| quantum, NCT-CRC | **0.623 SD** | 0.7715 | 0.5039 | +0.268 |
| classical, NCT-CRC | 0.623 SD | 0.979–0.988 | 0.976–0.982 | ~0 |

LC25000's test split is group-disjoint but drawn from the same collection, so
its features barely move (max 0.16 SD) and the circuit transfers intact.
NCT-CRC's test split is a different patient cohort from a different archive, and
its features move four times as far (max 0.62 SD on component 5, −0.53 SD on
component 0). Validation, drawn from the same archive as train, tracks train
almost exactly — which is why validation did not warn of this.

### 12.5 The mechanism we can argue for, and the one we cannot yet exclude

**Candidate explanation.** `<Z_0>` is a bounded, *periodic* function of the
inputs: each feature enters through `RY(x_i)`, and the expectation is built from
products of `cos(x_i)` and `sin(x_i)`. Features are scaled to `[0, π]`, so a
shift of half a standard deviation can move a sample across a turning point of
that response, where the output direction flattens or inverts. A linear decision
function has no turning points and degrades smoothly under the same shift. This
would make a trigonometric model structurally more brittle to covariate shift
than a linear one on identical inputs — a statement about variational quantum
classifiers in general, not about this dataset.

**The confound, stated plainly.** The NCT circuit is also **weakly trained**
(validation AUC 0.7715 against 0.9926 on LC25000). A model that has not found a
strong direction may have nothing robust to transfer, which would produce the
same collapse for an entirely ordinary reason. Brittleness and under-training
are not separated by the evidence above.

### 12.6 The experiment that separates them

The class-weighted run, already declared, makes a falsifiable prediction:

| if the weighted arm reaches | and test AUC is | conclusion |
|---|---|---|
| val AUC ~0.95 | ~0.50 | **brittleness** — a well-fitted circuit still fails to cross cohorts |
| val AUC ~0.95 | ~0.90 | **under-training** — the pre-declared arm simply had not converged |
| val AUC ~0.78 | ~0.50 | inconclusive; the circuit under-fits this cohort under this budget |

Each outcome is reportable. The third is the least interesting and the most
likely, and it will be reported as such if it is what happens.

### 12.7 Why this matters for the write-up

Whatever the weighted arm shows, §12.2 is already a result worth the paper:

> On an internal, leakage-controlled split the hybrid classifier matches its
> classical controls (0.9800 vs 0.9790). On an external patient-disjoint cohort
> it falls to chance while the same controls on the same features hold at 0.94.

An LC25000-only study would have reported the first sentence and implied the
second. That is precisely the gap external validation exists to expose, and it
is a stronger methodological contribution than another high number would have
been.

---

## 13. The pre-declared arm, completed and evaluated

### 13.1 The run

All 20 epochs, configuration unchanged from LC25000. Ran to completion rather
than being stopped at the plateau — "we ran the declared configuration as
declared" is a cleaner statement than "we stopped when the curve looked flat",
and the cost was 30 minutes.

| | |
|---|---|
| Epochs | 20 of 20, `completed_all_epochs` |
| Best epoch | **11** |
| Best validation accuracy | **0.7117** |
| Wall time | 4,120.7 s (68.7 min) |
| Pre-flight projection | 3,882.8 s — **5.8% under**, so the budget guard was well calibrated |
| **Test reads during training** | **0** — the seal held |

Validation accuracy never escaped 0.64–0.71 across 20 epochs, and the training
loss oscillated between 0.77 and 0.85 after epoch 2 without descending.

### 13.2 The result on the sealed external holdout

1,974 images, `CRC-VAL-HE-7K`, 2,000 bootstrap replicates:

| arm | accuracy | 95% CI | balanced acc | F1 | **ROC-AUC** |
|---|---|---|---|---|---|
| quantum, `<Z_0> > 0` (pre-declared) | 0.5193 | [0.4975, 0.5410] | 0.4954 | 0.6057 | **0.5039** |
| quantum, validation-calibrated `> +0.0741` | 0.4904 | [0.4671, 0.5132] | 0.4957 | 0.5377 | **0.5039** |
| logistic regression | 0.9412 | [0.9301, 0.9509] | **0.9379** | 0.9529 | 0.9815 |
| MLP | 0.9326 | [0.9220, 0.9433] | 0.9251 | 0.9466 | 0.9766 |
| SVM (RBF) | 0.9225 | [0.9108, 0.9341] | 0.9175 | 0.9379 | 0.9756 |

**The quantum arm is at chance.** Balanced accuracy 0.4954; AUC 0.5039 with the
95% interval on accuracy straddling 0.50. Threshold calibration changes nothing
because there is no ranking to threshold — both rules give the identical AUC by
construction, and that identity is the useful part of reporting it.

The three classical arms, trained on the same 19,618 rows and consuming the same
8 features, hold at 0.92–0.94.

This confirms on the completed run what the epoch-11 checkpoint had already
shown, so the diagnosis in §12 stands on the final weights, not on an interim
snapshot.

### 13.3 The headline contrast

| | internal (LC25000, group-disjoint) | external (NCT-CRC, patient-disjoint) |
|---|---|---|
| Quantum | **0.9800** accuracy, AUC 0.9875 | **0.5193** accuracy, **AUC 0.5039** |
| Best classical | 0.9790 accuracy | 0.9412 accuracy, 0.9379 balanced |
| Verdict | quantum matches its controls | **quantum fails; controls hold** |

An LC25000-only study would have reported the left column and left a reader to
assume the right. This is what external validation is for.

### 13.4 Manifest completeness — one more gap closed

The bidirectional manifest check flagged
`artifacts/nct/training/checkpoint.pt` as an unrecorded file. Investigating:
LC25000 has a `training_checkpoint` entry, but **nothing in the current source
records one** — it came from an earlier code path and the recording was lost in
some later edit. The NCT run simply made the omission visible by producing a
second unrecorded checkpoint.

`training/pipeline.py` now records `{prefix}training_checkpoint` with
`best_epoch` and a `resumable` flag, and the NCT checkpoint was recorded
retroactively so the manifest is complete without a re-run.

This is the third defect this session that the project's own checks caught
rather than a human noticing: the `Interval` subscript, the false group-bootstrap
footer, the `training_config` collision, and now an artifact that silently
stopped being recorded.

### 13.5 State

- [x] Pre-declared arm: 20/20 epochs, evaluated on the sealed split
- [x] **387 tests pass**, ruff clean across `src/ tests/ scripts/`
- [x] Manifest validates in both directions; every claim traceable; pins match
- [x] LC25000 `training_config` restored; NCT values kept as `nct_training_config`
- [ ] Class-weighted secondary arm (D13) — running, ~68 min
- [ ] Fold both arms into the manuscript and study docs

### 13.6 What the secondary arm is being asked

Declared before any test number existed (§12.1), with its interpretations fixed
in advance:

| weighted arm reaches | test AUC | conclusion |
|---|---|---|
| val AUC ~0.95 | ~0.50 | **brittleness** — a well-fitted circuit still fails across cohorts |
| val AUC ~0.95 | ~0.90 | **under-training** — the pre-declared arm had not converged |
| val AUC ~0.78 | ~0.50 | **under-fitting** — this circuit cannot fit this cohort on this budget |

The third remains the most likely. It is also a perfectly reportable result, and
it will be reported rather than tuned around.

---

## 14. The class-weighted arm — and a sharper finding than expected

### 14.1 The run

Design decision D13, configuration declared before any test number existed:
`class_weighted=True`, `selection_metric="balanced_accuracy"`, everything else
unchanged. Written to `artifacts/nct/training_weighted/` under the
`nct_weighted_` manifest namespace, so the pre-declared arm is preserved.

| | |
|---|---|
| Epochs | 20 of 20 |
| Class weights | NORM 1.25 / TUM 0.75 (inverse frequency, mean 1) |
| Best epoch (by balanced accuracy) | 4 |
| Best validation balanced accuracy | 0.7194 |
| Peak validation AUC | **0.7970 at epoch 9** |
| Wall time | 3,900 s (65 min) |
| Test reads during training | 0 |

**The weighting did exactly what the algebra predicted.** Validation mean
`<Z_0>` moved from **+0.192** (pre-declared) to **−0.018** (weighted) — the
output is now centred on the decision threshold, as D13 said it would be. The
mechanism fix worked. It simply did not rescue transfer.

A note on selection: balanced accuracy peaked at epoch 4 while AUC peaked at
epoch 9. The declared metric selected epoch 4, and that is the checkpoint
evaluated. Switching to AUC selection after seeing this would be post-hoc, so it
was not done; the per-epoch AUC trace is recorded either way.

### 14.2 The result — below chance, and significantly so

| arm | test AUC | 95% CI | P(AUC < 0.5) |
|---|---|---|---|
| pre-declared | 0.5039 | [0.4766, 0.5303] | 0.382 |
| **class-weighted** | **0.4501** | **[0.4242, 0.4761]** | **1.000** |

Classical controls, unchanged: 0.9756–0.9815.

The pre-declared arm's interval **straddles** 0.50 — indistinguishable from
chance. The weighted arm's interval lies **entirely below** it: every one of
2,000 bootstrap replicates ranked below chance.

Full metrics for the weighted arm on the 1,974-image holdout:

| rule | accuracy | 95% CI | balanced accuracy |
|---|---|---|---|
| `<Z_0> > 0` (pre-declared) | 0.4357 | [0.4139, 0.4574] | 0.4769 |
| validation-calibrated `> +0.0750` | 0.4225 | [0.4007, 0.4443] | 0.4855 |

### 14.3 Why "inverted" is a different claim from "learned nothing"

This is the part worth being careful about.

**Under-fitting predicts AUC → 0.50.** A model that found no usable direction
ranks at chance, and its interval straddles 0.50. That is the pre-declared arm.

**The weighted arm is at 0.4501 with an interval excluding 0.50.** Its ranking
is *systematically wrong* on the external cohort while reaching AUC 0.7671 on
validation. That is not an absence of signal; it is signal carried with the
**wrong sign**.

An inversion is the specific prediction of the periodicity account in §12.5.
`<Z_0>` is built from products of `cos(x_i)` and `sin(x_i)`; features occupy
`[0, π]`; a distribution shift that carries samples across a turning point does
not merely flatten the response, it **flips** it. Noise and under-fitting do not
produce a consistent flip.

**How much weight this bears.** More than the pre-declared arm alone did, and
less than a clean demonstration would. Of the two quantum arms, one inverts
significantly and one sits at chance. Two runs of one circuit on one external
cohort is suggestive, not established. Against the three outcomes declared in
§12.6, this is closest to the first (brittleness) but does not meet the standard
set there, which required a *well-fitted* circuit (val AUC ~0.95) to still fail.
Neither arm reached that fit.

The honest summary: **the circuit does not transfer, and the manner of its
failure — a significant inversion rather than a drift to chance — is more
consistent with a sign-flipping response under covariate shift than with simple
under-fitting. It is not proof of that mechanism.**

### 14.4 Both arms, side by side

| | pre-declared | class-weighted |
|---|---|---|
| validation AUC | 0.7715 | 0.7671 |
| **test AUC** | 0.5039 | **0.4501** |
| drop | 0.2677 | **0.3170** |
| validation mean `<Z_0>` | +0.1922 | **−0.0179** |
| test mean `<Z_0>` | +0.0594 | −0.1370 |
| test interval excludes chance | no | **yes** |

Weighting centred the output (its stated purpose) and made transfer *worse*, not
better. Both facts are reported.

### 14.5 A fourth namespacing defect, same root cause

Evaluating the weighted arm recorded its artifact under `nct_quantum_evaluation`
— the same name the pre-declared evaluation had used — which overwrote that
entry and orphaned `artifacts/nct/quantum_evaluation.json`. The bidirectional
manifest check caught it immediately as an unrecorded file.

This is the same class of error as §13.4 and §12.7: a stage that writes one
fixed artifact name, reused for a second arm. `nct_evaluate.run()` now takes an
`arm` parameter and falls back to the output file's stem, so two evaluations
cannot collide even when the caller forgets to name the arm. Both evaluations
were re-recorded as `nct_predeclared_evaluation` and `nct_weighted_evaluation`.

Four defects this session, all found by the project's own checks rather than by
inspection:

| defect | found by |
|---|---|
| `Interval` indexed as a tuple | the gate crashing after writing its results |
| group-bootstrap footer false on NCT | reading the output of a passing run |
| `training_config` overwritten by the NCT run | the manifest's bidirectional check |
| `checkpoint.pt` silently unrecorded | the manifest's bidirectional check |
| evaluation artifacts colliding | the manifest's bidirectional check |

### 14.6 Reproducibility state

- `analysis/transfer_analysis.py` now reports all three arms with bootstrap AUC
  intervals and `P(AUC < 0.5)`
- `manuscript/figures/transfer_auc.png` regenerated: two panels (one per
  dataset), both quantum arms in the NCT panel, intervals drawn, the inversion
  labelled
- **410 tests pass**; ruff clean; manifest validates in both directions; every
  manuscript claim traces to a recorded artifact; version pins match

---

# Session Log — 2026-10-07 (Day 3: fold the result into the write-up)

No new experiments. Day 3 of the five-day plan: bring the manuscript and the
study material into line with the completed external-validation result.

## 15. Manuscript

| section | change |
|---|---|
| Title | now names the central finding: "…Faithful Hardware Execution, a Leakage-Controlled Protocol, and Failure to Transfer Across Patient Cohorts" (previously "…Hardware Execution, Error Mitigation, and a Leakage-Controlled Protocol") |
| Abstract | "two findings dominate" → three; the external result is the third, with both quantum arms, the inverted interval, the three excluded causes, and the mechanism stated as supported but unestablished. Closing paragraph now distinguishes the internal (not powered to rank) and external (quantum fails, classical holds) comparisons |
| §1 Introduction | two obstacles → three (the third: surviving a change of cohort); new contribution 2, "External validation, and a failure to transfer"; later contributions renumbered |
| §4.5 Discussion (new) | internal agreement is not evidence of generalization; why validation could not warn (train→validation shift 0.033 SD against 0.62 SD for the external test, ~19×); why a periodic readout may be specifically fragile; group-disjoint splitting is necessary but not sufficient |
| Figures | caption for `transfer_auc.png` |
| `related-work.md` | NCT-CRC data record and the Kather et al. PLoS Medicine paper added to the pre-submission verification list, including the specific statement relied on (separate patient cohorts) |

Every number added traces to a recorded artifact; `reproduce --validate`
passes. The 0.033 SD figure came from `transfer_analysis.json`, not from memory.

**The title change is a judgement call on wording that is the author's to make.**
It is easy to revert; the previous title is recorded above.

## 16. Study material

| file | change |
|---|---|
| `00-START-HERE.md` | one-paragraph summary, headline table and claims now include the external result; "what we do not claim" adds the unestablished mechanism |
| `15-external-validation.md` | status line was still "the quantum arm … is still training"; new §15.6b with both arms, the at-chance vs below-chance distinction, why validation gave no warning, the exclusion table, what the weighting did, strength of conclusion, and the order-of-events disclosure; §15.8 claim 2 now states the actual result; §15.10's hypothetical "what if quantum wins" replaced with the four questions the real result invites |
| `14-viva-questions.md` | new section I (ten questions on external validation), a fourth sentence to have ready |
| `11-findings-and-bugs.md` | new §11.8: the sprint's seven defects, the common root cause of three of them, the checker's two false positives, and the wrong threshold hypothesis |
| `10-design-decisions.md` | D13 outcome appended **below** the original prediction, which is left unchanged |
| `12-code-map.md` | `transfer_analysis.py`, `nct_weighted_arm.py`, five modified modules, four new test files |
| `13-glossary.md` | covariate shift, inverted ranking, bootstrap AUC interval, class weighting, dumbbell plot |
| `09-results.md` | project scale recounted |

### Counts corrected while doing this

The code map had drifted from the files it describes:

| file | documented | actual |
|---|---|---|
| `nct_crc.py` | 425 lines | 427 |
| `nct_gate.py` | 211 lines | 225 |
| `nct_evaluate.py` | 269 lines | 282 |
| `test_nct_crc.py` | 19 tests | 20 |
| `test_nct_gate.py` | 15 tests | 18 |

All re-counted from the files today. One figure in the new viva answers was
also tightened: classical arms lose "at most 0.012" AUC became "at most
0.0124", since the SVM's measured drop is 0.012398.

### D13: a prediction that half held

D13 said, before the run: *if the weighted arm's AUC does not move, the circuit
under-fits this cohort.* Validation AUC did not move (0.7671 vs 0.7715), so that
part held. What it did not anticipate was a test AUC significantly below chance.
The outcome was appended under the prediction rather than written into it, so
the record still shows what was expected beforehand.

## 17. State at end of Day 3

| check | result |
|---|---|
| tests | **410 passed**, 17 deselected (need data, network or credentials) |
| ruff | clean across `src/ tests/ scripts/` |
| secret scan | clean |
| manifest | every entry resolves; every artifact recorded |
| claim tracing | every manuscript number resolves to a recorded output |
| version pins | match |

| scale | |
|---|---|
| source | 9,438 lines, 45 modules |
| tests | 4,610 lines, 21 files |
| recorded artifacts | 43 |
| figures | 7 |
| manuscript | 726 lines |
| study material | 16 documents |

## 18. Days 4–5

Presentation preparation; **hard freeze on new experiments**. Suggested order:

1. Read `docs/study/15-external-validation.md` §15.6b and
   `14-viva-questions.md` section I until the "at chance vs below chance"
   distinction can be explained without notes.
2. Rehearse with `manuscript/figure-guide.md`: figures 4, 7, 5 in that order.
3. Before any submission, work through the verification list in
   `manuscript/related-work.md` — every citation, the NCT-CRC one included.

Open items carried forward, deliberately not started:

- Separating brittleness from under-fitting needs a circuit trained to a strong
  fit (validation AUC ~0.95) on the external training data. Future work.
- OpenSpec tasks 6.5/6.6, 13.5–13.7 unchanged. The external-validation work is
  recorded in the study docs and logs as D12/D13 but not yet in the OpenSpec
  change's `design.md`; `/opsx:update` would fold it in if wanted.

---

# Session Log — 2026-10-07, evening (round 2: the readout light cone)

## 19. The error, and the decision to re-run

### 19.1 What was found

During an exploration of cheap follow-up ideas, a question about an assumption
— *does the circuit actually use all 8 features?* — turned into the most
important finding of the project.

The readout is `Z` on qubit 0. With a linear CX ladder (D10) and
`RealAmplitudes(reps=2)`, a CX passes `Z` from target to control and `X` from
control to target; in the Heisenberg picture the gates are undone last-first,
so qubit 0's light cone reaches only qubits 0-2. Measured, not assumed:

| scrambled feature | change in `<Z_0>` (random, LC25000 and NCT weights alike) |
|---|---|
| x0, x1, x2 | 0.3 – 1.9 |
| x3 … x7 | ~1e-15 (machine precision) |

Of the circuit's 24 weights, **6** can affect the output; of its 14 CX gates,
**3** — CX(0,1) and CX(1,2) in ladder 1, CX(0,1) in ladder 2. The "8-qubit,
24-parameter, 14-CX classifier" was, as a function, a 3-feature, 6-parameter,
3-CX one. Qubit 0 is the single worst readout on this ladder: qubits 5-7 see all
eight inputs on the same circuit.

Why LC25000 never showed it: logistic regression on components 0-2 reaches
0.9930 validation AUC there (all 8: 0.9995), and the circuit reached 0.9926.
On NCT-CRC, components 0-2 carry 0.7307 linearly and **0.8474** in the circuit's
own (relaxed) function class, against 0.9789 using all 8.

### 19.2 What it invalidated

- "Matched classical controls on identical features": identical inputs,
  unmatched information (8 components against 3).
- The abstract's "0.62 SD covariate shift": that is component 5, invisible to
  the round-1 circuit. The largest shift it could see is component 0, −0.53 SD.
- "Under-fitting": mostly a capacity cap from the light cone.

### 19.3 What the user decided

> "forget about the deadline and do the right thing … fix the error … if
> required, run the project again on both the dataset … make sure to get all
> the prerequisites so that you can run without any problem even if I am not
> there"

The user offered additional IBM accounts for hardware time. Declined: the Open
Plan allowance is per user, and using several accounts to exceed it would very
likely breach IBM's terms. Not needed in any case — the monthly allowance had
reset (600 s available).

### 19.4 Prerequisites

| check | result |
|---|---|
| version pins | match |
| both datasets' features and splits | present; round 2 changes only the circuit |
| disk | 496 GB free |
| power | on AC; Windows sleep set to "never"; runner holds a process wake lock |
| IBM key | the stored key no longer authenticated (rotated after appearing in chat). The new key had been saved to `APIs/apikey.json`, which the code does not read and which `.gitignore` did not cover; it was copied into the gitignored `credentials.local.toml` without being printed. Authenticates; 600 s of 600 s remaining |

### 19.5 Version control

The project was not under git. Initialised with a hardened `.gitignore`. Before
staging, three things would otherwise have been committed:

- **`APIs/apikey.json` — the new IBM API key**
- `data/external/` — 16 GB of archives and extracted tiles (only `data/raw/` was ignored)
- two unrelated installers in the project root

Staged content was scanned for both the old and new key (compared in code, never
printed): none present. Commits so far: `db3815c` (snapshot), `69686f2`
(provenance, coverage, strict counts), `7f41a23` (runner, rules declared).
**No remote yet** — `gh` is not installed; a private repository URL is needed to
push.

### 19.6 Pre-registration

`openspec/changes/fix-readout-light-cone/` — proposal, three new capability specs
(readout-coverage, weights-provenance, configuration-selection), design R1-R12,
tasks. `design.md` timestamped 2026-10-07 22:28 local; rules record
`artifacts/round2/selection_rules.json` declared **2026-10-07T17:28:19Z**, before
any real round-2 run.

Core rules: readout on qubit 7 (declared, not searched); stage A screens qubits
0-7 at round-1 reps (dose-response, not for selection); stage B screens qubit 7
over feature-map reps {1,2} × ansatz reps {1,2,3}; 3-epoch screens scored by
best-epoch validation AUC; tie band 0.005 broken by fewest two-qubit gates,
then weights, then feature-map reps; class weighting when the training majority
deviates from 0.5 by more than 0.05 (NCT yes, LC no); 20-epoch final run; one
test evaluation per dataset, with disclosure.

### 19.7 Code changes, all tested

| change | why |
|---|---|
| `quantum/provenance.py` — config sidecar with every weights file; every evaluator builds its circuit from it; round-1 weights evaluated under a literal round-1 config marked *inferred* | otherwise changing any model default silently re-scores old weights with a different circuit |
| `quantum/coverage.py` + training-stage guard | refuses a readout that cannot see every input unless reproducing round 1 on purpose |
| `manifest/store.py` — lock + merge-on-save | `save()` wrote its construction-time snapshot, so concurrent writers erased each other's records |
| `nct_crc` strict counts now fail | they printed a note; two documents had called it a hard stop (both corrected) |
| `round2.py` runner | resumable units, parallel datasets, wake lock, zero-test-read assertion |

474 tests pass.

### 19.8 A disclosure

An end-to-end smoke test of the runner (throwaway models, 1 epoch of 64 samples,
in a temporary directory) evaluated on the real test splits before the rules
were declared in the real store, and its numbers were seen. No choice depends on
it — the selection rule is mechanical and was already fixed in `design.md` and
code — but it is a test read, so it is stated in the disclosure attached to
every round-2 test result. The smoke test should have stubbed the test split.

## 20. Control B — recorded before any round-2 result

Pre-registered in design R8. Classical models on the NCT-CRC round-1 features,
fitted on the training split, scored on the test split. Exploratory.

| model on components 0-2 | val AUC | test AUC | 95% CI | P(AUC < 0.5) |
|---|---|---|---|---|
| linear (logistic regression) | 0.7307 | **0.4060** | [0.3810, 0.4313] | **1.000** |
| circuit's function class (27 products of {1, sin, cos}) | 0.8474 | **0.7060** | [0.6818, 0.7289] | 0.000 |

**Against the pre-registered table: no row matched.**

| pre-registered row | observed |
|---|---|
| both near/below chance | no — the trig class holds at 0.71 |
| linear holds, trig collapses (periodicity brittle) | **no — the opposite** |
| both hold | no — linear inverts |

The outcome is the mirror image of the "periodicity is brittle" row: the
**linear** model inverts, significantly, while the periodic family degrades but
stays well above chance.

**What this settles.** The inversion seen in round 1's class-weighted arm (AUC
0.4501) is not a property of periodic, angle-encoded readouts. A plain linear
classifier on the same three components inverts *more* strongly. Round 1's
failure is the light cone confining the model to components 0-2, whose
relationship to the label reverses across cohorts along their dominant linear
direction; the circuit's constrained solutions landed between the linear
(0.41) and best periodic (0.71) solutions in that space.

**What it withdraws.** The manuscript (§3.1c, §4.5, abstract) and study material
currently present periodicity under covariate shift as a "supported but not
established" mechanism. It is not supported. To be corrected in the write-up.

**What it predicts for round 2** (stated now, before round-2 results): a readout
that sees all eight components has access to the information the classical arms
use to transfer (0.98 test AUC). If the circuit trains well on NCT-CRC, round 2
should transfer; if it does not, R7 says how to read it.

## 21. Round 2 launched

Both datasets started 2026-10-07 ~23:00 local as parallel processes
(`python -m qml_colon.round2 run --dataset …`), logs in `logs/`. Each 3-epoch
screen projects ~11 minutes under parallel load; 13 screens then a 20-epoch
final run per dataset — roughly four hours.

## 22. Round 2 — screening and selection (recorded before any round-2 test result)

All 26 screening runs (13 per dataset) completed overnight; **zero test-split
reads** across all of them, asserted by the runner from the access record.
Settings as declared: 3 epochs, lr 0.2, seed 20260816, score = best epoch's
validation ROC-AUC; NCT-CRC class-weighted, LC25000 not.

### 22.1 Stage A — the coverage dose-response

Same circuit (encoding reps 1, ansatz reps 2), readout moved along the ladder:

| readout | features seen | live weights | LC25000 | NCT-CRC |
|---|---|---|---|---|
| q0 (round 1) | 3 | 6 | 0.9925 | 0.7871 |
| q1 | 4 | 8 | 0.9946 | 0.8683 |
| q2 | 5 | 10 | 0.9929 | 0.9502 |
| q3 | 6 | 12 | 0.9913 | **0.9533** |
| q4 | 7 | 14 | **0.9964** | 0.9405 |
| q5 | 8 | 16 | 0.9816 | 0.9155 |
| q6 | 8 | 17 | 0.9785 | 0.9231 |
| q7 | 8 | 17 | 0.9814 | 0.9055 |

Classical ceiling (logistic regression, all 8 components, validation AUC):
LC25000 0.9995, NCT-CRC 0.9789.

The qubit-0 rows reproduce round 1 exactly (0.9925 and 0.7871 — round 1's own
epoch-0 values with the same seed), a free check that the pipeline did not drift.

**Against the pre-declared prediction** ("on NCT-CRC, validation AUC rises with
coverage, substantially from qubit 0 to qubits 5–7; on LC25000 roughly flat"):

- NCT-CRC: the rise is real and large — 0.787 at 3 features to 0.950–0.953 at
  5–6 features, +0.17. Qubits 5–7 (0.906–0.923) are well above qubit 0, so the
  prediction holds as stated.
- **But the curve is not monotone.** It peaks at 5–6 features and falls back at
  full coverage, on **both** datasets (LC25000 0.996 at q4 → 0.979–0.982 at
  q5–7). In a 3-epoch screen, a readout whose light cone spans the whole chain
  — more live weights, a deeper effective circuit — trains less well. A
  coverage-versus-trainability tension, reported as observed rather than
  smoothed into the prediction.

### 22.2 Stage B — selection at qubit 7

| config | CX | weights | LC25000 | NCT-CRC |
|---|---|---|---|---|
| fm1 a1 | 7 | 16 | 0.9389 | 0.8857 |
| fm1 a2 | 14 | 24 | 0.9814 | 0.9055 |
| **fm1 a3** | **21** | **32** | **0.9926** | **0.9636** |
| fm2 a1 | 14 | 16 | 0.9394 | 0.8215 |
| fm2 a2 | 21 | 24 | 0.9776 | 0.8570 |
| fm2 a3 | 28 | 32 | 0.9829 | 0.9630 |

**Selected on both datasets, independently: `fm1a3q7`** — RY encoding ×1,
RealAmplitudes ×3, `Z` on qubit 7; 21 CX, 32 weights.

- LC25000: clear winner (0.9926; next 0.9829, outside the 0.005 band).
- NCT-CRC: tied with `fm2a3q7` (0.9636 vs 0.9630); the declared tie-break —
  fewest two-qubit gates — chose 21 CX over 28.

The ansatz depth recovers what full coverage cost in stage A: on LC25000,
0.9814 at reps 2 → 0.9926 at reps 3; on NCT-CRC 0.9055 → 0.9636, the best score
of any configuration in either stage. Data re-uploading (fm2) did not help on
either dataset — the round-1 sweep's conclusion survives, now measured with a
readout that sees all eight inputs.

### 22.3 An observation recorded before the final result

NCT-CRC's selected configuration scored its best at **epoch 0** of the screen
(0.9636 → 0.9610 → 0.9063), unlike LC25000's, which rose each epoch
(0.9903 → 0.9924 → 0.9926). That suggests lr 0.2 — unchanged by design — is
aggressive for the deeper full-coverage circuit on this cohort. The final run
promotes its best validation epoch, so oscillation cannot make the reported
model worse than its best; it may cap how high it gets.

**Not acted on.** Changing the learning rate after seeing screens is exactly the
forking path design R2's non-goals exclude. Noted so that a modest final result
can be read in its light, and as an obvious next experiment.

Both 20-epoch final runs started at ~01:10–01:12 local.

## 23. Round 2 result — the circuit transfers

Final runs: `fm1a3q7` (RY encoding ×1, RealAmplitudes ×3, `Z` on qubit 7; 21 CX,
32 weights, all 8 inputs inside the light cone), 20 epochs, promoted on
validation ROC-AUC. **Zero test reads during training** on both. Each final model
evaluated on its test split once, with the disclosure of design R6 attached.

### 23.1 NCT-CRC — the external, patient-disjoint cohort (1,974 images)

| | round 1 (Z on q0) | **round 2 (Z on q7)** | best classical (LR) |
|---|---|---|---|
| validation AUC | 0.7715 | **0.9654** (epoch 16) | 0.9789 |
| **test ROC-AUC** | 0.5039 (weighted: 0.4501, inverted) | **0.9680**, 95% CI [0.9598, 0.9746] | 0.9815 |
| P(AUC < 0.5) | 0.382 / 1.000 | **0.000** | — |
| validation → test change | −0.268 | **+0.003** | +0.003 |
| balanced accuracy, `<Z> > 0` | 0.4954 | 0.8025 [0.7878, 0.8169] | 0.9379 |
| balanced accuracy, validation-calibrated (−0.0856) | 0.4957 | **0.8774** [0.8632, 0.8897] | — |

**Against the pre-registered interpretation table (design R7): row 1.**
Validation AUC 0.9654 ≥ 0.95 and test AUC 0.9680 ≥ 0.90: *round 1's failure is
attributable to the readout — the circuit transfers once it can see its inputs.*

The validation-to-test collapse that defined round 1 is gone; the round-2 circuit
moves from validation to test the way the classical arms do.

**What it does not show.** The circuit is still below its classical controls:
AUC 0.968 against 0.982, calibrated balanced accuracy 0.877 against 0.938. No
advantage claim, and the gap is outside the intervals.

**Threshold placement matters here.** Test outputs are shifted (mean `<Z_0>`
−0.114; validation −0.062), so the pre-declared zero threshold gives balanced
accuracy 0.80 while the validation-calibrated threshold gives 0.88 on the same
ranking. Unlike round 1 — where calibration bought nothing because there was no
ranking — the boundary is now the limiting factor, and the calibration was
fitted on validation only.

**Training was unstable, as recorded beforehand (§22.3).** Validation AUC across
20 epochs ranged 0.899–0.965 at lr 0.2; promotion on the best epoch protected the
result. A lower learning rate is the obvious next experiment and was not run —
it is not a searched dimension.

### 23.2 LC25000 (1,474 images, 77 prototype groups)

| | round 1 | **round 2** |
|---|---|---|
| validation AUC | 0.9926 | **0.9949** |
| test ROC-AUC | 0.9875 | **0.9873**, CI [0.9719, 0.9972] (group-level) |
| accuracy, `<Z> > 0` | — | 0.9145 [0.8674, 0.9551] |
| accuracy, validation-calibrated | — | 0.9450 [0.9095, 0.9747] |

As R7 expected: within 0.01 of round 1, because three components already carried
the separation here. Best classical remains SVM at 0.9790 accuracy.

### 23.3 Cross-checks

- The transfer analysis re-derives each round-2 test AUC from the same fixed
  model; AUC **and** interval are identical to the single evaluation
  (LC25000's group-level, NCT-CRC's image-level), so it adds no new look.
- Round 1's intervals reproduce exactly after the analysis gained group-level
  resampling (applied only where groups have several members).
- Largest shift the **round-1** circuit could see: **0.53 SD** (component 0) —
  confirms the correction to the manuscript's 0.62 SD.
- `transfer_auc.png` retitled: it had said "every arm except the quantum
  circuit", which round 2 falsifies. Now "except round 1's quantum readout,
  which saw 3 of its 8 inputs".

### 23.4 What the project now claims

1. On a leakage-controlled internal split, an 8-qubit hybrid classifier matches
   its classical controls and runs on IBM Heron hardware with no measurable
   degradation (round 1; hardware result to be re-measured for round 2).
2. Round 1's apparent failure to transfer to an independent cohort was **not**
   a property of quantum circuits or periodic readouts: its readout's light cone
   covered 3 of 8 inputs, and those three components' relationship to the label
   reverses across cohorts (control B: a linear model on them inverts too).
3. With the readout moved so its light cone covers every input — one design
   change, selected on validation under rules fixed in advance — the circuit
   transfers to the external cohort at test AUC 0.968, close to but still below
   its classical controls.

Hardware (design R11) next.

## 24. Round 2 on hardware

### 24.1 What ran

Design R11, priority order under the account's live allowance:

| priority | arm | job | QPU | outcome |
|---|---|---|---|---|
| 1 | LC25000, resilience 0 | `db3bkh4lf4us73c1023g` | 110 s | DONE |
| 2 | NCT-CRC, resilience 0 | `db3bmkclf4us73c1056g` | 110 s | DONE |
| 3 | LC25000, resilience 2 | — | — | withheld: estimate 606 s against a 365 s ceiling |

`ibm_kingston`, 4,096 shots, 100 samples each. Analysis plan declared
2026-10-07T21:27:44Z, before the first job (verified by the analysis). LC25000
reuses round 1's frozen subset; NCT-CRC got a new frozen class-balanced subset
(50/50). Allowance: 600 s → 380 s remaining.

The withheld arm is the gate doing its job: mitigation is the most expensive and,
on round-1 evidence, the least informative arm, so R11 put it last.

### 24.2 Result

| | round 1, LC25000 | round 2, LC25000 | round 2, NCT-CRC |
|---|---|---|---|
| CX gates in the light cone | 3 of 14 | 21 of 21 | 21 of 21 |
| mean \|hardware − ideal\| | 0.0282 | **0.0644** | 0.0414 |
| correlation with ideal | 0.9992 | 0.9994 | 0.9973 |
| prediction disagreements | 0 / 100 | **2 / 100** | 1 / 100 |
| accuracy ideal → hardware | 0.98 → 0.98 | 0.91 → 0.91 | 0.79 → 0.78 |
| ROC-AUC ideal → hardware | 0.9868 → 0.9856 | 0.9836 → 0.9836 | 0.9716 → 0.9728 |
| paired accuracy difference | — | 0.00 [−0.029, 0.029], p 1.0 | −0.01 [−0.03, 0.00], p 0.75 |

Pre-declared hypotheses:

1. *Round-2 hardware agrees with ideal less closely than round 1* — **supported**
   on absolute deviation (2.3×) and disagreements; **not** on correlation
   (unchanged).
2. *Hardware accuracy is below ideal* — **not supported**; both differences are
   inconclusive.

More gates in the light cone let more noise into the expectation values without
changing the decisions.

**Confound, stated.** Round 1 ran on `ibm_marrakesh` in August (mean two-qubit
error 0.0019); round 2 on `ibm_kingston` in October (0.0012). Round 2 deviated more
on the *better* device, which fits the light-cone account, but device and date are
confounded with the circuit change; this is not a controlled comparison.

Round-2 accuracy at the pre-declared zero threshold (0.91 on LC25000's subset) is
below round 1's (0.98) for ideal and hardware alike — the round-2 models' outputs
are offset (§23.1); it is not a hardware effect.

### 24.3 A defect: QPU usage was not recorded

The local cost ledger recorded **0 s and no entries** for both jobs. Cause:
`_usage_seconds` called `job.usage_estimation()`, which on qiskit-ibm-runtime 0.45
is a property, not a method (calling it raises), and read `metrics()` at the top
level while the figure is nested as `{"usage": {"quantum_seconds": 110}}`. It
never tried `job.usage()`, which returns the seconds directly.

Round 1 had the same silent gap — its ledger entries were filled in afterwards —
so this had been latent since August.

The submission was not affected: the round-2 gate takes its ceiling from IBM's
live remaining allowance before each arm (600 → 490 → 380), so the empty local
ledger could not let it overspend. Fixed: `job.usage()` first, the nested form as
fallback, with tests built from the exact payload IBM returned. Both jobs were
backfilled from IBM (110 s each), labelled as a backfill in the campaign files,
ledger and manifest. Local ledger and IBM now agree: 220 s used.

## 25. Study material and final verification (2026-10-08)

### 25.1 What changed

Every study document that still said "the quantum model does not transfer" or
presented periodicity as the mechanism now carries round 2: `00-START-HERE`
(paragraph, headline table, claims), `07` (round-2 hardware), `09` (round-1
cause, stages A/B, finals, hardware), `10` (D14, readout on qubit 7), `12`
(round-2 modules and tests), `14` (section I rewritten, section J hardware
answer, the fourth sentence), `15` (§15.6b round 1 and its cause, new §15.6c
round 2, §15.8, §15.10), the figure guide (figure 7 rewritten, figure 8 added,
pitch, sentences, traps) and this log's glance header.

Every number quoted was checked against the artifact it comes from before
writing. Two that were not in the notes: LC25000 round-2 *balanced* accuracy
0.9126 / 0.9445 (accuracy 0.9145 / 0.9450, as §23.2); round 1's hardware
correlation 0.9992 (`round1_reference` in the round-2 hardware analysis).

### 25.2 Counts recounted from the files

The code map's per-file line counts dated from earlier snapshots. Fifteen were
stale and are corrected (e.g. `figures.py` 456 → 699, `training/loop.py`
364 → 471, `manifest/store.py` 271 → 349, `nct_evaluate.py` 282 → 337), as were
its headline (now 11,075 lines / 50 modules; tests 5,369 lines / 26 files),
`test_nct_crc.py` (20 → 23 tests) and the external-validation test total
(147 → 150 collected, 148 run by default).

### 25.3 Verification (task 8.4)

| check | result |
|---|---|
| test suite | **488 passed**, 17 deselected (data, network, credentials) |
| ruff | all checks passed |
| secret scan | no credentials in tracked files |
| version check | all pins match |
| `reproduce --validate` | manifest valid both ways; every manuscript number traces; environment matches |

`fix-readout-light-cone`: all tasks complete, change valid. Not archived — that
merges its specs into the main specs and is left for an explicit decision.

### 25.4 State

Round 2 is complete and recorded. Hardware allowance this month: 380 s remaining;
the round-2 mitigated LC25000 arm (estimate 606 s) does not fit and was not run.
Nothing is pending that needs QPU time or the user's presence, except pushing to a
remote, which needs a private repository URL.

## 26. Version control: GitHub (2026-10-08)

Remote: `https://github.com/stx-anand/QuamtumCircuit` (private: the public API
returns 404 for it). GitHub had created a one-line placeholder `README.md`; it
was merged in, not overwritten.

### 26.1 Checked before the first push

- No credential file (`APIs/`, `credentials.local.toml`, `.env`) in any commit.
- No API key value, old or current, in any of the 196 objects in the history or
  in any commit message (searched by value, counts only printed).
- Account CRN pattern: found only in the scanner's own regex and a synthetic
  test fixture (`a/abc:xyz`).

### 26.2 A defect the push exposed: the data package was never committed

`.gitignore` had an unanchored `data/` rule (added this session to exclude the
12.5 GB datasets). It also matched `src/qml_colon/data/`, so ingestion,
grouping, splitting, the NCT-CRC loader and the downloader were absent from
every commit. Locally everything passed, because the files were on disk.

Found by cloning the repository afresh and running the CI steps against the
clone: 14 test modules failed to import, and lint reported 5 issues (with the
package missing, its imports no longer sorted as first-party). GitHub's CI run
on that first push failed at lint, as predicted.

Fixed: `/data/`, `/data/raw/` and `/logs/` are anchored to the repository root,
and the seven data modules are committed. A fresh clone then passes: lint clean,
485 passed, 3 skipped (they need recorded artifacts: manifest, campaign, trained
weights), 17 deselected.

**Lesson:** "tests pass" in the working tree does not show that the repository
contains what they need. The fresh-clone run is the check that does.

### 26.3 Also fixed

- `requires-python` said `>=3.10`; `credentials.py` and `versioncheck.py`
  import `tomllib` (3.11+). Now `>=3.11`.
- `README.md` written: pipeline, results with intervals, the light-cone finding,
  hardware, disclosures, layout, setup, data, credentials, reproduction. Every
  number from recorded artifacts.

Not versioned, by design: `artifacts/` (results, weights, manifest) and `data/`.
Anyone re-running `reproduce --validate` from a clone needs `artifacts/`
regenerated or supplied separately.

### 26.4 CI on GitHub

| commit | result |
|---|---|
| `2a64338` (first push, data package missing) | **failed** at lint, as the fresh-clone run predicted |
| `5f33806` (data package committed) | passed |
| `130e6a3` (README, Python floor) | passed: install, secret scan, lint, pinned versions, unit tests |

The pinned environment installs and passes on Ubuntu with Python 3.12, not only
on the Windows machine it was developed on.

## 27. Hardware status, the allowance window, and a gate that can never pass (2026-10-08)

### 27.1 What has run on hardware

| round | dataset | arm | device | date | QPU s |
|---|---|---|---|---|---|
| 1 | LC25000 | unmitigated | `ibm_marrakesh` | 2026-08-17 | 111 |
| 1 | LC25000 | mitigated (resilience 2) | `ibm_marrakesh` | 2026-08-17 | 357 |
| 2 | LC25000 | unmitigated | `ibm_kingston` | 2026-10-07 | 110 |
| 2 | NCT-CRC | unmitigated | `ibm_kingston` | 2026-10-07 | 110 |
| 2 | LC25000 | mitigated | — | — | withheld (estimate 606 s) |

All hardware arms score the frozen 100-sample subsets at 4,096 shots. Training
and the full test-set evaluations are statevector simulation by design; a full
test set on hardware would cost about 1.1 s per image (LC25000 1,474 images,
NCT-CRC 1,974), several months of Open Plan allowance each.

### 27.2 The allowance is a rolling 28-day window

`service.usage()` reports the period as exactly the 28 days before the query.
August's 468 s had already rolled off; the 220 s spent on 2026-10-07 (jobs at
21:31 and 21:36 UTC) rolls off on **2026-11-04 after 21:37 UTC**. From then the
account has 600 s again. Now: 380 s.

### 27.3 The cost gate can never pass a mitigated arm on this plan

`hardware/cost.py` applies the 1.3 safety factor twice for resilience 2: to the
seconds per shot (2.71e-4 → 3.52e-4) and to the multiplier (3.22 → 4.19). The
compound margin is 1.69x, so the gate estimates 606 s for an arm that measured
357 s at the same size in round 1. Even a full 600 s allowance gives a 585 s
ceiling. As written, the round-2 mitigated arm can never be submitted from an
Open Plan account, and round 1's own mitigated arm would be refused today.

With the factor applied once, the estimate is 467 s: still 1.3x the measured
cost, and below the 585 s ceiling a full window allows. Round-2 unmitigated
measured 110 s against round 1's 111 s, so the per-shot calibration still holds
on `ibm_kingston`. Not changed yet; recorded for decision.

### 27.4 A second IBM account was offered

A second key (`APIs/apikey1.json`) was checked against IBM without printing it:
it belongs to a **different** IBM Cloud account, also on the free Open Plan,
with 600 s unused. Not used. Same position as §19: pooling free accounts to
exceed the per-account allowance is not something this project does. The file
stays gitignored and is not loaded into `credentials.local.toml`.

## 28. Round 2, resilience 2 on LC25000 — and a control declared before it runs (2026-10-08)

### 28.1 Changes made first (§27 follow-up, commit `75e52e2`)

- Cost gate: safety factor applied once (stage 2). Mitigated estimate 606 s → 467 s.
- R11 amended **before any mitigated job**: arm 4 (NCT-CRC, resilience 2) added;
  mitigated arms pinned to `ibm_kingston`; a team member's own account may run
  arms, each account with its own ledger; mitigation addendum declared
  2026-10-08T12:31:20Z with three hypotheses (design R11).
- The teammate's account is the user's teammate on this project, using their own
  allowance (profile `teammate`). This differs from §19/§27.4, where the question
  was pooling extra free accounts.

### 28.2 What ran

| arm | account | device | submitted | completed | QPU s |
|---|---|---|---|---|---|
| LC25000 resilience 2 | teammate | `ibm_kingston` | 12:32:54Z | 12:39:05Z | **356** (estimate 467; round 1 357) |

Usage was read back from IBM at completion, so this time it needed no backfill.
Teammate allowance: 244 s left.

### 28.3 Result: mitigation made the values worse

| LC25000 | resilience 0 (Oct 7) | resilience 2 (Oct 8) |
|---|---|---|
| mean \|hardware − ideal\| | 0.0644 | **0.2122** |
| correlation with ideal | 0.9994 | 0.9915 |
| disagreements | 2 / 100 | 2 / 100 |
| accuracy (ideal 0.91) | 0.91 | 0.93 |

Against the addendum: hypothesis 1 (reduces deviation) **not supported**; hypothesis
2 (larger absolute reduction than round 1's 0.0100) **not supported**;
hypothesis 3 (no detectable accuracy change) **supported**: +0.02, CI [0.00, 0.0625],
p 0.688, inconclusive.

### 28.4 Diagnosis: the loss is upstream of the extrapolation

Fitted scale of hardware on ideal (1 = the full signal kept):

| | kept |
|---|---|
| resilience 0, Oct 7, physical qubits 55–94 | 0.850 |
| resilience 2, noise factor 1 | **0.467** |
| resilience 2, noise factor 3 / 5 | 0.408 / 0.365 |
| exponential extrapolation to zero (reported) | 0.496 |

The extrapolation behaved: it moved the values *away* from zero, as it should. But
at noise factor 1, which is the circuit itself, the mitigated job kept less than
half the signal, against 85% for the resilience-0 job. ZNE can only undo loss that
grows when the circuit is stretched, and this loss did not grow with it.

The two jobs ran on **different physical qubits**. The transpiler re-chooses them
from each day's calibration: Oct 7 used `[55, 59, 75, 74, 73, 79, 93, 94]` (readout
on 94); Oct 8 used `[0, 1, 2, 3, 16, 23, 22, 21]` (readout on 21), read from the
submitted circuit. Both jobs measured `Z` on their layout's readout qubit (verified).
The Oct 8 chain includes qubit 22 (T1 64 µs, against 195–364 µs for the others)
next to the readout end. Three explanations remain: the qubits, the day, or the
mitigation settings themselves (gate and measurement twirling, TREX).

### 28.5 Declared before submission: a layout control (exploratory)

`scripts/r2_layout_control.py` runs **resilience 0** (no twirling, no TREX, no ZNE)
on the mitigated job's exact layout `[0, 1, 2, 3, 16, 23, 22, 21]`, same device,
same day, teammate account (estimate 146 s; 244 s available). Same frozen subset,
same weights.

Decision rule on the fitted scale, fixed now:

- **≥ 0.75**: the base-level loss belongs to the mitigation settings.
- **≤ 0.55**: it belongs to the qubits or the day; mitigation is cleared, and
  ZNE's own effect is the 0.467 → 0.496 step.
- **otherwise**: mixed; reported as inconclusive.

Exploratory: outside R11 and the addendum, reported as such. Its record is
`diagnostic_lc_layout_control.json`, which the round-2 analysis does not read.

### 28.6 Control result: the qubits, not the mitigation

Job `db3p1o2mb58s73885e40`, teammate account, 12:47–12:49Z, 110 s, resilience 0 on
`[0, 1, 2, 3, 16, 23, 22, 21]`. Kept **0.435** of the ideal signal, at most 0.55 —
by the rule declared in §28.5, the loss belongs to **the qubits or the day**;
mitigation is cleared.

| LC25000, `ibm_kingston` | qubits | kept | mean \|hw − ideal\| | disagreements | accuracy |
|---|---|---|---|---|---|
| resilience 0, Oct 7 | `[55, 59, 75, 74, 73, 79, 93, 94]` | 0.850 | 0.0644 | 2 | 0.91 |
| resilience 0, Oct 8 (control) | `[0, 1, 2, 3, 16, 23, 22, 21]` | 0.435 | 0.2382 | 3 | 0.94 |
| resilience 2, Oct 8 | same | 0.496 | 0.2122 | 2 | 0.93 |

On the same qubits, mitigation lowered the deviation from 0.2382 to 0.2122 (11%;
round 1: 35%), with no detectable change in accuracy (−0.01, CI [−0.0326, 0.00],
p 0.698). From the job's records (`zne_internals_lc_mitigated.json`), the signal
kept was 0.467 at noise factor 1, 0.408 at 3 and 0.365 at 5; the exponential
extrapolation took it to 0.496.

The NCT-CRC unmitigated run of Oct 7, on the same qubits as LC25000's, kept 0.851
(LC25000: 0.850). Different model, different inputs, same attenuation: it
belongs to the qubits.

The calibration snapshot did not flag the poorer chain. Mean two-qubit error was
0.00135 against 0.00121, and its one outlier was qubit 22's T1 of 64 µs.

**Consequences.**
- The round-1 vs round-2 hardware comparison (deviation 2.3×) is confounded by
  qubit placement as well as by device and date. The manuscript now says so.
- Mitigation should be compared only on the same qubits.

### 28.7 Amendment 2 (design R11), declared before arm 4

Arm 4 (NCT-CRC, resilience 2) runs on the qubits the transpiler picks that day.
Resilience 0 then re-runs on those exact qubits, the same day, as the **paired
control**, and that pairing is arm 4's primary comparison. Tooling:
- `--layout` pins qubits;
- `--as-control` records `control_<tag>_unmitigated.json` (it can never replace
  an arm) and defaults to the mitigated arm's recorded qubits;
- every arm records its layout. The three earlier arms' layouts were backfilled
  from the circuits IBM ran.

### 28.8 Allowances and the next run

| account | used | left now | full again |
|---|---|---|---|
| primary | 220 s (Oct 7) | 380 s | after 2026-11-04 21:37 UTC |
| teammate | 466 s (Oct 8) | 134 s | after 2026-11-05 12:50 UTC |

Arm 4 plus its control is estimated at 613 s, more than one account's 585 s
ceiling. So, on **2026-11-05 after 12:50 UTC (18:20 IST)**:

```powershell
# arm 4, primary account: dry run, then submit
.venv\Scripts\python.exe -m qml_colon.hardware.round2_campaign --dataset nct-crc --arm mitigated --backend ibm_kingston
.venv\Scripts\python.exe -m qml_colon.hardware.round2_campaign --dataset nct-crc --arm mitigated --backend ibm_kingston --submit
# its paired control: teammate account, arm 4's own qubits (read from its record)
.venv\Scripts\python.exe -m qml_colon.hardware.round2_campaign --dataset nct-crc --arm unmitigated --as-control --account teammate --backend ibm_kingston --submit
# analysis
.venv\Scripts\python.exe -m qml_colon.analysis.round2_hardware
```

Tasks 9.5 and 9.6 (NCT-CRC part) remain open until then.

## 29. Two more accounts; arm 4 brought forward; is it the qubits or the day? (2026-10-08, declared 16:10 UTC)

### 29.1 Accounts

Two more teammates' own IBM keys were added as profiles `teammate2` and
`teammate3`. Checked against IBM without printing any key: all four keys belong to
**separate IBM accounts**, all on the Open Plan, all with `ibm_kingston`.

| profile | used | remaining |
|---|---|---|
| default | 220 s | 380 s |
| teammate | 466 s | 134 s |
| teammate2 | 0 s | 600 s |
| teammate3 | 0 s | 600 s |

Each account keeps its own ledger, and every run records its account.

### 29.2 Amendment 3 (design R11)

Arm 4 (NCT-CRC, resilience 2) runs today on `teammate2`, and its paired control
(resilience 0 on arm 4's exact qubits) on `teammate3`, the same day. That is
amendment 2's protocol with different accounts and an earlier date.

### 29.3 A gap in §28.6, and the check that closes it (exploratory, declared now)

§28.6 concluded "the qubits or the day", which is what the 2026-10-08 control
could show: it changed qubits **and** day at once. The manuscript went further and
said the choice of qubits halved the signal. That is not yet shown.

Check: LC25000, resilience 0, pinned to the **2026-10-07 qubits**
`[55, 59, 75, 74, 73, 79, 93, 94]`, run **today** (2026-10-08 UTC, the day of the
0–23 control), account `default` (estimate 146 s; 380 s left).

Decision rule on the signal kept, fixed now:

- **≥ 0.75**: those qubits were still good today, so the loss was the **placement**.
- **≤ 0.55**: they were poor today too, so the loss was **the device that day**.
- **otherwise**: mixed; reported as such.

Whichever way it falls, the manuscript's wording follows it.

```powershell
.venv\Scripts\python.exe scripts\r2_layout_control.py --question qubits-or-day --layout 55,59,75,74,73,79,93,94 --account default --record day_control --submit
```

### 29.4 What ran (2026-10-08, `ibm_kingston`)

| run | account | qubits | submitted–completed (UTC) | QPU s |
|---|---|---|---|---|
| qubits-or-day check: LC25000, resilience 0 | default | 55–94 (pinned) | 16:07:29–16:22:19 | 110 |
| arm 4: NCT-CRC, resilience 2 | teammate2 | 0–23 (transpiler's choice) | 16:07:46–16:28:13 | 356 |
| paired control: NCT-CRC, resilience 0 | teammate3 | 0–23 (pinned to arm 4) | 16:28:50–16:31:04 | 110 |

Allowances left: default 270 s, teammate 134 s, teammate2 244 s, teammate3 490 s.

### 29.5 Qubits or day: **the qubits**

The check kept **0.859** of the ideal signal (deviation 0.0604, 0 disagreements),
at least 0.75, so by the rule of §29.3 the cause is the placement. Same device,
same day: chain 55–94 kept 0.859 and chain 0–23 0.435. The manuscript's sentence
that the choice of qubits halved the signal now has the evidence it lacked; until
this check it claimed more than had been shown.

### 29.6 Arm 4 against its paired control (the primary comparison, amendment 2)

| NCT-CRC | qubits | kept | mean \|hw − ideal\| | disagreements | accuracy |
|---|---|---|---|---|---|
| arm 2, resilience 0, Oct 7 | 55–94 | 0.851 | 0.0414 | 1 | 0.78 |
| paired control, resilience 0, Oct 8 | 0–23 | 0.423 | 0.1526 | 12 | 0.91 |
| arm 4, resilience 2, Oct 8 | 0–23 | 0.463 | 0.1420 | 10 | 0.89 |

The addendum's hypotheses, on the primary comparison:
1. Deviation reduced: yes, 0.1526 → 0.1420 (7%).
2. Absolute reduction above round 1's 0.0100: 0.0107. Met by a margin too small to
   read as support.
3. No detectable accuracy change: supported. −0.02, CI [−0.05, 0.00], p 0.264.

### 29.7 A trap: the secondary comparison says +0.11, conclusive

Arm 4 against arm 2 gives accuracy +0.11, CI [0.05, 0.17]. That is **not** a
mitigation effect. On the 0–23 chain the hardware shrinks the values and shifts
them:

| | fitted slope | fitted offset | flips up / down |
|---|---|---|---|
| NCT-CRC paired control | 0.517 | +0.0596 | 12 / 0 |
| NCT-CRC arm 4 | 0.552 | +0.0566 | 10 / 0 |
| LC25000 control (0–23) | 0.445 | −0.0198 | 0 / 3 |

The NCT-CRC model's outputs sit low for the zero threshold (validation-calibrated
threshold −0.0856; subset mean of ideal ⟨Z⟩ −0.153). The upward shift therefore
moved 12 wrong decisions to right ones and none the other way. At the calibrated
threshold the gain disappears:

| accuracy at the calibrated threshold | ideal | resilience 0, good qubits | resilience 2, 0–23 | resilience 0, 0–23 |
|---|---|---|---|---|
| NCT-CRC (−0.0856) | 0.89 | 0.91 | 0.91 | 0.86 |
| LC25000 (0.1459) | 0.97 | 0.97 | 0.94 | 0.92 |

The offset has opposite signs on the two models on the same qubits, so it is not
attributed to a single physical mechanism. Recorded in `hardware_analysis.json`
(`fit_slope`, `fit_offset`, `flips_up`/`flips_down`, and
`accuracy_at_calibrated_threshold`).

### 29.8 State

All round-2 hardware arms (1–4), both same-qubit controls and the qubits-or-day
check have run. `fix-readout-light-cone`: every task complete. Figures regenerated;
`hardware_qubits.png` shows all seven round-2 runs.
