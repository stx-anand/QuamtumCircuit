# 09 — Every Result in One Place

All numbers come from recorded artifacts under `artifacts/`. Reproduce with
`python -m qml_colon.reproduce --all`.

**Sections 9.1–9.14 are the LC25000 internal arm.** The NCT-CRC
external-validation arm is §9.15. Method for that arm:
`15-external-validation.md`.

## 9.1 Dataset and split

| quantity | value |
|---|---|
| Source | LC25000 colon subset |
| Images | 10,000 (5,000 adenocarcinoma, 5,000 benign) |
| Resolution | 768 × 768 RGB JPEG |
| Original tissue tiles | ~500 |
| **Prototype groups recovered** | **506** (249 aca, 257 benign) |
| Group size: mean / median | 19.76 / 20.0 |
| Group size: min / max | 1 / 53 |
| Groups spanning both classes | 0 |
| Groups with < 5 members | 9 (warned, recorded) |

### The frozen split (seed 20260816)

| split | groups | images | aca | benign | % aca |
|---|---|---|---|---|---|
| train | 354 | 7,116 | 3,500 | 3,616 | 49.18% |
| validation | 75 | 1,410 | 742 | 668 | 52.62% |
| test | 77 | 1,474 | 758 | 716 | 51.42% |

Split content hash: `b079cd6ae454220f…`
Working-set hash: `84f335bd6f3ed9b1…`

## 9.2 Feature pipeline

| quantity | value |
|---|---|
| Backbone | ResNet18, `IMAGENET1K_V1`, frozen, head → Identity |
| Embedding dimension | 512 |
| Input size | 224 × 224 |
| Device | CUDA — RTX 4060 Laptop GPU |
| Throughput | ~95 images/s (10,000 in ~1.8 min) |
| PCA components | 8 |
| **Explained variance** | **50.31%** |
| Encoding range | `[0, π]` |
| Values clipped | 23 of 80,000 (0.03%) |

Explained variance by component: 17.65%, 8.63%, 6.45%, 5.50%, 3.61%, 2.98%,
2.80%, 2.69%.

Clipping detail:

| split | clipped | worst overshoot | interpretation |
|---|---|---|---|
| train | 6 | 3.26e-07 | float32 rounding |
| validation | 7 | 0.244 | genuine extrapolation |
| test | 10 | 0.454 | ~14% of the π range |

## 9.3 The model

| quantity | value |
|---|---|
| Qubits | 8 |
| Encoding | RY angle, 1 repetition, linear entanglement |
| Ansatz | RealAmplitudes, 2 repetitions, linear entanglement |
| Input parameters | 8 |
| **Trainable parameters** | **24** |
| Total gates | 46 (32 `ry`, 14 `cx`) |
| **Two-qubit gates** | **14** |
| Depth | 13 |
| Observable | `IIIIIIIZ` (Pauli-Z on qubit 0) |
| Threshold | 0.0 |
| Parameter-shift evaluations per sample | 48 (weights) |

## 9.4 Architecture sweep

3 epochs × 320 samples, learning rate 0.2:

| fm reps | ansatz reps | weights | depth | 2q gates | val accuracy | seconds |
|---|---|---|---|---|---|---|
| 1 | 1 | 16 | 10 | 7 | 0.8887 | 42.7 |
| **1** | **2** | **24** | **13** | **14** | **0.9553** | 78.7 |
| 2 | 1 | 16 | 13 | 14 | 0.8199 | 56.0 |
| 2 | 2 | 24 | 16 | 21 | 0.8667 | 102.0 |
| 2 | 3 | 32 | 19 | 28 | 0.9014 | 166.3 |

## 9.5 Training

| quantity | value |
|---|---|
| Epochs | 20 |
| Samples per epoch | 2,000 (subsampled from 7,116) |
| Batch size | 32 |
| Learning rate | 0.2 (Adam) |
| Wall-clock | 2,957.91 s ≈ 49.3 min |
| Projected (from first steps) | 3,096.57 s (within 4.7%) |
| **Best epoch** | **13** |
| **Best validation accuracy** | **0.9560** |
| Loss | 0.5170 → 0.4456 |
| Stop reason | `completed_all_epochs` |
| Test reads during training | **0** |

### For comparison — the superseded ZZ encoding

| quantity | ZZ encoding | angle encoding |
|---|---|---|
| Loss | flat 0.987 → 1.004 | 0.5170 → 0.4456 |
| Train accuracy | ~0.53 | ~0.91 |
| **Validation accuracy** | **0.5716** | **0.9560** |

## 9.6 Simulator performance

| batch | forward ms/sample | backward ms/sample | evals/s |
|---|---|---|---|
| 8 | 2.16 | 108.57 | 442 |
| 32 | 2.09 | 130.54 | 368 |
| 128 | 2.62 | 146.34 | 328 |

Estimator comparison (same load, back to back):

| estimator | forward | backward |
|---|---|---|
| `StatevectorEstimator` | 1.54 ms | **81.5 ms** |
| Aer `EstimatorV2` (CPU) | **0.42 ms** | 122.4 ms |

## 9.7 Shot-noise bridge

Exact accuracy on 400 validation samples: **0.9475**
Median decision margin: **0.4521**

| shots | σ | accuracy | drop vs exact | flipped | within 2σ |
|---|---|---|---|---|---|
| 256 | 0.0625 | 0.9394 ± 0.0051 | +0.0081 | 2.1% | 10.5% |
| 1,024 | 0.0313 | 0.9434 ± 0.0033 | +0.0041 | 0.8% | 6.0% |
| **4,096** | 0.0156 | 0.9469 ± 0.0021 | **+0.0006** | 0.25% | 1.8% |
| 16,384 | 0.0078 | 0.9463 ± 0.0018 | +0.0013 | 0.13% | 1.0% |

Margin-to-noise ratio at 4,096 shots: **≈ 29×**. Verdict: **PASS**.

## 9.8 Hardware

| | |
|---|---|
| Device | `ibm_marrakesh` (Heron r2, 156 qubits) |
| Basis gates | `cz, id, rz, sx, x` |
| Queue at submission | 0 |
| Shots | 4,096 |
| Evaluation subset | 100 samples, 50/50, 56 prototype groups |
| Mean two-qubit gate error | **0.00192** |
| Implied circuit fidelity | **0.9735** |

Jobs: `da1hqpe3kjvs7386osog` (unmitigated), `da1hrq4dedkc73er2hl0` (mitigated).

### The headline result

| arm | accuracy | mean abs dev from ideal | correlation | disagreements |
|---|---|---|---|---|
| ideal | 0.9800 | — | 1.0000 | — |
| **unmitigated** | **0.9800** | 0.0282 | 0.9992 | **0 / 100** |
| mitigated | 0.9700 | 0.0182 | 0.9991 | 1 / 100 |

### Transpilation arms

| arm | depth | 2q gates | total gates |
|---|---|---|---|
| untranspiled | 16 | 21 | 61 |
| conventional | 54 | 21 | 215 |
| AI (local) | 54 | 21 | 215 |

Routing multiplier: **1.00**. AI versus conventional ratio: **1.00** on both
depth and gate count.

## 9.9 Statistical comparisons

| arm | accuracy | 95% CI (56 groups) | AUC |
|---|---|---|---|
| ideal | 0.9800 | [0.9485, 1.0000] | 0.9868 |
| unmitigated | 0.9800 | [0.9485, 1.0000] | 0.9856 |
| mitigated | 0.9700 | [0.9333, 1.0000] | 0.9840 |

| comparison | difference | 95% CI | p | verdict |
|---|---|---|---|---|
| unmitigated vs ideal | +0.0000 | [0.0000, 0.0000] | 1.0000 | **inconclusive** |
| mitigated vs ideal | −0.0100 | [−0.0326, 0.0000] | 0.7275 | **inconclusive** |
| mitigated vs unmitigated | −0.0100 | [−0.0326, 0.0000] | 0.7275 | **inconclusive** |

## 9.10 Classical baselines (full test split, 1,474 images, 77 groups)

| arm | accuracy | 95% CI | balanced acc | F1 | AUC |
|---|---|---|---|---|---|
| logistic regression | 0.9640 | [0.9361, 0.9866] | 0.9636 | 0.9655 | 0.9957 |
| **SVM (RBF)** | **0.9790** | [0.9575, 0.9946] | 0.9785 | 0.9798 | 0.9956 |
| MLP | 0.9654 | [0.9399, 0.9866] | 0.9648 | 0.9670 | 0.9947 |

## 9.11 Cost audit

| arm | estimated | actual | ratio |
|---|---|---|---|
| unmitigated | 5.3 s | 111 s | 20.9× |
| mitigated | 29.8 s | 357 s | 12.0× |
| **total** | **35.1 s** | **468 s** | **13.33×** |

| | |
|---|---|
| Monthly ceiling | 600 s |
| Consumed | 468 s (**78%**) |
| Predicted share | 6% |
| Remaining | 132 s |

Recalibration:

| parameter | before | after |
|---|---|---|
| seconds per shot | 1.20e-05 | 2.71e-04 measured × 1.3 safety |
| resilience-2 multiplier | 6.0 | 3.22 measured × 1.3 safety |
| estimate for the same campaign | 35.1 s | **752.4 s** (now refused) |

## 9.12 Circuit cost progression

| configuration | raw 2q | transpiled 2q | implied fidelity @ 0.3% |
|---|---|---|---|
| ZZ + full entanglement (original plan) | 168 | 394 | 0.306 |
| + linear entanglement (D10) | 42 | 42 | 0.881 |
| + angle encoding, 1 rep (D11 + sweep) | **14** | **14** | **0.959** |

**28× reduction** in transpiled two-qubit gates.

## 9.13 The comparison to avoid making

Quantum: **0.9800** on a 100-sample hardware subset (56 groups).
Classical SVM: **0.9790** on the full 1,474-image test split (77 groups).

The quantum figure is nominally higher. **This is not evidence of anything.** The
two are measured on different sample sets, and their group-level intervals
overlap substantially.

If asked directly: *"They are not comparable, and the study is not powered to
rank them."*

## 9.15 External validation — NCT-CRC

A second, **patient-disjoint** dataset, added to answer the question LC25000
cannot: does this transfer to different patients, scanners and laboratories?
Method and caveats in `15-external-validation.md`.

### Data

| quantity | value |
|---|---|
| Source | Kather et al., Zenodo `1214456` |
| Train pool | `NCT-CRC-HE-100K`: 23,080 TUM+NORM images (TUM 14,317 / NORM 8,763) |
| Test | `CRC-VAL-HE-7K`: **1,974** images (TUM 1,233 / NORM 741) — a separate patient cohort |
| Split | train 19,618 / validation 3,462 / test 1,974 |
| Class balance | 62.0% TUM train and validation, 62.5% test |
| **Majority-class rate on test** | **0.6246** |
| Grouping within a set | one group per image — **no patient IDs are distributed** |
| Split manifest hash | `cdb843fb0ae4` |

Counts were read from each archive's zip central directory. This caught a real
error: the test set was first recorded as 1,235 TUM from the literature, and the
archive contains 1,233.

### Feature pipeline — identical code

| | LC25000 | NCT-CRC |
|---|---|---|
| Backbone | frozen ResNet18 | **same, unmodified** |
| Input size | 768×768 downsampled to 224 | **224×224 native, no resize** |
| PCA components | 8 | 8 |
| Variance retained | 50.31% | **48.47%** |
| PCA fit samples | 7,116 (train) | 19,618 (train) |
| Values clipped to `[0, π]` | 23 | 14 |
| Feature artifact hash | — | `e42f9c19d6b5` |

`features/nct_pipeline.py` imports `features.extract` and `features.reduce`
unchanged. PCA is re-fitted on NCT training rows — the procedure is shared, no
fitted parameter is.

### Classical baselines on the patient-disjoint holdout

1,974 images, one group per image, 2,000 bootstrap replicates, seed 20260816.

| arm | accuracy | 95% CI | **balanced acc** | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **logistic regression** | 0.9412 | [0.9301, 0.9509] | **0.9379** | 0.9529 | 0.9815 |
| MLP | 0.9326 | [0.9220, 0.9433] | 0.9251 | 0.9466 | 0.9766 |
| SVM (RBF) | 0.9225 | [0.9108, 0.9341] | 0.9175 | 0.9379 | 0.9756 |

Balanced accuracy is the metric of record here, because the 0.6246 majority rate
would flatter a degenerate classifier on raw accuracy.

### The Day-1 gate

| | |
|---|---|
| Rule, pre-declared | best classical balanced accuracy ≥ 0.85 |
| Result | **0.9379**, CI [0.9258, 0.9488] |
| Verdict | **PASS** |
| Artifact | `artifacts/nct/gate.json` |

### What it establishes

**The representation transfers across cohorts.** 0.9379 balanced accuracy on
different patients, a different institution, a different scanner and a different
staining batch.

Two things worth saying out loud:

1. **Performance drops, and that is the point.** 0.9379 balanced accuracy
   externally versus 0.9790 accuracy on the LC25000 group-disjoint test split.
   The ~4-point gap is the measurable cost of domain shift. A dataset that
   produced *no* drop would not be testing generalisation.

2. **The baseline ranking flips.** SVM is strongest on LC25000 and weakest here;
   logistic regression is the reverse. Relative ordering of classifiers is not
   stable across domains — a direct caution against over-reading small gaps
   between arms on one dataset, quantum included.

### The quantum arm on the external cohort

Training: 20 of 20 epochs, configuration unchanged from LC25000, best epoch 11,
best validation accuracy **0.7117**, 68.7 min wall time, **0 test reads during
training**. Validation accuracy never left the 0.64–0.71 band and the loss
oscillated between 0.77 and 0.85 after epoch 2.

On the sealed 1,974-image holdout:

| arm | accuracy | 95% CI | balanced acc | F1 | **ROC-AUC** |
|---|---|---|---|---|---|
| quantum, `⟨Z₀⟩ > 0` (pre-declared) | 0.5193 | [0.4975, 0.5410] | 0.4954 | 0.6057 | **0.5039** |
| quantum, validation-calibrated `> +0.0741` | 0.4904 | [0.4671, 0.5132] | 0.4957 | 0.5377 | **0.5039** |
| logistic regression | 0.9412 | [0.9301, 0.9509] | **0.9379** | 0.9529 | 0.9815 |
| MLP | 0.9326 | [0.9220, 0.9433] | 0.9251 | 0.9466 | 0.9766 |
| SVM (RBF) | 0.9225 | [0.9108, 0.9341] | 0.9175 | 0.9379 | 0.9756 |

**The quantum arm is at chance.** Balanced accuracy 0.4954, AUC 0.5039, with the
accuracy interval straddling 0.50. Both threshold rules give the *identical* AUC
by construction — which is the point of reporting it: there is no ranking left
for a threshold to exploit.

### The headline contrast

| | internal (LC25000) | external (NCT-CRC) |
|---|---|---|
| Quantum | **0.9800** accuracy, AUC 0.9875 | **0.5193** accuracy, **AUC 0.5039** |
| Best classical | 0.9790 accuracy | 0.9412 accuracy, 0.9379 balanced |
| | quantum matches its controls | **quantum fails; controls hold** |

### What has been ruled out

| candidate explanation | evidence against |
|---|---|
| Validation leakage (one group per image) | the classical arms share the identical split; their val→test AUC drop is −0.003 to +0.012 |
| The features do not transfer | classical arms reach 0.976–0.982 test AUC on the same 8 components |
| The circuit lacks capacity | the identical 24-parameter circuit reaches validation AUC 0.9926 on LC25000 |

### Covariate shift, measured

Per-PCA-component shift between the split a model was fitted on and the split
it is scored on, in training standard deviations:

| arm | max \|shift\| | val AUC | test AUC | drop |
|---|---|---|---|---|
| quantum, LC25000 | **0.156 SD** | 0.9926 | 0.9875 | +0.005 |
| quantum, NCT-CRC | **0.623 SD** | 0.7715 | 0.5039 | **+0.268** |
| classical, NCT-CRC | 0.623 SD | 0.979–0.988 | 0.976–0.982 | ≈0 |

LC25000's test split is group-disjoint but from the same collection, so its
features barely move and the circuit transfers intact. NCT-CRC's test split is a
different cohort from a different archive; its features move four times as far
(+0.62 SD on component 5, −0.53 SD on component 0). Validation, drawn from the
same archive as train, tracks train almost exactly — which is **why validation
gave no warning**.

### The proposed mechanism, and its open confound

`⟨Z₀⟩` is a bounded, *periodic* function of the inputs: each feature enters as
`RY(xᵢ)`, so the expectation is built from products of `cos(xᵢ)` and `sin(xᵢ)`.
Features occupy `[0, π]`, so a half-SD shift can carry a sample across a turning
point where the response flattens or inverts. A linear decision function has no
turning points and degrades smoothly. That would make a trigonometric classifier
structurally more brittle to covariate shift than a linear one on identical
inputs — a claim about variational circuits generally, not about this dataset.

**The confound, stated plainly:** the NCT circuit is *also* weakly trained
(validation AUC 0.7715 against 0.9926 on LC25000). A model that never found a
strong direction has nothing robust to transfer, which produces the same
collapse for an ordinary reason.

### The class-weighted secondary arm (D13)

Declared before any test number existed. The correction worked exactly as
derived — validation mean `⟨Z₀⟩` moved from **+0.192 to −0.018**, centred on the
threshold — and transfer still failed:

| arm | validation AUC | test AUC | 95% CI | P(AUC < 0.5) |
|---|---|---|---|---|
| pre-declared | 0.7715 | 0.5039 | [0.4766, 0.5303] | 0.382 |
| class-weighted | 0.7671 | **0.4501** | **[0.4242, 0.4761]** | **1.000** |

**Read the difference between those two rows carefully.** The pre-declared arm
straddles 0.50 — indistinguishable from chance, which is what an under-fitted
model gives you. The class-weighted arm sits **entirely below** 0.50: all 2,000
bootstrap replicates ranked below chance, while the same model reaches 0.7671 on
validation. Its ranking is not missing but **inverted** — signal with the wrong
sign on the new cohort.

That matters because **under-fitting predicts a drift to 0.50, not a consistent
flip.** A sign inversion is precisely what the periodicity account predicts: a
shift that carries samples across a turning point of `cos`/`sin` does not flatten
the response, it reverses it.

**How much this proves.** More than the first arm alone; less than a clean
demonstration. One arm inverts significantly, one sits at chance, and neither
reached the strong external fit (val AUC ~0.95) that the pre-declared decision
table required to call brittleness established. Supported, not proven.

**Exam point.** If asked "couldn't it just be undertrained?" — partly, and we say
so. But an undertrained model lands *at* chance. One of our two arms lands
significantly *below* it while scoring 0.77 on validation, and that asymmetry is
information about the mechanism, not noise.

**Exam point.** Asked "so does your quantum classifier work?", the defensible
answer is: *on held-out data from the same collection, yes, and it matches its
classical controls. On an independent patient cohort, no — it falls to chance
while the same controls on the same features stay at 0.94. The second result is
the one a clinical reader should care about, and only external validation
reveals it.*

## 9.16 Project scale

| | |
|---|---|
| Source code | 9,438 lines across 45 modules |
| Tests | 4,610 lines across 21 files |
| Tests passing | **410** (427 collected; 17 need data, network or credentials) |
| Recorded artifacts | 43, manifest verified in both directions |
| Figures | 7, all regenerable from artifacts |
| Datasets | 2 — LC25000 (internal) and NCT-CRC (external) |

---

**Next:** `10-design-decisions.md`
