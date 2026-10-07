# A Hybrid Classical–Quantum Classifier for Colon Histopathology: Faithful Hardware Execution, a Leakage-Controlled Protocol, and Failure to Transfer Across Patient Cohorts

**Draft — internal review.** Every quantitative claim is generated from recorded
artifacts and verified by `python -m qml_colon.reproduce --all`.

---

## Abstract

We evaluate an 8-qubit hybrid classical–quantum classifier on colon
histopathology images across ideal simulation, IBM Quantum Heron hardware, and
an independent patient cohort. Three findings dominate.

First, a methodological one that applies beyond quantum machine learning:
LC25000's 10,000 colon images derive from only 500 source tiles by rotation and
flip augmentation, so a random train/test split places near-duplicates on both
sides with high probability. Under a prototype-group-disjoint split, matched
classical baselines on the same 8 principal components reach 0.9640–0.9790
accuracy — credible figures, and notably *below* much of the published LC25000
literature.

Second, an execution result: the quantum model reproduced its ideal simulator
exactly on real hardware. Across 100 held-out samples the unmitigated hardware
arm achieved 0.9800 accuracy against an ideal 0.9800, with zero prediction
disagreements and a correlation of 0.9992. Zero-noise extrapolation with gate
twirling reduced expectation-value error by 35% but produced no accuracy
benefit, because the unmitigated arm was already at ceiling; the difference is
not statistically distinguishable from zero.

Third, and most consequential for any clinical reading: the model does not
transfer. We retrained the same pipeline on NCT-CRC-HE-100K and tested on
CRC-VAL-HE-7K, a patient-disjoint cohort published by the dataset's authors.
Matched classical baselines on the same 8 components reach 0.9379 balanced
accuracy on the 1,974-image holdout; the quantum circuit reaches ROC-AUC 0.5039,
indistinguishable from chance. A second quantum arm, specified before any test
result and correcting a class-imbalance bias in the training objective, scored
0.4501 (95% CI 0.4242–0.4761): significantly *below* chance, an inverted
ranking rather than an absent one. We exclude validation leakage, feature
degradation and circuit capacity as causes, and propose the periodicity of the
expectation-value readout under a measured 0.62 standard-deviation covariate
shift as a supported but unestablished mechanism.

Reaching the hardware regime required three design corrections, each reducing
circuit cost: linear rather than all-to-all entanglement to match the heavy-hex
topology, RY angle encoding rather than a ZZ feature map, and a reduced encoding
depth. Together they cut transpiled two-qubit gates from 394 to 14. We also
report a cloud execution cost audit in which our own pre-submission estimate
under-predicted actual QPU consumption by 13.33x.

We make no claim of quantum advantage. Internally, the quantum and classical
figures are measured on different sample sets and the study is not powered to
rank them; externally, the classical arms hold and the quantum arm does not. An
internal split alone — even a correctly grouped one — would have reported the
first result and left a reader to assume the second.

---

## 1. Introduction

Variational quantum classifiers are among the most studied near-term quantum
algorithms, and medical imaging is a recurring application target. Three
obstacles sit between such a model and a credible result: the model must be
executable at useful fidelity on real hardware; the evaluation protocol must not
leak information between training and test; and the result must survive a
change of patient cohort, which no split of a single dataset can test.

This work addresses all three on a single task — binary classification of
colon adenocarcinoma against benign colon tissue — and reports what happened,
including the parts that did not work. The third obstacle is where the model
fails.

Our contributions:

1. **A leakage-controlled LC25000 protocol.** We split at the level of source
   tissue tiles rather than images, and compute all confidence intervals by
   resampling prototype groups. This lowers our reported accuracies relative to
   the literature, which we argue is the point.
2. **External validation, and a failure to transfer.** On an independent,
   patient-disjoint cohort the quantum arm falls to chance — and in a second,
   pre-specified arm significantly below it — while its classical controls on
   identical features hold. We exclude three ordinary explanations and identify
   a candidate mechanism specific to periodic expectation-value readouts.
3. **Hardware execution with no measurable degradation.** After three circuit
   design corrections, the model runs on a Heron r2 processor and reproduces
   ideal simulation exactly on the evaluated subset.
4. **A negative result about encoding and readout.** A ZZ feature map paired
   with a Pauli-Z expectation readout cannot learn, for a structural reason we
   make precise: the feature map prepares a phase state whose Z expectations are
   identically zero.
5. **A negative result about AI-assisted transpilation.** Once the ansatz
   topology matches the hardware topology, AI routing has nothing left to
   improve.
6. **A cost audit**, including our own estimation failure.

Prior work on barren plateaus (McClean et al. 2018; Cerezo et al. 2021) and on
exponential concentration in quantum kernels (Thanasilp et al. 2024) frames the
trainability limits of such models; a 2025 result argues that provable absence
of barren plateaus tends to imply classical simulability. At eight qubits we
operate well below the regime where these asymptotic results bite, and we say so
rather than invoking them as motivation. `related-work.md` gives the full survey.

---

## 2. Methods

### 2.1 Dataset and the leakage problem

LC25000 (Borkowski et al. 2019) contains 25,000 histopathology images in five
classes. We use the two colon classes: 10,000 images at 768×768, evenly split
between adenocarcinoma and benign tissue.

Critically, these 10,000 images were generated from **500 source tiles** (250
per class) by rotations of up to ±25° and horizontal/vertical flips. Each source
tile therefore contributes roughly 20 highly correlated images. A random 80/20
split places augmented siblings of the same tile in both training and test sets
with high probability, and the resulting accuracy measures memorization of a
tile rather than generalization to new tissue.

We recover the prototype grouping from a published clustering of the dataset and
validate it against the structural prior: 506 groups (249 adenocarcinoma, 257
benign), mean size 19.76, median 20, with no group spanning both class labels.

**The effective independent sample count is therefore ~506, not 10,000**, and
every statistic in this paper is computed accordingly.

The distributed copy of LC25000 ships pre-partitioned into "Test Set" and "Train
and Validation Set" directories. That partition is a random split of augmented
images and we discard it entirely, pooling all 10,000 images before applying our
own grouping.

### 2.2 Split protocol

Groups are assigned to train, validation and test in a 70/15/15 ratio,
stratified by class so balance holds by construction: 354/75/77 groups
(7,116/1,410/1,474 images), with per-split class balance within 2.6 percentage
points of even. The split is seeded, written to an immutable manifest, and
hashed into every downstream artifact so that an accidental re-split is
detectable rather than silent. The test split is sealed programmatically during
training — a read attempt raises rather than returning data.

### 2.3 Classical feature pipeline

A ResNet18 with ImageNet weights and its classification head replaced by an
identity produces 512-dimensional features; the backbone is frozen throughout.
PCA reduces these to 8 components (one per qubit), retaining 50.31% of variance,
and a MinMax transform maps them to `[0, π]`. **Both transforms are fitted on
training-split data only** — fitting on the full set would leak test structure
into the representation, a subtler failure than a bad split because it hides in
the transform rather than in the sample assignment.

The `[0, π]` range keeps rotation angles inside one half-period so distinct
feature values cannot alias onto the same quantum state. It is also a bandwidth
choice and therefore sets inductive bias, which we note rather than treat as
purely mechanical.

### 2.4 Quantum model

Eight qubits, one per component. Data is encoded by RY rotations; a
`RealAmplitudes` ansatz with 2 repetitions supplies 24 trainable weights. Both
stages use **linear** entanglement. The readout is a **single-qubit Pauli-Z**
expectation on one designated qubit, thresholded at zero.

The final circuit has depth 13 and **14 two-qubit gates**. Sections 2.5 and 4.2
explain why each of these choices differs from the conventional default, and
what the alternatives cost.

### 2.5 Three circuit design corrections

**Entanglement topology.** Qiskit's default all-to-all entanglement requires 28
qubit pairs on 8 qubits, but Heron is a heavy-hexagonal lattice of degree ≤ 3.
Transpiled against a real device, full entanglement expands from 168 to 394
two-qubit gates — a 2.35x routing penalty on top of its structural cost. Linear
entanglement transpiles with a routing multiplier of exactly **1.00**.

**Encoding.** A ZZ feature map prepares a *phase state*: all 2^n amplitude
magnitudes are equal, so every Pauli-Z expectation is identically zero and a
Z-basis readout is provably blind to the data. We measured `<Z> ≈ 1e-17` after
the feature map for every sample. Section 4.1 develops this.

**Encoding depth.** A sweep over feature-map and ansatz repetitions selected one
encoding repetition, which was both the most accurate and among the cheapest.

Figure `circuit_cost.png` shows the cumulative effect: transpiled two-qubit
gates fall from 394 to 14, and implied circuit fidelity at a 0.3% two-qubit
error rate rises from 0.306 to 0.959.

### 2.6 Training

The quantum layer is bound into a PyTorch graph via `TorchConnector` and trained
with parameter-shift gradients against an **exact** statevector estimator. We
set the estimator precision to zero explicitly: the default injects sampling
noise equivalent to roughly 4,096 shots, which would make the ideal reference
stochastic and confound the hardware comparison it anchors.

Training ran 20 epochs over 2,000 samples drawn fresh per epoch from the
training split, batch size 32, Adam at learning rate 0.2. Weights are promoted
from the best-validation epoch, not the last. Training is deterministic given
the recorded seeds.

### 2.7 Shot-noise bridge

Before spending metered QPU time we evaluated the trained model on a shot-based
simulator at the shot count the hardware arm would use, isolating sampling error
from device error. Exact statevector accuracy was 0.9475 on 400 validation
samples, with a median decision margin of 0.4521 — roughly 29x the shot noise at
4,096 shots. Accuracy loss from sampling alone was 0.0006. Figure
`shot_noise.png` shows the sweep.

### 2.8 Hardware execution

The target device is resolved at run time by least-busy selection filtered to
the Heron family; no device name is hardcoded. Execution used `ibm_marrakesh`
(Heron r2, 156 qubits) with a measured mean two-qubit gate error of 0.00192 on
the physical qubits used, implying a circuit fidelity of 0.9735 at 14 gates.

A **frozen evaluation subset** of 100 test-split samples was drawn by a seeded,
class-balanced procedure spanning 56 prototype groups, and recorded before the
first submission. Two matched arms ran over identical circuits, parameters,
samples and shot count (4,096): unmitigated at resilience level 0, and mitigated
at resilience level 2 (zero-noise extrapolation with gate twirling).

An **analysis plan** fixing arms, primary metric and significance threshold was
declared before results existed; its timestamp is verified to precede the
earliest job completion.

### 2.9 Statistics

All confidence intervals and significance tests resample **prototype groups**,
not images. Twenty rotations of one tile are not twenty independent
observations; a per-image bootstrap would report intervals roughly √20 ≈ 4.5x
too narrow. Arm comparisons use a paired bootstrap in which both arms are
resampled through the same group draw. A difference whose interval spans zero is
reported as **inconclusive**.

---

### 2.10 External validation on an independent cohort

Group-disjoint splitting removes the augmentation leak within LC25000, but it
cannot remove the fact that all 500 source tiles originate from a single
collection: training and test share scanner, staining protocol, laboratory and
patient cohort. The strongest claim an LC25000-only result supports is therefore
accuracy on held-out tiles from the same collection.

To test cross-cohort generalization we add an external validation arm on the
NCT-CRC colorectal histology datasets (Kather et al. 2018; Zenodo 1214456).
The authors publish a train/test division between `NCT-CRC-HE-100K` (86 slides)
and `CRC-VAL-HE-7K`, and the two sides are **patient-disjoint by construction**.
Because the division is the authors' and not ours, it cannot have been chosen
favourably.

To keep the task identical we use the two classes corresponding to our existing
labels: `TUM` (colorectal adenocarcinoma epithelium, label 1) and `NORM` (normal
colon mucosa, label 0). Counts were read from each archive's zip central
directory rather than quoted: 23,080 training-pool images (14,317 TUM / 8,763
NORM) and **1,974** test images (1,233 TUM / 741 NORM). The test set is 62.46%
TUM, so a constant majority classifier scores 0.6246; all metrics on this
dataset are therefore reported as balanced accuracy, the mean of per-class
recall, which scores that classifier at 0.50.

The feature pipeline is **unchanged**: the same frozen ResNet18, the same
reduction to 8 principal components, the same MinMax scaling to `[0, π]`,
implemented by the same modules. PCA and the scaler are re-fitted on NCT
training rows only — the procedure is shared across datasets, no fitted
parameter is. Eight components retain 48.47% of the variance, against 50.31% on
LC25000. One incidental difference: NCT-CRC tiles are 224×224, the backbone's
native input, so no resizing occurs where LC25000's 768×768 images are
downsampled.

A limitation we state rather than work around: **NCT-CRC filenames carry no
patient identifiers** (`TUM-TCGA-YYKLKLPC.tif`, where `TCGA` is a constant
literal across all entries). Tiles therefore cannot be grouped by patient
*within* either archive, and the train/validation division uses one group per
image. Tiles from one slide may fall on both sides of that division, so the
validation score is optimistic in the same way an ungrouped LC25000 split would
be. This affects model selection only. The reported test score is measured on
the authors' held-out cohort, which is never read during training, and is
unaffected.

Because five days of project time remained, a go/no-go criterion was fixed
before NCT features were extracted: the arm would proceed only if the best
classical baseline reached a balanced accuracy of 0.85 on the patient-disjoint
holdout. The baselines bound the representation: all four arms consume the same
8 numbers, so if a linear model, an RBF SVM and an MLP cannot separate the
classes on a new cohort, the variational circuit cannot either. Below the
threshold the planned output was a negative transfer result rather than a
trained model. The criterion, its metric and its rationale are recorded in
source and reproduced into the decision artifact.

## 3. Results

### 3.1 Classical baselines

On the identical 8 components and identical group split (full 1,474-image test
split, 77 groups):

| arm | accuracy | 95% CI | AUC |
|---|---|---|---|
| logistic regression | 0.9640 | [0.9361, 0.9866] | 0.9957 |
| SVM (RBF) | 0.9790 | [0.9575, 0.9946] | 0.9956 |
| MLP | 0.9654 | [0.9399, 0.9866] | 0.9947 |

Even a linear classifier reaches 0.9640, establishing that 50.31% retained
variance carries ample separable signal — the dimensionality reduction is not a
bottleneck.


### 3.1b External validation: classical arms on an independent cohort

On the NCT-CRC patient-disjoint holdout (1,974 images, one group per image,
2,000 bootstrap replicates):

| arm | accuracy | 95% CI | balanced accuracy | F1 | AUC |
|---|---|---|---|---|---|
| logistic regression | 0.9412 | [0.9301, 0.9509] | **0.9379** | 0.9529 | 0.9815 |
| MLP | 0.9326 | [0.9220, 0.9433] | 0.9251 | 0.9466 | 0.9766 |
| SVM (RBF) | 0.9225 | [0.9108, 0.9341] | 0.9175 | 0.9379 | 0.9756 |

The pre-declared criterion (best classical balanced accuracy ≥ 0.85) is met with
a wide margin: 0.9379, 95% CI [0.9258, 0.9488], against a 0.6246 majority-class
rate.

**The representation transfers across cohorts.** A frozen ImageNet-pretrained
ResNet18 reduced to 8 principal components separates tumour from normal colonic
mucosa at 0.9379 balanced accuracy on different patients, a different
institution, a different scanner and a different staining batch. This is the
claim the internal split cannot support, and the outcome was not guaranteed:
the go/no-go criterion existed because negative transfer was a plausible result.

Two secondary observations bear on how the comparisons in this paper should be
read. First, performance **drops** relative to the internal split — 0.9379
balanced accuracy externally against 0.9790 accuracy on the LC25000
group-disjoint test split. That gap is the measurable cost of domain shift, and
its presence indicates the external set is testing generalization rather than
resampling the same distribution. Second, the **ranking of the classical arms
inverts**: the RBF SVM is strongest on LC25000 and weakest here, with logistic
regression the reverse. The relative ordering of classifiers on 8 components is
therefore not stable across domains, which cautions directly against
over-interpreting small gaps between any two arms — including between the
quantum arm and its classical controls — on a single dataset.


### 3.1c External validation: the quantum arm fails to transfer

The variational circuit was trained on the NCT-CRC training split with the
configuration unchanged from the internal arm: 20 epochs of 2,000 subsampled
rows, batch 32, Adam at learning rate 0.2, MSE against targets in `{-1, +1}`,
checkpoint promoted on validation accuracy. The run completed all 20 epochs with
best validation accuracy **0.7117** at epoch 11, and the test split was read
zero times during training.

Evaluated on the 1,974-image patient-disjoint holdout:

| arm | accuracy | 95% CI | balanced accuracy | ROC-AUC |
|---|---|---|---|---|
| quantum, `⟨Z₀⟩ > 0` (pre-declared) | 0.5193 | [0.4975, 0.5410] | 0.4954 | **0.5039** |
| quantum, validation-calibrated | 0.4904 | [0.4671, 0.5132] | 0.4957 | **0.5039** |
| best classical (logistic regression) | 0.9412 | [0.9301, 0.9509] | 0.9379 | 0.9815 |

**The quantum arm is at chance on the external cohort.** Balanced accuracy
0.4954, ROC-AUC 0.5039, with the accuracy interval spanning 0.50. Because the
threshold is a monotone transform of the score, both decision rules yield the
identical AUC: there is no ranking for a calibrated threshold to exploit. The
classical arms, trained on the same 19,618 rows and consuming the same eight
components, retain 0.92–0.94.

Set against the internal result, this is the paper's central observation:

| | internal (group-disjoint) | external (patient-disjoint) |
|---|---|---|
| quantum | 0.9800 accuracy, AUC 0.9875 | 0.5193 accuracy, **AUC 0.5039** |
| best classical | 0.9790 accuracy | 0.9412 accuracy |

Three candidate explanations can be excluded on evidence.

*Validation leakage.* The train/validation division assigns one group per image
because no patient identifiers are distributed (§2.10), so tiles from one slide
may straddle it. But the classical arms use the identical division and their
validation-to-test AUC change is between −0.003 and +0.012. Validation is a
faithful proxy for test under this division; a leak cannot explain a collapse in
one arm alone.

*Loss of signal in the features.* The classical arms reach 0.976–0.982 test AUC
on the same eight components.

*Insufficient circuit capacity.* The identical circuit — eight qubits, 24
weights, 14 two-qubit gates, depth 13 — attains validation ROC-AUC 0.9926 on
LC25000.

What does differ is the magnitude of covariate shift between the split each model
is fitted on and the split it is scored on, measured per component in units of
training standard deviation:

| arm | max shift | val AUC | test AUC | change |
|---|---|---|---|---|
| quantum, LC25000 | 0.156 SD | 0.9926 | 0.9875 | −0.005 |
| quantum, NCT-CRC | 0.623 SD | 0.7715 | 0.5039 | **−0.268** |
| classical, NCT-CRC | 0.623 SD | 0.979–0.988 | 0.976–0.982 | ≈0 |

LC25000's test split is group-disjoint but drawn from the same collection, and
its feature distribution barely moves; the circuit transfers intact. NCT-CRC's
test split is an independent cohort from a separate archive, and its features
move four times as far (+0.62 SD on component 5, −0.53 SD on component 0). The
validation split, drawn from the same archive as training, tracks training
closely — which is why validation issued no warning.

We offer a mechanism without claiming it is established. `⟨Z₀⟩` is a bounded,
periodic function of its inputs: each feature enters through `RY(xᵢ)`, so the
expectation is composed of products of `cos(xᵢ)` and `sin(xᵢ)`. With features
scaled to `[0, π]`, a shift of half a standard deviation can move samples across
a turning point of that response, where its sign or gradient changes. A linear
decision function has no turning points and degrades smoothly under the same
displacement. If this is the operative effect, it is a general property of
trigonometric feature encodings rather than a fact about this dataset.

This explanation is **confounded** in our data by the circuit's weaker fit on
NCT-CRC (validation AUC 0.7715 against 0.9926 on LC25000): a model that has not
found a strong decision direction has little robust structure to transfer, which
would produce the same collapse for an unremarkable reason.

To probe this we trained a second arm, specified before any test figure was
computed, correcting a bias we had identified in the objective. With targets in
`{-1, +1}` and unweighted MSE, the loss-optimal constant predictor sits at
`2p - 1`, which is `+0.25` at NCT-CRC's 62.5% majority and `+0.05` on LC25000:
the external arm was being pulled toward the majority class before any feature
was considered. Inverse-frequency class weights, normalised to mean 1, move that
optimum to zero. The correction behaved as derived — validation mean `⟨Z₀⟩`
moved from `+0.192` to `−0.018` — and transfer did not improve:

| arm | validation AUC | test AUC | 95% CI | P(AUC < 0.5) |
|---|---|---|---|---|
| pre-declared | 0.7715 | 0.5039 | [0.4766, 0.5303] | 0.382 |
| class-weighted | 0.7671 | **0.4501** | **[0.4242, 0.4761]** | **1.000** |

The distinction between these two rows matters more than the shared failure.
The pre-declared arm's interval straddles 0.50: it is indistinguishable from
chance, which is what an under-fitted model produces. The class-weighted arm's
interval lies **entirely below** 0.50 — every bootstrap replicate ranked below
chance — while the same model reaches 0.7671 on validation. Its ranking is not
absent but **inverted**: signal carried with the wrong sign on the new cohort.

A sign inversion is the specific prediction of the periodicity account, and is
not what under-fitting predicts. A model that found no direction drifts to 0.50;
it does not flip consistently. We therefore regard the periodicity account as
supported but not established: of two quantum arms, one inverts significantly
and one sits at chance, and neither reached the strong external fit that would
make the test decisive. Separating brittleness from under-fitting cleanly
requires a circuit trained to parity on the external distribution, which our
budget did not achieve. We report the collapse as an observation, the inversion
as evidence, and the mechanism as a hypothesis for future work.

### 3.2 Ideal versus hardware

On the frozen 100-sample subset (56 prototype groups):

| arm | accuracy | 95% CI | AUC |
|---|---|---|---|
| ideal (statevector) | 0.9800 | [0.9485, 1.0000] | 0.9868 |
| unmitigated (hardware) | 0.9800 | [0.9485, 1.0000] | 0.9856 |
| mitigated (hardware) | 0.9700 | [0.9333, 1.0000] | 0.9840 |

The unmitigated hardware arm produced **zero prediction disagreements with ideal
simulation across all 100 samples**, at a correlation of 0.9992 and a mean
absolute expectation deviation of 0.0282. Figure `ideal_vs_hardware.png` shows
the per-sample agreement and the deviation distribution; figure
`accuracy_intervals.png` shows accuracy with group-level intervals.

### 3.3 Mitigation

Zero-noise extrapolation reduced mean absolute deviation from ideal from 0.0282
to 0.0182, a 35% improvement in the quantity it targets. Accuracy nonetheless
moved from 0.9800 to 0.9700 — a single sample near the decision threshold
flipped.

| comparison | difference | 95% CI | p | verdict |
|---|---|---|---|---|
| unmitigated vs ideal | +0.0000 | [0.0000, 0.0000] | 1.0000 | inconclusive |
| mitigated vs ideal | −0.0100 | [−0.0326, 0.0000] | 0.7275 | inconclusive |
| mitigated vs unmitigated | −0.0100 | [−0.0326, 0.0000] | 0.7275 | inconclusive |

Every interval spans zero. We report no mitigation effect in either direction.

### 3.4 Transpilation

Only the conventional transpilation arm was executed on hardware, so accuracy
cannot be compared across transpilation arms. At the circuit level the
conventional and AI-assisted arms are identical: same depth, same two-qubit gate
count, ratio 1.00.

### 3.5 Cloud execution cost audit

| arm | resilience | estimated (s) | actual (s) | ratio |
|---|---|---|---|---|
| unmitigated | 0 | 5.30 | 111.00 | 20.94x |
| mitigated | 2 | 29.80 | 357.00 | 11.98x |
| **total** | | **35.10** | **468.00** | **13.33x** |

Our pre-submission estimate under-predicted actual consumption by **13.33x**.
One campaign consumed 78% of the 600-second monthly allocation against a
predicted 6%. Figure `cost_audit.png` shows both the per-arm gap and the budget
consumed.

Two components were wrong. Per-shot execution cost was modelled at 1.20e-05
seconds against a measured 2.71e-04. The resilience-level-2 multiplier was
modelled at 6.00 by multiplying three ZNE noise factors by two twirling
variants; the measured value is 3.22, indicating the provider shares work across
variants. Recalibrated with a 1.30x safety factor, the same campaign now
estimates 752.40 seconds and would be refused.

We report this because a cost gate that under-predicts is worse than no gate: it
grants false confidence. The campaign stayed within budget by margin, not by the
guard working.

---

## 4. Discussion

### 4.1 Why the ZZ feature map could not learn

Our first training configuration followed a common pattern — ZZ feature map,
`RealAmplitudes` ansatz, expectation-value readout — and failed to converge.
Loss remained flat across 1,250 optimizer steps and validation accuracy reached
0.5716, near chance, while classical baselines on identical features exceeded
0.96.

The cause is structural. A ZZ feature map applies Hadamards followed by phase
gates, producing a state in which all 2^n amplitude magnitudes are exactly equal.
For such a state every single-qubit Pauli-Z expectation is identically zero,
independent of the data. We measured `<Z> ≈ 1e-17` after the feature map for
every sample. All information resides in phases, and a Z-basis measurement
cannot observe phases.

We first ruled out the observable. Measured as threshold-free AUC at random
weights, single-qubit Z, full parity, and a sum of single-qubit Z terms all
scored 0.52–0.55 against a classical probe's 0.9992 on the same features. No
Z-basis observable rescues a phase encoding.

The deeper point is that this is a **method mismatch**, not a hyperparameter
problem. The ZZ feature map was introduced for quantum *kernel* estimation,
where the measured quantity is an overlap between encoded states — and overlaps
are phase-sensitive. Pairing it with an expectation-value readout combines two
different methods. Switching to RY angle encoding, which places data directly in
the Z basis, moved validation accuracy from 0.5716 to 0.9560 while *halving*
circuit cost.

We report this because the pairing appears widely in tutorial material, where it
is easy to attribute the resulting poor accuracy to trainability limits rather
than to a readout that is blind by construction.

### 4.2 Why AI transpilation showed no benefit

AI-assisted routing produced a circuit identical to the conventional preset pass
manager. This is not a service failure but a consequence of an earlier decision:
once linear entanglement matched the ansatz topology to the heavy-hex lattice,
the circuit routed with a multiplier of 1.00 and there were no SWAP operations
left to eliminate.

Had we retained all-to-all entanglement, the AI arm would likely have shown a
large improvement — but that improvement would have consisted of undoing routing
damage introduced by our own topology choice. **AI transpilation adds nothing
when the ansatz topology already matches the hardware topology**, and a reported
AI benefit should prompt the question of whether the baseline circuit was
unnecessarily mismatched.

### 4.3 When error mitigation cannot help

Mitigation improved expectation-value fidelity by 35% and changed classification
accuracy not at all. The reason is that the unmitigated arm already agreed with
ideal simulation on every sample: there was no error for mitigation to recover,
so it could only add variance.

This suggests a practical criterion. Error mitigation is worth its cost — here
3.22x the QPU time — when the unmitigated arm is measurably degraded. When
hardware already reproduces simulation, mitigation spends budget for no
measurable return. Establishing the unmitigated baseline first is therefore not
merely good experimental design; it is a cost decision.

### 4.4 On accuracy figures below the literature

Our classical baselines (0.9640–0.9790) fall below many published LC25000
results, which frequently approach 100%. We attribute the difference primarily
to the split protocol. Under a random image-level split, augmented siblings of
the same tissue tile appear in both training and test sets, and the reported
accuracy partly measures recall of a tile already seen.

We therefore suggest that LC25000 results be reported with an explicit statement
of how the split was constructed, and that comparisons across papers using
different split protocols be treated with caution.

### 4.5 What the external cohort changes

**Internal agreement is not evidence of generalization.** On LC25000 every arm,
quantum included, lost at most 0.005 ROC-AUC between validation and test. On
NCT-CRC the three classical arms still lost almost nothing, and the quantum arm
alone fell to chance. Had the study stopped at the internal split, the quantum
and classical arms would have appeared interchangeable. The zero-disagreement
hardware result of §3 is therefore best read as a statement about *faithful
execution* — the device computed what the simulator computed — and not as
evidence that what was computed is clinically useful.

**Validation gave no warning, and could not have.** NCT-CRC's validation split is
drawn from the same archive as its training split; its largest per-component
displacement from training was 0.033 standard deviations, against 0.62 for the
external test cohort. A validation score measures performance on the training
distribution. For any model whose behaviour depends sharply on where inputs
fall, a validation split from the same source is structurally unable to reveal
sensitivity to a shift it does not contain.

**Why a periodic readout may be specifically fragile.** With angle encoding,
each feature enters the circuit as a rotation and the readout is a sum of
products of its sines and cosines. Such a function has turning points inside the
`[0, π]` input range; a linear decision function has none. Under a covariate
shift of a fixed size, a linear model's score moves monotonically and its
ranking degrades gradually; a periodic score can reverse direction for the
samples carried past a turning point. A reversed ranking is what the
class-weighted arm exhibited — AUC significantly below 0.5 while scoring 0.7671
on validation — and is not what a merely under-fitted model produces. We do not
claim this establishes the mechanism (§5), but it does suggest that robustness
to covariate shift should be evaluated, not assumed, for angle-encoded
variational classifiers, and that input scaling chosen for a training
distribution is a design decision with consequences beyond it.

**Group-disjoint splitting is necessary but not sufficient.** Our first
contribution argues that LC25000 must be split by source tile. That argument
stands: it removes a leak that inflates every arm. But it addresses leakage
*within* a collection, and our external result shows a failure that no
within-collection split, however carefully grouped, can detect. We would
recommend that quantum machine learning studies in medical imaging report at
least one external cohort, and that a quantum–classical comparison be considered
incomplete without one.

---

## 5. Limitations

**Effective sample size.** Although the dataset contains 10,000 images, it
derives from ~506 independent tissue tiles, and the hardware subset spans 56
prototype groups. This is the dominant limitation. It is why all three arm
comparisons are inconclusive: with 56 groups, a one-sample difference cannot be
distinguished from noise. A per-image analysis would have produced narrower
intervals and might have reported a "significant" 1% mitigation regression from
a single flipped sample.

**Hardware evaluation scope.** Hardware ran on 100 of 1,474 test samples, bounded
by a 600-second monthly QPU allocation. The quantum arms are therefore measured
on a different denominator from the classical arms, and the two sets of accuracy
figures are not directly comparable.

**Single device, single session.** All hardware results come from one processor
in one session. We do not characterise variation across devices, calibration
cycles, or qubit layouts.

**No advantage claim.** The quantum model's best figure (0.9800 on the 100-sample
hardware subset) is nominally above the best classical figure (0.9790 on the full
1,474-image test split), but the two are measured on different sample sets and
their group-level intervals overlap substantially. That numerical ordering is not
evidence of anything, and reading it as such would be exactly the error this
paper's protocol is designed to prevent. We make no claim of quantum advantage,
speedup, or superior accuracy, and none of our results supports one.

**Scope of the encoding finding.** Our ZZ feature map result concerns
expectation-value readout specifically. It does not imply the feature map is
defective for quantum kernel methods, which is what it was designed for.

**Dimensionality.** Eight components retain 50.31% of the ResNet18
representation's variance, bounding what any model on these features can
discriminate.

**The external quantum result is a negative result, with an unresolved cause.**
We establish that the circuit fails to transfer to an independent cohort while
its classical controls do not, and we exclude validation leakage, feature
degradation and circuit capacity as explanations. We do **not** establish *why*.
The periodicity argument of §3.1c is a hypothesis; it is confounded with the
circuit's weaker fit on the external training split, and our training budget did
not produce a well-fitted external model to separate the two. A stronger study
would train the circuit to parity on the external training distribution before
testing transfer.

**No patient-level grouping within either NCT-CRC archive.** Patient identifiers
are not distributed, so our train/validation division is per-image and its
validation score is optimistic with respect to slide-level correlation. This
bears on model selection, not on the reported test figures, which are measured on
the authors' independent cohort. We note that the classical arms' negligible
validation-to-test change bounds how large this effect can be in practice.

**Single external dataset.** Cross-cohort failure is demonstrated on one external
collection. Whether it reproduces on other cohorts, stains or scanners is
untested.

**Barren plateaus.** At eight qubits we are far below the scale where barren
plateau phenomena dominate. We observed healthy gradients throughout and make no
claim about trainability at larger widths.

---

## 6. Reproducibility

Every figure and table in this paper regenerates from recorded artifacts by a
single command, with no retraining and no resubmission. Provenance is validated
in both directions: every manifest entry resolves to a stored artifact, and every
stored artifact has an entry. Hardware numbers trace to provider job identifiers
`da1hqpe3kjvs7386osog` (unmitigated) and `da1hrq4dedkc73er2hl0` (mitigated).
Dependencies are pinned exactly and verified against the installed environment.

---

## Figures

| file | content |
|---|---|
| `figures/circuit_cost.png` | two-qubit gate count and implied fidelity across the three design corrections |
| `figures/training_curve.png` | training loss and accuracy per epoch, with the selected epoch marked |
| `figures/shot_noise.png` | accuracy versus shot count, and decision margin against shot noise |
| `figures/ideal_vs_hardware.png` | per-sample hardware versus ideal expectation values, and deviations |
| `figures/accuracy_intervals.png` | accuracy per arm with group-level confidence intervals |
| `figures/cost_audit.png` | estimated versus actual QPU cost, and budget consumed |
| `figures/transfer_auc.png` | validation versus test ROC-AUC per arm on LC25000 and NCT-CRC, with 95% bootstrap intervals; the inverted quantum arm is marked |

Generated tables are in `tables.md`.

---

## References

To be completed and verified against the published record before submission; see
`related-work.md`, which flags the entries requiring the most careful checking.
