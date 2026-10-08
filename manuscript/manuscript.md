# A Hybrid Classical–Quantum Classifier for Colon Histopathology: Hardware Execution, Leakage Control, and the Readout Light Cone That Decided Cross-Cohort Transfer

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
not statistically distinguishable from zero. That circuit's readout had only 3 of
its 14 CX gates in its light cone; the corrected circuit has all 21 inside it,
and on hardware its expectation values deviate from ideal 2.3 times as much —
yet accuracy is unchanged on both datasets. Same-device controls then showed
that the transpiler's choice of physical qubits can by itself halve the signal
reaching the readout: on one day, one chain of qubits kept 0.859 of the ideal
signal and another 0.435. Error mitigation, compared on the same qubits, lowered
the deviation by 11% on one dataset and 7% on the other. Comparisons across
hardware runs are confounded by qubit placement unless it is pinned.

Third, and most consequential: whether the model transferred to an
independent cohort was decided by a structural property nobody had measured —
the light cone of its readout. Tested on CRC-VAL-HE-7K, a patient-disjoint cohort
published by the NCT-CRC authors, the original circuit fell to ROC-AUC 0.5039,
and a second pre-specified arm to 0.4501 (95% CI 0.4242–0.4761), significantly
below chance, while matched classical baselines held at 0.9379 balanced
accuracy. The cause was not quantum: the readout, Pauli-Z on the first qubit of
a linear CX ladder, has a light cone of three qubits, so the classifier depended
on only three of its eight inputs — 6 of 24 weights and 3 of 14 CX gates could
affect its output. Three components sufficed on the original dataset; on the
external cohort they did not, and even a linear classifier restricted to them
inverts (test AUC 0.4060). We moved the readout to the last qubit, whose light
cone covers every input on the same circuit, and re-ran both datasets under a
selection protocol fixed before any result. Selected on validation data alone,
the corrected circuit reached test ROC-AUC 0.9680 (0.9598–0.9746) on the external
cohort, close to but still below its classical controls (0.9815).

Reaching the hardware regime required three design corrections, each reducing
circuit cost: linear rather than all-to-all entanglement to match the heavy-hex
topology, RY angle encoding rather than a ZZ feature map, and a reduced encoding
depth. Together they cut transpiled two-qubit gates from 394 to 14. We also
report a cloud execution cost audit in which our own pre-submission estimate
under-predicted actual QPU consumption by 13.33x.

We make no claim of quantum advantage: internally the arms are not
distinguishable, and externally the corrected circuit remains below its classical
controls. The methodological point stands beyond this circuit: a variational
classifier's readout can silently discard most of its input, a correctly grouped
internal split will not reveal it, and checking what the output depends on is
cheap.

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
including the parts that did not work. The third obstacle is where the original
model failed, and tracing why exposed a fourth: the model must actually depend on
its inputs.

Our contributions:

1. **A leakage-controlled LC25000 protocol.** We split at the level of source
   tissue tiles rather than images, and compute all confidence intervals by
   resampling prototype groups. This lowers our reported accuracies relative to
   the literature, which we argue is the point.
2. **A readout light cone that decided external validity.** The original
   circuit's single-qubit readout could depend on 3 of its 8 inputs. That passed
   every internal check, and failed on an independent patient-disjoint cohort
   (test AUC 0.5039). Moving the readout so its light cone covers every input —
   one change, selected under rules fixed in advance — gives test AUC 0.9680 on
   the same cohort. We show a classical model restricted to the same three
   inputs fails the same way, so the failure was informational, not quantum.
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

The round-1 circuit has depth 13 and **14 two-qubit gates**, with the readout
on qubit 0. Sections 2.5 and 4.2 explain why each of these choices differs from
the conventional default, and what the alternatives cost. Section 2.11 describes
the readout's light cone, which none of those choices took into account, and the
corrected round-2 circuit.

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

### 2.11 Readout coverage, and round 2

**Light cone.** A single-qubit observable can be influenced only by gates in its
causal past. Evolving `Z` on qubit 0 backwards through `RealAmplitudes(reps=2)`
with a linear CX ladder — a CX copies `X` from control to target and `Z` from
target to control, and each ladder is undone last gate first — the operator
reaches qubits 0–2 and no further. The round-1 classifier is therefore a
function of PCA components 0–2 only, with 6 of its 24 weights and 3 of its 14 CX
gates live. We confirmed this by perturbation: scrambling any of components 3–7
changes the output by about 1e-15, for random and trained weights alike.
Coverage is now computed automatically before training, and the training stage
refuses a readout that cannot see every input unless an earlier result is being
reproduced. A readout on qubit 7 sees all eight inputs on the identical circuit,
because `Z` propagates from target to control in the same direction the ladder is
undone.

**Protocol.** Round 2 was pre-registered as a separate design document,
timestamped before any round-2 result, with its rules mirrored to a recorded
artifact before the first run. The readout was fixed at qubit 7 by the argument
above, not searched. Features and splits are those of round 1. Stage A screened
readouts on qubits 0–7 at round 1's repetitions on both datasets, as a
dose-response measurement not used for selection. Stage B screened, at qubit 7,
encoding repetitions {1, 2} × ansatz repetitions {1, 2, 3}. Each screen ran three
epochs and was scored by its best epoch's validation ROC-AUC; the highest score
was selected, with configurations within 0.005 treated as tied and broken by
fewest two-qubit gates, then fewest weights. Class weighting applied where the
training majority deviates from 0.5 by more than 0.05 (NCT-CRC). The selected
configuration was trained for 20 epochs and evaluated on its test split once.
Learning rate, epochs, loss and features were not searched. No screening run read
a test split.

**Disclosure.** Both test splits were read in round 1, and once more by an
end-to-end smoke test of the round-2 runner (1-epoch models in a temporary
directory) before the rules were recorded. No choice depends on either read: the
selection rule is mechanical and was fixed beforehand. Every round-2 test result
carries this statement in its record.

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


### 3.1c External validation, round 1: the original circuit fails to transfer

The round-1 circuit, trained on NCT-CRC with its configuration unchanged from
LC25000, reached best validation accuracy 0.7117 and was evaluated once on the
1,974-image holdout. A second arm, specified before any test figure was computed,
corrected a bias in the objective: with targets in `{-1, +1}` and unweighted MSE,
the loss-optimal constant output is `2p - 1` — about +0.25 at NCT-CRC's 62.5%
majority — so inverse-frequency class weights normalised to mean 1 were applied.

| arm | validation AUC | test AUC | 95% CI | P(AUC < 0.5) |
|---|---|---|---|---|
| quantum, round 1 | 0.7715 | 0.5039 | [0.4766, 0.5303] | 0.382 |
| quantum, round 1, class-weighted | 0.7671 | **0.4501** | [0.4242, 0.4761] | 1.000 |
| logistic regression (all 8 components) | 0.9789 | 0.9815 | — | — |

The first arm is at chance; the second is significantly below it, a ranking
inverted on the new cohort. The classical arms share the identical
train/validation division and lose at most 0.0124 AUC from validation to test,
so validation leakage cannot explain a collapse in one arm only, and they reach
0.976–0.982 test AUC on the same components, so the features carry the signal.

### 3.1d The cause: three visible components, which do not transfer

Section 2.11 shows the round-1 readout could see components 0–2 only. On
LC25000 that cost nothing: logistic regression on those three components reaches
validation AUC 0.9930, against 0.9995 on all eight, and the circuit reached
0.9926. On NCT-CRC it cost most of the signal: 0.7307 linearly, and 0.8474 for the
27 products of `{1, sin, cos}` over the three components — the circuit's exact
function class, relaxed — against 0.9789 on all eight. The largest train-to-test
shift on the components the circuit could see is 0.53 training standard
deviations (component 0); the 0.62 SD shift on component 5 never reached it.

A pre-registered classical control, labelled exploratory because both splits had
been read, separates two explanations of the inversion:

| on components 0–2, NCT-CRC | validation AUC | test AUC | 95% CI | P(AUC < 0.5) |
|---|---|---|---|---|
| logistic regression, linear | 0.7307 | **0.4060** | [0.3810, 0.4313] | 1.000 |
| logistic regression, circuit's function class | 0.8474 | 0.7060 | [0.6818, 0.7289] | 0.000 |

A *linear* classifier on the same three components inverts on the external
cohort, more strongly than the circuit did, while the periodic function family
degrades but stays well above chance. The inversion is therefore a property of
components 0–2 under this cohort shift, not of periodic expectation-value
readouts. None of the control's three pre-registered outcomes matched exactly;
the observed pattern is the mirror image of the one that would have implicated
periodicity.

### 3.1e Round 2: the circuit transfers once it can see its inputs

**Dose-response (stage A).** Moving the readout along the ladder on the same
circuit, NCT-CRC validation AUC rises from 0.7871 at qubit 0 (3 components seen)
to 0.9502 at qubit 2 and 0.9533 at qubit 3 (5 and 6 seen). It falls back at full
coverage (0.9155, 0.9231 and 0.9055 at qubits 5–7) on both datasets: in
three-epoch screens, a readout whose light cone spans the whole chain trains less
readily. LC25000 stays near 0.99 throughout, as three components already sufficed
there.

**Selection (stage B).** With the readout on qubit 7, three ansatz repetitions
recovered what full coverage cost in stage A. The same configuration — one
encoding repetition, three ansatz repetitions, 21 CX gates, 32 weights — was
selected independently on both datasets: on LC25000 as a clear winner (0.9926),
on NCT-CRC by the tie-break, fewest two-qubit gates, over a 28-gate configuration
scoring within 0.005 (0.9636 against 0.9630). Data re-uploading did not help.

**Final models, evaluated once.**

| | validation AUC | test ROC-AUC | 95% CI | balanced accuracy, `⟨Z⟩ > 0` | balanced accuracy, calibrated |
|---|---|---|---|---|---|
| NCT-CRC, round 2 | 0.9654 | **0.9680** | [0.9598, 0.9746] | 0.8025 | 0.8774 |
| NCT-CRC, round 1 | 0.7715 | 0.5039 | [0.4766, 0.5303] | 0.4954 | 0.4957 |
| NCT-CRC, logistic regression | 0.9789 | 0.9815 | — | 0.9379 | — |
| LC25000, round 2 | 0.9949 | 0.9873 | [0.9719, 0.9972] | 0.9126 | 0.9445 |

Against the interpretation table fixed in the pre-registration — validation AUC
at least 0.95 with test AUC at least 0.90 — round 1's failure is attributable to
the readout: the circuit transfers once it can see its inputs. The
validation-to-test collapse of round 1 (−0.268) is gone; the round-2 circuit moves
from validation to test as the classical arms do. It remains below them — test
AUC 0.9680 against 0.9815, calibrated balanced accuracy 0.8774 against 0.9379 —
and both gaps lie outside the round-2 intervals.

On LC25000, round 2 matches round 1 (test AUC 0.9873 against 0.9875), as expected
when three components already carried the separation.

Two qualifications. Test outputs on NCT-CRC are offset (mean `⟨Z⟩` −0.114 against
−0.062 on validation), so the pre-declared zero threshold gives balanced accuracy
0.8025 where a threshold calibrated on validation gives 0.8774 on the same
ranking. And training at the unchanged learning rate oscillated — validation AUC
ranged 0.899–0.965 across 20 epochs — so promotion on the best validation epoch
mattered; a lower rate was not tried, because it was not a pre-declared search
dimension.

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

That agreement should be read with section 2.11 in mind: for the round-1 readout
only 3 of the 14 CX gates lie inside the light cone, so device noise on the other
11 cannot reach the measured qubit.

### 3.2b Ideal versus hardware, round 2

The round-2 circuit puts all 21 of its CX gates inside the readout's light cone.
Under a hardware plan declared before any job, with priority LC25000
unmitigated, NCT-CRC unmitigated, then LC25000 mitigated, the first two ran on
`ibm_kingston` (110 QPU-seconds each). The mitigated arm was withheld by the cost
gate, which, it turned out, applied its safety factor twice to mitigated arms and
so could never pass one on a 600-second allowance; it ran the next day after the
correction (section 3.3b). LC25000 reuses
round 1's frozen 100-sample subset; NCT-CRC uses a new frozen, class-balanced
100-sample subset of its test split.

| | round 1, LC25000 | round 2, LC25000 | round 2, NCT-CRC |
|---|---|---|---|
| CX gates in the light cone | 3 of 14 | 21 of 21 | 21 of 21 |
| mean \|hardware − ideal\| | 0.0282 | 0.0644 | 0.0414 |
| correlation with ideal | 0.9992 | 0.9994 | 0.9973 |
| prediction disagreements | 0 / 100 | 2 / 100 | 1 / 100 |
| accuracy, ideal | 0.9800 | 0.9100 | 0.7900 |
| accuracy, hardware | 0.9800 | 0.9100 | 0.7800 |
| ROC-AUC, ideal → hardware | 0.9868 → 0.9856 | 0.9836 → 0.9836 | 0.9716 → 0.9728 |

Of the two pre-declared hypotheses, the first — that round-2 hardware agrees with
ideal less closely than round 1 — holds for absolute deviation (2.3 times larger
on LC25000) and disagreements, though not for correlation, which is unchanged.
The second — that hardware accuracy falls below ideal — is not supported: the
paired differences are 0.00 (95% CI −0.029 to 0.029, p = 1.0) on LC25000 and
−0.01 (−0.03 to 0.00, p = 0.75) on NCT-CRC, both inconclusive. A larger light
cone admitted more noise into the expectation values without changing the
decisions.

The comparison across rounds is not controlled: round 1 ran on `ibm_marrakesh`
(mean two-qubit error 0.0019 at the time), round 2 on `ibm_kingston` (0.0012),
two months apart. That the round-2 circuit deviated more on the lower-error device
is consistent with the light-cone account, but device and date are confounded
with the circuit change — and, as section 3.3b shows, so is the choice of physical
qubits, which on one device changed the signal kept by a factor of two. The
round-2 deviation therefore cannot be attributed to the light cone alone.
Round-2 accuracies at the pre-declared zero threshold
are lower than round 1's because the round-2 models' outputs are offset (section
3.1e), which affects ideal and hardware alike.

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

### 3.3b Mitigation, round 2: the qubits mattered more

Before any round-2 mitigated job, the hardware plan was amended: an NCT-CRC
mitigated arm was added, the device was pinned to `ibm_kingston`, and an addendum
to the analysis plan declared three hypotheses — that resilience 2 lowers the
deviation from ideal, by more in absolute terms than round 1's 0.0100, without a
detectable change in accuracy. The LC25000 mitigated arm ran on a team member's
account (356 QPU-seconds; each account's allowance is accounted separately).

Against its declared pair — the unmitigated arm of the previous day — mitigation
appeared to make things worse: mean deviation 0.2122 against 0.0644. The first two
hypotheses were not supported; the third was (accuracy 0.93 against 0.91,
inconclusive). The job's own records located the loss before the extrapolation:
at noise factor 1, the circuit itself, it kept 0.467 of the ideal signal, and the
exponential extrapolation raised that to 0.496, as it should. The two arms had run
on different physical qubits, which the transpiler re-chooses from each day's
calibration.

An exploratory control, declared before it ran, re-ran resilience 0 on the
mitigated arm's exact qubits on the same day:

| LC25000, `ibm_kingston` | qubits | signal kept | mean \|hw − ideal\| | disagreements | accuracy |
|---|---|---|---|---|---|
| resilience 0, day 1 | 55–94 | 0.850 | 0.0644 | 2 / 100 | 0.91 |
| resilience 0, day 2 (control) | 0–23 | 0.435 | 0.2382 | 3 / 100 | 0.94 |
| resilience 2, day 2 | 0–23 | 0.496 | 0.2122 | 2 / 100 | 0.93 |

On the same qubits, mitigation lowered the deviation from 0.2382 to 0.2122, about a
tenth, with no detectable accuracy change. The NCT-CRC unmitigated arm, run on the
same qubits as LC25000's on day 1, kept 0.851 — the same attenuation for a
different model and different inputs, consistent with a property of the qubits
rather than of the data.

That control changed the qubits and the day together. A second exploratory check,
declared before it ran, re-ran resilience 0 on day 1's qubits on day 2: it kept
0.859 of the signal, with deviation 0.0604 and no disagreements. On one device on
one day, one chain of qubits kept 0.859 and another 0.435: the placement, not the
day.

The NCT-CRC mitigated arm then ran under a further amendment, also declared
beforehand: on the layout chosen that day and, immediately after, with a
resilience-0 control on the same qubits as its primary comparison. The
transpiler again chose qubits 0–23.

| NCT-CRC, `ibm_kingston` | qubits | signal kept | mean \|hw − ideal\| | disagreements | accuracy |
|---|---|---|---|---|---|
| resilience 0, day 1 (arm 2) | 55–94 | 0.851 | 0.0414 | 1 / 100 | 0.78 |
| resilience 0, day 2 (paired control) | 0–23 | 0.423 | 0.1526 | 12 / 100 | 0.91 |
| resilience 2, day 2 (arm 4) | 0–23 | 0.463 | 0.1420 | 10 / 100 | 0.89 |

Against its paired control, mitigation lowered the deviation from 0.1526 to 0.1420
(7%), with no detectable change in accuracy (−0.02, 95% CI −0.05 to 0.00,
p = 0.26). The absolute reduction, 0.0107, exceeds round 1's 0.0100 by too little to
read as support for the second hypothesis.

Against arm 2, the declared secondary comparison, accuracy rose by 0.11 (95% CI
0.05 to 0.17). The difference is statistically clear, and it is **not** a
mitigation effect. On the poorer qubits the hardware both shrank the values and
shifted them: the fitted offset is +0.06 for NCT-CRC (and −0.02 for LC25000, so
it depends on the model, not only on the qubits). Every NCT-CRC decision that
flipped went upward. This model's outputs sit low relative to the zero threshold,
which is why its validation-calibrated threshold is −0.0856; the shift happened
to correct errors that the zero threshold made. At the calibrated threshold, the
ideal model scores 0.89 on this subset, arm 2 0.91, arm 4 0.91 and the paired
control 0.86. On poorer qubits and at an uncalibrated threshold, hardware can
therefore score above the noise-free model. That is an artefact, and we do not
report it as an improvement.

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

Round 2 adds the converse case and a larger lever. With its readout degraded on
poorer qubits, mitigation had error to recover and recovered about a tenth of it;
the same circuit, unmitigated, on the qubits chosen the day before, kept 85% of
the signal. Placement came first: a mitigated arm compared with an unmitigated
one on other qubits measures mostly the qubits.

### 4.4 On accuracy figures below the literature

Our classical baselines (0.9640–0.9790) fall below many published LC25000
results, which frequently approach 100%. We attribute the difference primarily
to the split protocol. Under a random image-level split, augmented siblings of
the same tissue tile appear in both training and test sets, and the reported
accuracy partly measures recall of a tile already seen.

We therefore suggest that LC25000 results be reported with an explicit statement
of how the split was constructed, and that comparisons across papers using
different split protocols be treated with caution.

### 4.5 What the external cohort changed, and what it exposed

**Internal agreement is not evidence of generalization.** On LC25000 the round-1
circuit matched its classical controls and reproduced on hardware with zero
disagreements. Both statements were true, and neither revealed that the model
depended on three of its eight inputs. Only an independent cohort, on which
those three components are not sufficient, made the defect visible.

**Validation could not warn.** NCT-CRC's validation split comes from the same
archive as training; its largest per-component displacement from training was
0.033 standard deviations, against 0.62 for the external cohort. A model can be
tuned to the training distribution without any validation signal that it relies
on structure that will not survive a change of cohort.

**The plausible mechanism was the wrong one.** Our first account of the failure
was the periodicity of an angle-encoded readout under covariate shift: a
sine-and-cosine response can reverse direction where a linear one cannot, and
one arm's ranking had indeed reversed. A classical control falsified it — a
linear model on the same three components inverts too — and the actual cause was
structural and visible without any data at all. We report the abandoned account
because the reason it was attractive, a mechanism that fit the most striking
number, is the reason to test such accounts before writing them up.

**Check what the model depends on.** Gradient checks, range checks, determinism
and transpilation equivalence all passed for a circuit that ignored most of its
input. A light-cone analysis costs seconds and needs no data. For variational
classifiers with a local readout, which is common for reasons of hardware noise
(section 2.4) and trainability, readout position interacts with entangling
topology, and the default — the first qubit — can be the worst choice on a
linear ladder. We now run the analysis before every training run.

**Group-disjoint splitting is necessary but not sufficient.** It removes a leak
that inflates every arm on LC25000. It addresses leakage within a collection;
the failure documented here is one no within-collection split can detect.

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

**Round 2 is the second look at each test split.** Selection used validation
data and data-independent circuit analysis only, under rules recorded before any
round-2 result, and each final model was evaluated once. Both test splits had
nevertheless been read in round 1 and by a smoke test of the round-2 runner; we
cannot rule out that knowing round 1 failed shaped which follow-up we chose to
run, even though the follow-up's own choices were mechanical.

**The corrected circuit was not tuned beyond its pre-declared search.** Training
at the unchanged learning rate oscillated on NCT-CRC, and the round-2 circuit
remains below its classical controls. Whether a lower rate, more epochs or a
different readout position would close the gap is untested.

**Hardware comparisons across rounds are not controlled.** Round 1's
zero-disagreement result was obtained with 3 of 14 CX gates in the readout's
light cone, on one device in August; round 2's, with all 21 inside it, on a
different device in October, and on different physical qubits from day to day.
The LC25000 mitigated arm's declared comparison is with an arm on other qubits;
the same-qubit controls that separate the two effects are exploratory. Each
hardware arm covers 100 samples. Runs used four IBM accounts, the primary and
three team members' own, on the same device, with each allowance accounted
separately. At the pre-declared zero threshold, runs on poorer qubits can score
above the noise-free model through an output shift that interacts with a
miscalibrated threshold (section 3.3b).

**No patient-level grouping within either NCT-CRC archive.** Patient identifiers
are not distributed, so our train/validation division is per-image and its
validation score is optimistic with respect to slide-level correlation. This
bears on model selection, not on the reported test figures, which are measured on
the authors' independent cohort. We note that the classical arms' negligible
validation-to-test change bounds how large this effect can be in practice.

**Single external dataset.** Both the round-1 failure and the round-2 transfer
are measured on one external collection. Whether either reproduces on other
cohorts, stains or scanners is untested.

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
| `figures/transfer_auc.png` | validation versus test ROC-AUC per arm on LC25000 and NCT-CRC, with 95% bootstrap intervals; round-1 and round-2 quantum arms side by side, the inverted arm marked |
| `figures/coverage_dose_response.png` | round 2, stage A: validation ROC-AUC as the readout moves from qubit 0 (3 inputs in its light cone) to qubit 7 (all 8), both datasets, with each dataset's classical ceiling |
| `figures/pipeline_overview.png` | the pipeline from tissue image to decision, with the split sizes of both datasets |
| `figures/circuit_diagram.png` | the round-2 circuit gate by gate, read from the qiskit circuit: encoding, three trainable layers, readout on qubit 7 |
| `figures/light_cone.png` | round 1 against round 2: the gates, inputs and weights inside the readout's light cone (from `quantum/coverage.py`), the rest greyed |
| `figures/results_overview.png` | test ROC-AUC with 95% intervals: quantum round 1, quantum round 2 and logistic regression, on both datasets |
| `figures/round2_training.png` | round-2 validation ROC-AUC and training loss per epoch, both datasets, the epoch kept marked |
| `figures/hardware_qubits.png` | every round-2 hardware run in submission order: share of the ideal signal kept, by physical qubits, day and mitigation |
| `figures/project_story.png` | the project in five steps, each with its headline number |

Generated tables are in `tables.md`.

---

## References

To be completed and verified against the published record before submission; see
`related-work.md`, which flags the entries requiring the most careful checking.
