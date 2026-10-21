# Related Work: Barren Plateaus and Quantum Kernel Methods

Working notes for the Introduction and Discussion. Every citation here is
recorded with enough detail to locate it, but **each must be verified against
the published record before submission** — see *Citation status* at the end.

---

## 1. Barren plateaus

### 1.1 The original result

McClean et al. (2018), *Barren plateaus in quantum neural network training
landscapes* (Nat. Commun. 9, 4812), showed that for random parameterized
circuits forming approximate 2-designs, the gradient of the cost function
concentrates exponentially in the number of qubits: both the mean and the
variance of ∂C/∂θ vanish as O(2^-n). Training then requires a number of shots
exponential in n simply to resolve a descent direction from sampling noise.

**Relevance to this study.** Our circuit is **8 qubits**. The exponential is in
n, so at n = 8 the suppression factor is small — barren plateaus are a
statement about asymptotic scaling, not a barrier we should expect to hit here.
This must be stated plainly. It would be straightforward but wrong to invoke
barren plateaus as a headline motivation for an 8-qubit experiment; the honest
framing is that we operate *below* the regime where BPs bite, and that this is
precisely why the study can say nothing about BP mitigation at scale.

### 1.2 Sources of plateaus

Four largely independent mechanisms are established in the literature:

| Mechanism | Driver | Reference |
|---|---|---|
| Expressibility-induced | Ansatz approaches a 2-design | Holmes et al. (2022), PRX Quantum 3, 010313 |
| Cost-function-induced | Global observables vs. local ones | Cerezo et al. (2021), Nat. Commun. 12, 1791 |
| Noise-induced | Hardware noise flattens the landscape | Wang et al. (2021), Nat. Commun. 12, 6961 |
| Entanglement-induced | Excess entanglement with ancillas/environment | Ortiz Marrero et al. (2021), PRX Quantum 2, 040316 |

**Relevance.** Cerezo et al. (2021) is the one that directly shaped a design
decision. Global observables (an n-qubit parity) induce barren plateaus even in
shallow circuits, whereas local observables provably do not for logarithmic
depth. Our choice of a **single-qubit Pauli-Z observable** (design D4) was made
for hardware noise robustness, but it lands on the right side of this result as
well, and the Methods section should say so — a happy alignment, not a claim of
BP mitigation.

Noise-induced plateaus (Wang et al. 2021) are the mechanism most relevant to
our *hardware* arm: noise flattens the landscape independently of ansatz
structure. We do not train on hardware, so this affects inference-time signal
rather than trainability — which is exactly what the mitigated-vs-unmitigated
comparison measures.

### 1.3 The simulability tension (critical for framing)

**"Does provable absence of barren plateaus imply classical simulability?"**
(Cerezo et al., Nat. Commun. 16, 7907, 2025) is the most consequential recent
result for how this manuscript should be positioned. The argument: the
structural properties invoked to *prove* a circuit family is BP-free — small
dynamical Lie algebra, restricted entanglement, shallow local structure — tend
to be the same properties that admit efficient classical simulation. Avoiding
barren plateaus and retaining a plausible quantum advantage pull in opposite
directions.

**Relevance.** This is the strongest available argument against overclaiming.
Our 8-qubit statevector model is trivially classically simulable — we simulate
it, that is the ideal arm. The manuscript must not gesture at advantage. The
contribution is *hardware behaviour under mitigation*, and this citation is the
reason that framing is the defensible one.

### 1.4 Mitigation strategies

Surveyed in Wang et al. (2024), *Investigating and Mitigating Barren Plateaus
in Variational Quantum Circuits: A Survey* (arXiv:2407.17706). Main families:
local cost functions; layerwise training; identity-block / small-angle
initialization (Grant et al. 2019); correlated or structured parameters;
problem-informed ansätze. Newer directions include dynamic parameterized
circuits interleaving unitary layers with parameterized CPTP maps
(arXiv:2606.23751), whose reported benefits are contested.

**Relevance.** Not applicable at 8 qubits, but a short survey sentence
establishes we know the landscape. Do not present any of these as implemented.

---

## 2. Quantum kernel methods

### 2.1 Foundations

Havlíček et al. (2019), *Supervised learning with quantum-enhanced feature
spaces* (Nature 567, 209), introduced both the quantum kernel estimator and the
variational classifier, and is the origin of the `ZZFeatureMap` encoding we
use. Schuld and Killoran (2019) (PRL 122, 040504) framed encoding as a map into
a feature Hilbert space, making the kernel connection explicit. Schuld (2021)
(arXiv:2101.11020) later argued supervised QML models *are* kernel methods,
which reframes the variational-vs-kernel distinction as one of optimization
strategy rather than model class.

**Relevance.** Directly justifies `ZZFeatureMap`. It also means our variational
model has a kernel interpretation, and the concentration results below apply to
it — the two literatures are not separate concerns.

### 2.2 Exponential concentration

Thanasilp et al. (2024), *Exponential concentration in quantum kernel methods*
(Nat. Commun. 15, 5200), showed quantum kernel values concentrate exponentially
in n toward a fixed value, driven by expressibility, entanglement, global
measurements, and noise. Once concentrated, the Gram matrix is uninformative
and distinguishing entries requires exponentially many shots.

A 2025 result (arXiv:2501.07433) established an **equivalence**: a QNN with a
barren plateau yields kernels with exponential concentration, and a BP-free QNN
yields kernels without it. The two phenomena are the same underlying
concentration seen from two directions.

**Relevance.** This equivalence is worth a sentence in the Discussion: it means
our single-qubit-observable choice has implications on the kernel side too, and
it unifies the two halves of this literature review rather than leaving them as
unrelated background.

### 2.3 Inductive bias and the advantage question

Kübler et al. (2021) (NeurIPS 34) analyzed the inductive bias of quantum
kernels, showing a quantum kernel needs bias matched to the target function or
it generalizes worse than classical alternatives. Huang et al. (2021), *Power
of data in quantum machine learning* (Nat. Commun. 12, 2631), showed access to
training data substantially narrows the classical-quantum gap, and gave a
projected quantum kernel that resists concentration.

Recent work on bandwidth tuning (IOP Quantum Sci. Technol., 2025) sharpens the
tension: tuning kernel bandwidth to induce useful inductive bias makes quantum
kernels behave increasingly like classical ones — the intervention that fixes
generalization is the same one that erodes the advantage claim.

**Relevance.** Reinforces the framing. Also a direct warning about our
`MinMaxScaler` to `[0, π]`: that range choice *is* a bandwidth choice, and it
therefore sets inductive bias, not merely gate-safety. Worth an explicit
Methods sentence; the range was selected to avoid phase wrapping, and its
effect on bias is a consequence we should acknowledge rather than discover in
review.

### 2.4 Empirical benchmarks

Two studies are close neighbours of this work and must be cited and
distinguished:

- *Quantum kernel methods under scrutiny: a benchmarking study* (Quantum Mach.
  Intell., 2025) — broad benchmark of QKMs against classical baselines,
  generally finding no consistent advantage.
- *Benchmarking Quantum Kernel Support Vector Machines Against Classical
  Baselines on Tabular Data: A Rigorous Empirical Study with Hardware
  Validation* (arXiv:2604.18837) — closest in structure to ours: classical
  baselines plus hardware validation.

**Relevance.** The second is the paper a reviewer will ask us to differentiate
from. Our distinguishing features: histopathology image domain rather than
tabular; a variational EstimatorQNN rather than a kernel SVM; and a
leakage-controlled group split, which most LC25000 work omits.

---

## 3. LC25000 and the leakage problem

Borkowski et al. (2019) (arXiv:1912.12142) introduced LC25000: 25,000 images in
5 classes, generated from **1,250 originals** (250 per class) by Augmentor
rotations (±25°) and flips. The colon subset we use is 10,000 images from 500
originals.

Batch et al. (MICCAI 2024 DEMI Workshop, best paper; LC25000-clean) quantified
the consequence: with ~20 correlated samples per prototype, a random 80/20
split places semantic duplicates of the same tile in train and test with
probability ≈ 99%. Many published LC25000 results report near-perfect accuracy
attributable to this leakage.

**Relevance.** This is the methodological core of our contribution and the
justification for design D1 and D7. A substantial fraction of the LC25000
literature reports inflated accuracy; positioning our group-split protocol as a
correction is both accurate and a genuine contribution independent of the
quantum results. It also predicts our own accuracies will look *worse* than
comparable published numbers, and the Discussion must pre-empt that comparison
rather than let a reviewer raise it.

---

## 4. What this study can and cannot claim

**Can claim.** Hardware-vs-ideal degradation for an 8-qubit hybrid classifier on
a real medical imaging task; whether resilience-level-2 mitigation (ZNE + gate
twirling) recovers accuracy, with group-level confidence intervals; the effect
of AI-assisted transpilation on depth, two-qubit gate count, and measured
accuracy; a leakage-controlled LC25000 protocol and matched classical baselines.

**Cannot claim.** Quantum advantage of any kind. Barren-plateau mitigation
(we are below the regime). Generalization beyond colon histopathology, beyond
8 qubits, or beyond the tested device. Anything about kernel concentration
asymptotics from a single n.

---

## 5. Closest prior work: who already did what we set out to do

Searched 2026-10-21. **Checked** means the title, authors and venue were
confirmed from the publisher, arXiv or the paper's own page, and the claim
quoted here was seen in that source. **Search only** means the summary came
from search results and must be read before it is cited.

### 5.1 The same architecture: a pre-trained network feeding a variational circuit

| work | what it did | status |
|---|---|---|
| Mari, Bromley, Izaac, Schuld, Killoran, "Transfer learning in hybrid classical-quantum neural networks", *Quantum* 4, 340 (2020), doi:10.22331/q-2020-10-09-340 | A pre-trained classical network followed by a final variational circuit ("dressed quantum circuit"). Classified ants vs bees (ImageNet subset) and CIFAR-10, and ran the image classifier on **real IBM and Rigetti processors**. | checked (which pre-trained network is not confirmed) |
| "ResQ: a hybrid classical-quantum model for efficient breast cancer image classification", *Applied Soft Computing* (2025) | Pre-trained ResNet plus a VQC on breast histopathology: 98.49% on BreakHis against 97.36% classical. | search only |
| "Histopathological Cancer Detection Using Hybrid Quantum Computing", arXiv:2302.04633 | Hybrid quantum classifier on histopathology. | search only |

**Implication.** The architecture is not new: CNN features compressed into a few
qubits, then a variational circuit, has been on real hardware since 2020. Our
contribution cannot be the pipeline.

### 5.2 Quantum models on colon and colorectal histopathology

| work | what it did | status |
|---|---|---|
| Singh, Jin, Merz, "Benchmarking MedMNIST dataset on real quantum hardware", arXiv:2502.13056 (2025) | Purely quantum models (no classical network) on 8 MedMNIST datasets on IBM Cleveland (127 qubits), images pooled to 7×7 or 8×8. **PathMNIST: 37.23% simulator, 35% hardware, 41.8% with dynamical decoupling, twirling and M3 readout mitigation.** No discussion of qubit layout. | checked |
| "HQCNN: a hybrid quantum-classical neural network for medical image classification", arXiv:2509.14277 (2025) | Five-layer CNN plus a 4-qubit VQC; PathMNIST 93.40% multi-class and 99.91% binary (simulation). | search only |
| "QDeepColonNet", *Artificial Intelligence Review* (2025), doi:10.1007/s10462-025-11295-7 | DenseNet-based hybrid with a quantum component; 98.92% on EBHI. | search only |

**PathMNIST's test set is CRC-VAL-HE-7K**, "a different clinical center" from the
NCT-CRC-HE-100K training data (Yang et al., *MedMNIST v2*, Sci. Data 2023 /
arXiv:2110.14795; checked). So quantum models evaluated on PathMNIST have
already been scored on our external cohort, at 28×28 (or smaller), nine classes,
and without framing it as external validation. **We cannot claim the first quantum
model tested on an independent patient cohort.**

No quantum model on **LC25000** was found in a peer-reviewed venue, including
"X-QSViT" (ResearchGate only, lung, not read). Most LC25000 results, classical or
hybrid, report 99–100% on random splits that leak augmented copies of the same
tile (Batch et al., LC25000-clean, MICCAI 2024 DEMI; checked).

### 5.3 Quantum models on medical images, on real hardware

| work | what it did | status |
|---|---|---|
| Landman et al., "Quantum methods for neural networks and application to medical image classification", *Quantum* 6, 881 (2022) | Quantum orthogonal networks on retinal fundus and chest X-ray images; training and inference on IBM hardware, 5 and 9 qubits. | checked |
| Cherrat, Kerenidis et al., "Quantum Vision Transformers", *Quantum* 8, 1265 (2024) | Quantum transformers on medical image datasets in simulation; superconducting hardware up to 6 qubits. | checked |
| Singh, Jin, Merz (2025) | above | checked |

### 5.4 External validation of quantum models

| work | what it did | status |
|---|---|---|
| Zorlu, Colak, "A robustness-oriented quantum–classical hybrid machine learning pipeline for breast cancer diagnosis: external validation, explainability, and rigorous benchmarking in the NISQ era", *Diagnostics* 16 (2026), doi:10.3390/diagnostics16131996 | Tabular (WDBC → WBC). 8-qubit VQC and QSVM, **simulator only**. External AUC 0.983 against RBF-SVM 0.986, with overlapping intervals. | checked |

**Gap we fill:** external validation of a quantum classifier on *images*,
binary tumour against normal, **with the failure diagnosed and fixed under rules
fixed in advance, and run on hardware**. We found no paper that reports a quantum
model collapsing on an external cohort and traces it to circuit structure.

### 5.5 Light cones and locality

| work | relevance | status |
|---|---|---|
| Suzuki, Sakuma, Kawaguchi, "Light-cone feature selection for quantum machine learning", *Adv. Quantum Technol.* (2025), arXiv:2403.18733 | Uses the light cones of local quantum kernels **deliberately**, as features to select (toy tasks). Ours is the converse: an *accidental* light cone that silently discarded inputs, found only by external validation. | checked |
| Bermejo et al., "Quantum convolutional neural networks are (effectively) classically simulable", *PRX Quantum* (2026), arXiv:2408.12739 | QCNNs act only on low-bodyness information, and their usual benchmarks are "locally easy". This is consistent with our finding that what a local readout can reach decides what it can learn. | checked |
| Schuld, Sweke, Meyer, "The effect of data encoding on the expressive power of variational quantum machine learning models", arXiv:2008.08605 (Phys. Rev. A 103, 032430, 2021) | The model is a partial Fourier series in the inputs, which justifies control B's "circuit's own function class" (products of 1, sin, cos). | checked (journal reference from working knowledge) |
| Cerezo et al. (2021), local cost functions | §1.2 above | — |

### 5.6 Hardware variability and qubit placement

| work | relevance | status |
|---|---|---|
| Nation, Treinish, "Suppressing quantum circuit errors due to system variability", arXiv:2209.15512 | Logically equivalent layouts on one device can differ in fidelity by an order of magnitude; better qubit selection recovers about 40% of the lost fidelity. **The device-level fact behind our 0.859 against 0.435.** | checked (published version to confirm) |
| Dasgupta, Humble, "Stability of noisy quantum computing devices", arXiv:2105.09472; "Assessing the stability of noisy quantum computation", arXiv:2208.07219 | Device parameters fluctuate over time and across the chip, which undermines reproducibility. | checked |
| Tannu, Qureshi, "Not all qubits are created equal", ASPLOS 2019 | Variation-aware qubit allocation. | working knowledge: verify |

### 5.7 Error mitigation

| work | relevance | status |
|---|---|---|
| Giurgica-Tiron et al., "Digital zero noise extrapolation for quantum error mitigation", arXiv:2005.10921 | Gate folding, which IBM's ZNE builds on. | checked (arXiv) |
| "Ensemble-learning error mitigation for variational quantum shallow-circuit classifiers", *Phys. Rev. Research* 6, 013027 (2024) | Mitigation designed for classifiers. | search only |
| Temme, Bravyi, Gambetta, PRL 119, 180509 (2017); van den Berg et al. (TREX), PRA 105, 032620 (2022) | ZNE and readout twirling, the foundations. | working knowledge: verify |

**Gap we fill:** we found no quantum-classifier study that separates the effect of
qubit placement from the effect of mitigation **on the same device on the same
day**, and none reporting that an output shift can make hardware accuracy exceed
the simulator's at an uncalibrated threshold.

### 5.8 Benchmarking honesty

Bowles, Ahmed, Schuld, "Better than classical? The subtle art of benchmarking
quantum machine learning models", arXiv:2403.07059 (2024; checked): across 12
models, 6 tasks and 160 datasets, out-of-the-box classical models beat the
quantum classifiers, and removing entanglement often did no harm. This supports
our framing: no advantage claim, and matched classical baselines throughout.

---

## Citation status

Bibliographic details above are drawn from working knowledge and from search
results collected 2026-08-16 (sections 1–4) and 2026-10-21 (section 5, statuses
marked per entry); several were not opened in full. Before
submission, verify for each entry: authors, exact title, venue, volume, page or
article number, year, and DOI. Items flagged as needing the most care because
they were identified by search snippet rather than read directly:

- Cerezo et al., "Does provable absence of barren plateaus imply classical
  simulability?", Nat. Commun. 16(1):7907, 2025 — verify author list and that
  the summary above reflects the actual argument.
- arXiv:2501.07433 (BP / kernel-concentration equivalence) — verify authors,
  title, and any published version.
- arXiv:2604.18837 (tabular QK-SVM benchmark with hardware) — verify; this is
  a close neighbour and must be represented accurately.
- LC25000-clean / Batch et al. — verify author spelling and exact workshop
  citation.
- Bandwidth-tuning paper (IOP QST 2025) — verify authors and title.
- **NCT-CRC-HE-100K / CRC-VAL-HE-7K (external validation dataset).** Data
  record: Kather, Halama, Marx, "100,000 histological images of human
  colorectal cancer and healthy tissue", Zenodo, record 1214456, 2018. Usually
  cited together with Kather et al., "Predicting survival from colorectal cancer
  histology slides using deep learning: A retrospective multicenter study",
  *PLoS Medicine* 16(1):e1002730, 2019 — verify the author list, and confirm
  from the paper itself (not secondary sources) the statement this manuscript
  relies on: that the two sets are drawn from **separate patient cohorts**.
