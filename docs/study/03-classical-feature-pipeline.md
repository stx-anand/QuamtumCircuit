# 03 — The Classical Feature Pipeline

A 768 × 768 image has 1.77 million colour values. An 8-qubit circuit accepts 8
numbers. This stage bridges that gap.

```
768×768×3 image → ResNet18 (frozen) → 512 numbers
                → PCA               →   8 numbers
                → MinMax scaling    →   8 angles in [0, π]
```

## 3.1 Why a classical front-end at all?

Encoding a raw image into a quantum state is infeasible on current hardware.
Amplitude encoding of 1.77M values would need ⌈log₂(1.77M)⌉ = 21 qubits *and* a
state-preparation circuit of exponential depth — far beyond what a noisy device
can execute.

The standard near-term compromise is a **hybrid** architecture: classical
networks do the heavy perceptual lifting, and the quantum circuit operates on a
small compressed representation. That is what this is.

Honest framing: the classical part does most of the work. ResNet18 has about 11
million parameters; the quantum circuit has 24. Any claim about the quantum
model must be read in that light.

## 3.2 Stage 1 — ResNet18 feature extraction

### What it does

```python
from torchvision.models import ResNet18_Weights, resnet18
model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
model.fc = torch.nn.Identity()      # remove the 1000-class classifier
model.eval()
for p in model.parameters():
    p.requires_grad_(False)         # frozen
```

ResNet18 normally ends with a fully-connected layer mapping 512 features to 1000
ImageNet classes. Replacing that layer with `Identity` makes the network output
its **penultimate 512-dimensional representation** — a general-purpose
description of image content.

### Configuration (recorded)

| setting | value |
|---|---|
| backbone | `resnet18` |
| weights | `IMAGENET1K_V1` |
| head | `torch.nn.Identity` |
| output dimension | 512 |
| input size | 224 × 224 (images resized from 768) |
| normalisation | ImageNet mean `(0.485, 0.456, 0.406)`, std `(0.229, 0.224, 0.225)` |
| batch size | 128 |
| device | `cuda` — NVIDIA GeForce RTX 4060 Laptop GPU |
| frozen | `true` |

### Why these choices

**Why ResNet18 and not something larger?** It is the smallest standard ResNet,
fast on a laptop GPU, and its 512-dimensional output is a convenient size to
reduce. Since we immediately compress to 8 dimensions, a larger backbone's extra
capacity would mostly be discarded.

**Why ImageNet weights on medical images?** Transfer learning. ImageNet features
capture generic visual structure — edges, textures, colour statistics, repeated
motifs — which transfers surprisingly well to histopathology. The evidence that
it worked here is direct: a *linear* classifier on the resulting 8 components
reaches 96.4% accuracy.

**Why frozen?** Three reasons: fine-tuning 11M parameters on 7,116 images risks
overfitting; a frozen backbone makes feature extraction a deterministic function
of the image, so it is run once and cached; and it keeps attribution clean —
the only thing learned during training is the 24 quantum weights.

**Why ImageNet normalisation?** The pretrained weights were trained under these
statistics. Feeding raw `[0, 1]` tensors shifts every activation and degrades the
features. This is required, not stylistic.

### Performance note

Measured 10,000 images in about 1.8 minutes at ~95 images/second on the RTX 4060.

A counterintuitive finding: **DataLoader workers made it slower.** 94.7 img/s at
`num_workers=0` versus 30.5 img/s at `num_workers=4`. Windows uses `spawn` for
worker processes, which re-imports the entry module in every child — costing
seconds per worker — and deadlocks outright when the entry point is not an
importable module (a heredoc or REPL). The default is now 0 on Windows.

## 3.3 Stage 2 — PCA to 8 components

Principal Component Analysis finds the orthogonal directions of greatest
variance and projects onto the top *k*. Here *k* = 8, **one component per
qubit** — the qubit count sets the feature count, not the other way round.

### Measured result

Explained variance per component:

| component | variance explained |
|---|---|
| 1 | 17.65% |
| 2 | 8.63% |
| 3 | 6.45% |
| 4 | 5.50% |
| 5 | 3.61% |
| 6 | 2.98% |
| 7 | 2.80% |
| 8 | 2.69% |
| **total** | **50.31%** |

So 8 components retain **50.31%** of the variance of the 512-dimensional
representation — a 64× compression keeping about half the variance.

### Is 50% enough?

It is a fair question and an examiner may well ask it. The empirical answer is
yes: a logistic regression on exactly these 8 components reaches **0.9640**
accuracy, and an RBF SVM reaches **0.9790**. The discarded variance was largely
not class-discriminative.

This was checked deliberately and early (group 7, classical baselines) precisely
to avoid spending hours training a quantum model on features that carry no
signal.

What it does mean: 50.31% is a **ceiling** on what any model using these
features can discriminate, and it belongs in the limitations section.

### The critical constraint: fitted on training data only

```python
fit_rows = np.array(sorted(key_index[k] for k in train_keys), dtype=int)
pca = PCA(n_components=n_components, random_state=seed)
pca.fit(embeddings[fit_rows])        # train rows only
projected = pca.transform(embeddings)  # applied to everything
```

**Why this matters.** PCA directions are computed from data. If fitted on all
10,000 images, the directions would encode structure from the test set, and test
accuracy would be optimistically biased. This is a subtler leak than a bad split
because it hides inside a transform rather than in sample assignment — it would
survive a perfectly correct group split.

A test asserts this directly: it spies on `PCA.fit` and fails if any
validation or test row reaches it.

## 3.4 Stage 3 — scaling to [0, π]

The 8 principal components are arbitrary real numbers. They become rotation
angles, so they must be mapped into a bounded range.

```python
scaler = MinMaxScaler(feature_range=(0.0, math.pi))
scaler.fit(projected[fit_rows])            # train only, again
scaled = scaler.transform(projected).astype(np.float64)
scaled = np.clip(scaled, 0.0, math.pi)
```

### Why `[0, π]` specifically

An `RY(θ)` rotation acting on |0⟩ gives:

```
RY(θ)|0⟩ = cos(θ/2)|0⟩ + sin(θ/2)|1⟩
⟨Z⟩ = cos(θ)
```

`cos(θ)` is **injective on [0, π]** — it decreases monotonically from +1 to −1.
Every distinct angle in that range gives a distinct measurable expectation value.

Extend beyond π and injectivity is lost: `cos(1.1π) = cos(0.9π)`. Two different
feature values would become physically indistinguishable. That is the "phase
wrapping" the range prevents.

There is a second consequence worth stating: the chosen range is also a
**bandwidth** choice, and bandwidth sets a kernel model's inductive bias. We
picked `[0, π]` for injectivity, but it is not a neutral decision, and the
write-up acknowledges that rather than presenting it as purely mechanical.

### Clipping, and what the numbers mean

Training data lands inside `[0, π]` by construction, since the scaler is fitted
on it. Validation and test data can fall outside, and such values are **clipped
to the boundary** rather than wrapped — wrapping would map a distant feature onto
a neighbouring angle, which is worse than saturating.

Measured:

| split | values clipped | worst overshoot | interpretation |
|---|---|---|---|
| train | 6 | 3.26e-07 | float32 rounding — benign |
| validation | 7 | 0.244 | genuine extrapolation |
| test | 10 | 0.454 | ~14% of the π range |

Total: 23 clipped values out of 80,000 (10,000 × 8), i.e. 0.03%.

Recording the **magnitude** as well as the count matters: counts alone cannot
distinguish float noise on the training split from real distribution
extrapolation on held-out data. The training overshoot of 3.26e-07 is machine
noise; the test overshoot of 0.454 is a real statement that some unseen tiles
fall outside the training manifold.

### A real bug this stage produced

The first implementation clipped **before** widening to float64:

```python
scaled = np.clip(scaled, 0.0, math.pi).astype(np.float64)   # WRONG
```

scikit-learn preserves the float32 dtype of the embeddings, so the clip ran in
float32. `float32(π) = 3.1415927410…`, which is **strictly greater than π** in
float64. The first emitted artifact contained **15 values above π** — angles past
the half-period boundary, precisely the failure the range exists to prevent.

The fix widens first:

```python
scaled = scaler.transform(projected).astype(np.float64)
scaled = np.clip(scaled, 0.0, math.pi)                      # correct
```

It was invisible at the pipeline's 6-decimal log precision and was caught only
by a test asserting `features.max() <= math.pi`. See `11-findings-and-bugs.md`.

## 3.5 Emitted artifacts

| file | shape | contents |
|---|---|---|
| `quantum_features.npy` | (10000, 8) float64 | scaled features in `[0, π]` |
| `quantum_labels.npy` | (10000,) int8 | 0 = benign, 1 = adenocarcinoma |
| `quantum_groups.npy` | (10000,) object | prototype group ID per image |
| `quantum_keys.npy` | (10000,) object | image key, for traceability |

**The group array travels with the features.** That is deliberate: every
downstream statistic needs to resample prototypes rather than images, so the
grouping must be available wherever the features are, without re-deriving it.

Each artifact is recorded in the manifest with a content hash, the seed, the
producing stage, and a link to its upstream artifact.

---

**Key files:** `src/qml_colon/features/extract.py`, `reduce.py`, `pipeline.py`

**Next:** `04-quantum-circuit.md` — the circuit itself, gate by gate.
