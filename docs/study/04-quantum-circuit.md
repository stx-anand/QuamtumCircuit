# 04 — The Quantum Circuit

The most important document in this set. Everything here was verified by
building the circuit and inspecting it, not recalled.

## 4.1 The complete circuit at a glance

| property | value |
|---|---|
| Qubits | 8 |
| Input parameters | 8 — `x[0] … x[7]` |
| Trainable parameters | 24 — `θ[0] … θ[23]` |
| Total gates | 46 (32 `ry`, 14 `cx`) |
| Depth | 13 |
| Two-qubit gates | 14 |
| Observable | `IIIIIIIZ` — Pauli-Z on qubit 0 |
| Decision threshold | 0.0 |

Built by `build_model()` in `src/qml_colon/quantum/model.py`.

## 4.2 The actual circuit

Produced by `build_model().circuit.draw()`:

```
     ┌──────────┐┌──────────┐     ┌──────────┐                   ┌───────────┐
q_0: ┤ Ry(x[0]) ├┤ Ry(θ[0]) ├──■──┤ Ry(θ[8]) ├────────────■──────┤ Ry(θ[16]) ├
     ├──────────┤├──────────┤┌─┴─┐└──────────┘┌────────┐┌─┴─┐    └───────────┘
q_1: ┤ Ry(x[1]) ├┤ Ry(θ[1]) ├┤ X ├─────■──────┤Ry(θ[9])├┤ X ├─────────■────────
     ├──────────┤├──────────┤└───┘   ┌─┴─┐    └────────┘└───┘       ┌─┴─┐
q_2: ┤ Ry(x[2]) ├┤ Ry(θ[2]) ├────────┤ X ├────────■───────────────  ┤ X ├ ...
     ├──────────┤├──────────┤        └───┘      ┌─┴─┐
q_3: ┤ Ry(x[3]) ├┤ Ry(θ[3]) ├───────────────────┤ X ├──────■────────────────
     ├──────────┤├──────────┤                   └───┘    ┌─┴─┐
q_4: ┤ Ry(x[4]) ├┤ Ry(θ[4]) ├────────────────────────────┤ X ├──────■───────
     ├──────────┤├──────────┤                            └───┘    ┌─┴─┐
q_5: ┤ Ry(x[5]) ├┤ Ry(θ[5]) ├─────────────────────────────────────┤ X ├─────
     ├──────────┤├──────────┤                                     └───┘
q_6: ┤ Ry(x[6]) ├┤ Ry(θ[6]) ├──────────────────────────────────────────  ...
     ├──────────┤├──────────┤
q_7: ┤ Ry(x[7]) ├┤ Ry(θ[7]) ├──────────────────────────────────────────  ...
     └──────────┘└──────────┘
     └─ encoding ┘└──────────────── ansatz (3 RY layers, 2 CX chains) ───────┘
```

(Abbreviated for width; the full drawing is reproducible with
`build_model().circuit.draw(output="text", fold=130)`.)

Read left to right in three conceptual blocks:

1. **Encoding** — 8 `RY(x[i])` gates, one per qubit
2. **Ansatz** — `RY` layer → `CX` chain → `RY` layer → `CX` chain → `RY` layer
3. **Measurement** — expectation of `Z` on qubit 0

## 4.3 Block 1 — the encoding

```python
def angle_feature_map(n_features, reps=1, entanglement="linear"):
    inputs = ParameterVector("x", n_features)
    circuit = QuantumCircuit(n_features, name="AngleEncoding")
    for rep in range(reps):
        for qubit in range(n_features):
            circuit.ry(inputs[qubit], qubit)
        if rep < reps - 1:                      # entangle only BETWEEN reps
            for qubit in range(n_features - 1):
                circuit.cx(qubit, qubit + 1)
    return circuit, list(inputs)
```

With `reps = 1`, the inner `if` never fires. **The encoding is 8 `RY` gates and
nothing else — depth 1, zero two-qubit gates.** Verified:
`{'ry': 8}, depth 1`.

A consequence worth stating plainly in a defence: **at `reps=1` the encoded
state is a product state**. All entanglement in this model comes from the
ansatz, not the encoding. (At `reps=2` the feature map would add 7 `CX` gates
and depth 9 — measured — but the sweep rejected that configuration.)

### The mathematics

Each qubit starts in |0⟩. Applying `RY(θ)`:

```
RY(θ) = ⎡ cos(θ/2)   −sin(θ/2) ⎤
        ⎣ sin(θ/2)    cos(θ/2) ⎦

RY(θ)|0⟩ = cos(θ/2)|0⟩ + sin(θ/2)|1⟩
```

The Pauli-Z expectation of that single qubit is

```
⟨Z⟩ = cos²(θ/2) − sin²(θ/2) = cos(θ)
```

So an input feature `x_i ∈ [0, π]` maps to a measurable value `cos(x_i) ∈
[−1, +1]`, monotonically. **The data is directly visible in the measurement
basis.** That property is the whole reason this encoding was chosen, and
`04.7` explains what happens without it.

Because `RY` has only real matrix entries, the encoded state has **real
amplitudes** — no complex phases anywhere in the circuit.

### Data re-uploading (available, unused)

Setting `reps > 1` repeats the *same* parameters `x[i]` in later layers. This is
**data re-uploading**: it increases the expressivity of the encoded function
without adding input parameters, because interleaved trainable layers let the
model build higher-order functions of the same inputs. The sweep found it did
not help here (see 4.6), so the deployed model uses one repetition.

## 4.4 Block 2 — the ansatz (`RealAmplitudes`)

The trainable part, from `qiskit.circuit.library.real_amplitudes`:

```python
ansatz = real_amplitudes(num_qubits=8, reps=2, entanglement="linear")
```

Structure for `reps = 2`:

```
RY layer (θ[0..7])  →  CX chain  →  RY layer (θ[8..15])  →  CX chain  →  RY layer (θ[16..23])
```

- **3 rotation layers** of 8 `RY` gates = 24 parameters. In general
  `n × (reps + 1) = 8 × 3 = 24`.
- **2 entangling blocks**, each a linear `CX` chain `0→1, 1→2, …, 6→7` = 7 gates
  per block, **14 two-qubit gates total**.

### Why it is called "RealAmplitudes"

It contains only `RY` rotations and `CX` gates, all of which have real matrix
entries. The prepared state therefore always has **real amplitudes** — it never
explores the complex part of Hilbert space.

Is that a limitation? In principle yes: the ansatz cannot reach states with
non-trivial relative phases. In practice, for a classifier read out in the Z
basis, phase information is invisible at measurement anyway (this is exactly the
lesson of 4.7). Restricting to real amplitudes halves the parameter count for
the same expressible-and-measurable behaviour.

### Why linear entanglement, not all-to-all

Qiskit's default is `entanglement="full"` — every qubit pair. On 8 qubits that is
28 pairs per block.

IBM's Heron processors use a **heavy-hexagonal lattice** where each qubit couples
to at most 3 neighbours. A two-qubit gate between non-adjacent qubits must be
routed via SWAP operations, each costing more two-qubit gates.

Measured on the real `ibm_marrakesh` coupling map, transpiled at optimisation
level 3:

| entanglement | raw 2q gates | transpiled 2q gates | routing multiplier |
|---|---|---|---|
| full | 168 | **394** | 2.35× |
| linear | 42 | **42** | **1.00×** |

Linear entanglement maps onto heavy-hex **natively** — zero routing overhead.
Full entanglement pays a 2.35× SWAP penalty *on top of* its 4× structural cost,
so the realised difference is **9.4×**, not 4×.

Implied circuit fidelity at a 0.3% two-qubit error rate: **0.306 (full)** versus
**0.881 (linear)**. That is the difference between an unreadable hardware result
and a usable one.

(These figures are from the `entanglement_study` manifest entry, measured at
feature-map reps = 2; the deployed model is cheaper still.)

## 4.5 Block 3 — the observable

```python
def single_qubit_z(n_qubits, qubit):
    label = ["I"] * n_qubits
    label[n_qubits - 1 - qubit] = "Z"   # Qiskit strings are little-endian
    return SparsePauliOp("".join(label))
```

Result: `IIIIIIIZ` — identity on qubits 1–7, Pauli-Z on qubit 0.

The model output is `⟨ψ|Z₀|ψ⟩ ∈ [−1, +1]`, thresholded at 0:

```python
predicted = (expectations > threshold).astype(np.int8)   # threshold = 0.0
```

The threshold is read from configuration and recorded in the manifest, not
hardcoded at the call site, so the decision boundary is auditable alongside the
results it produced.

### Why one qubit instead of 8-qubit parity

The tutorial default is parity, `Z⊗Z⊗…⊗Z` on all qubits. We rejected it.

On hardware, the measured expectation of an 8-fold parity decays roughly as the
**product** of all eight qubits' readout and gate fidelities. With ~1–2% readout
error per qubit, the parity signal shrinks toward zero and the classification
margin is swamped by noise. A single-qubit `Z` depends on one readout channel
and the light cone feeding it, so it degrades far more gracefully.

Since the hardware comparison is this project's actual contribution, the
observable was chosen for **hardware survivability**.

A secondary benefit: Cerezo et al. (2021) showed that *global* observables induce
barren plateaus even in shallow circuits, while *local* observables provably do
not at logarithmic depth. A single-qubit Z is local. At 8 qubits this is a bonus
rather than a motive — we are far below the scale where barren plateaus bite.

**Was the observable the problem?** This was tested rather than assumed. AUC at
random weights, threshold-free, no training:

| readout | AUC |
|---|---|
| classical logistic probe (same 8 features) | 0.9992 |
| single-qubit Z | 0.521 – 0.549 |
| parity `Z⊗8` | 0.525 – 0.529 |
| sum of single-qubit Z | 0.525 – 0.546 |

All three Z-basis observables were equally blind — under the **ZZ feature map**.
Which points at the encoding, not the readout. That is section 4.7.

## 4.6 How the configuration was chosen

A sweep over feature-map and ansatz repetitions, each configuration trained to
the same sample budget so the comparison is fair (3 epochs × 320 samples,
learning rate 0.2):

| fm reps | ansatz reps | weights | depth | 2q gates | param-shift evals | val accuracy | time |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 16 | 10 | 7 | 32 | 0.8887 | 42.7 s |
| **1** | **2** | **24** | **13** | **14** | **48** | **0.9553** | 78.7 s |
| 2 | 1 | 16 | 13 | 14 | 32 | 0.8199 | 56.0 s |
| 2 | 2 | 24 | 16 | 21 | 48 | 0.8667 | 102.0 s |
| 2 | 3 | 32 | 19 | 28 | 64 | 0.9014 | 166.3 s |

**The winner — fm reps 1, ansatz reps 2 — is also nearly the cheapest.**

Two things worth presenting from this table:

1. **Deeper is not better.** The largest configuration (32 weights, 28 two-qubit
   gates, 3.9× the cheapest run time) ranks **fourth of five**. This is
   consistent with the expressibility-induced barren plateau literature: more
   expressive ansätze are harder to train, not automatically better.
2. **Encoding depth hurt.** Every `fm reps = 2` row underperforms its `fm reps =
   1` counterpart at equal ansatz depth. The extra encoding layer added gates and
   bought nothing.

### An important caveat about this sweep

The **first** sweep was worthless and is worth mentioning honestly. Run at
learning rate 0.05 with only 9 optimiser steps per configuration, every result
landed at or below chance (0.41–0.48) and the ranking was noise. Raising the
learning rate to 0.2 and extending to ~30 steps produced the table above.

The lesson: a hyperparameter sweep needs enough optimisation to move the model
off its initial state before its rankings mean anything.

## 4.7 The encoding that could not learn — the main negative result

This is the project's most transferable finding, and it is worth being able to
explain at the whiteboard.

### What was tried first

The original plan — and a very common tutorial pattern — was:

```
ZZFeatureMap  →  RealAmplitudes  →  ⟨Z⟩ readout
```

It **failed completely**. Across 1,250 optimiser steps the loss stayed flat
(0.987 → 1.004) and validation accuracy reached **0.5716**, barely above chance,
while classical baselines on identical features exceeded 0.96.

For MSE against ±1 targets, a loss of exactly 1.0 means the model output is
pinned at **zero**. It was not learning; it was sitting at the origin.

### The cause, proved directly

A `ZZFeatureMap` at `reps = 1` applies Hadamard gates followed by phase gates
(`P` and controlled-phase). After the Hadamards, every qubit is in |+⟩, so the
state is an equal superposition of all 2ⁿ basis states. Phase gates change only
**phases**, never magnitudes. The resulting state is

```
|ψ⟩ = (1/√2ⁿ) Σ_z e^{iφ(z)} |z⟩
```

Every amplitude has **identical magnitude** `1/√2ⁿ`. The expectation of `Z` on
qubit *i* is

```
⟨Z_i⟩ = Σ_z (−1)^{z_i} |amplitude_z|²
      = (1/2ⁿ) Σ_z (−1)^{z_i}
      = 0      exactly, for every input
```

Half the basis states have `z_i = 0` and half have `z_i = 1`, and they carry
equal weight, so the sum cancels identically.

**Measured confirmation** — `⟨Z₀⟩` after the feature map alone, for five
different samples:

```
-1.6e-17,  +9.5e-18,  -2.7e-17,  -1.9e-17,  +5.2e-17
all 2^8 amplitude magnitudes equal?  True  (std 1.46e-17)
```

Machine zero. **A Z-basis readout is provably blind to a phase-encoded state.**

### Precision about the claim

The exact-zero result holds at `reps = 1`. At `reps = 2` the interleaved second
Hadamard layer converts some phase back into amplitude, so `⟨Z⟩` becomes
non-zero — up to about 0.10 on our data. But the AUC evidence shows the leaked
signal is not *useful*: 0.55 against a classical probe's 0.9992. The structural
argument and the empirical one are tested separately in the test suite.

### Why the pairing is a method mismatch

`ZZFeatureMap` comes from Havlíček et al. (2019). In that paper it serves
**quantum kernel estimation**, where the measured quantity is an overlap
`|⟨φ(x)|φ(x′)⟩|²`. Overlaps **are** phase-sensitive — a phase state is exactly
right for that method.

Pairing it with an **expectation-value** readout combines two different methods
from the same paper. The failure is structural, not a tuning problem, and no
choice of Z-basis observable or learning rate can fix it.

### The fix, measured

| encoding | depth | 2q gates | AUC at random weights |
|---|---|---|---|
| ZZFeatureMap | 38 | 42 | 0.5465 ± 0.0274 |
| **RY angle** | **16** | **21** | **0.7419 ± 0.1368** |

Better signal at **half the circuit cost**. After the full change, validation
accuracy went from **0.5716 → 0.9560**.

`feature_map="zz"` is deliberately retained in the code so the failure stays
reproducible as a reported result.

## 4.8 Assembling the QNN

```python
EstimatorQNN(
    circuit=model.circuit,
    estimator=StatevectorEstimator(),
    observables=model.observable,
    input_params=model.input_params,     # x[0..7]
    weight_params=model.weight_params,   # θ[0..23]
    input_gradients=input_gradients,
    default_precision=0.0,               # EXACT
)
```

`EstimatorQNN` turns the parameterised circuit into a differentiable function:
bind inputs and weights, compute `⟨Z₀⟩`, and expose gradients.

Input and weight parameters stay **separately addressable**, so the two can be
bound independently — essential for parameter-shift gradients with respect to
weights only.

### The silent default that had to be overridden

`EstimatorQNN` defaults `default_precision` to **0.015625** — roughly 4,096 shots
of sampling noise — which silently overrides `StatevectorEstimator`'s own exact
default of `0.0`.

Left alone, the "ideal" simulator arm would be **stochastic**: two identical
forward passes differed by ~0.04. That would have made training
non-deterministic and folded sampling noise into the very baseline used to
attribute hardware error. Exactness has to be requested explicitly, and a
regression test now asserts it.

## 4.9 Gate budget and hardware feasibility

The cumulative effect of the design decisions:

| configuration | raw 2q | transpiled 2q | implied fidelity @ 0.3% |
|---|---|---|---|
| ZZ + full entanglement (original plan) | 168 | 394 | 0.306 |
| + linear entanglement (D10) | 42 | 42 | 0.881 |
| + angle encoding, 1 rep (D11 + sweep) | **14** | **14** | **0.959** |

A **28× reduction** in transpiled two-qubit gates.

The arithmetic: with per-gate error *p* and *N* two-qubit gates, circuit fidelity
is approximately `(1 − p)^N`. At `p = 0.003`: `0.997^394 ≈ 0.31` versus
`0.997^14 ≈ 0.96`.

On the actual device the measured mean two-qubit error was **0.00192**, implying
a circuit fidelity of **0.9735** at 14 gates. That is why the hardware arm
reproduced the simulator exactly.

---

**Key file:** `src/qml_colon/quantum/model.py`
**Design decisions:** D4 (observable), D10 (entanglement), D11 (encoding)
**Tests:** `tests/test_quantum_model.py` — 42 tests including gradient
verification against finite differences and the phase-state proof

**Next:** `05-training.md`
