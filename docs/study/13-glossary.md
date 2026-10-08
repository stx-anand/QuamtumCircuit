# 13 — Glossary

Terms used in this project, defined in the sense they are used here.

---

## Quantum computing fundamentals

**Qubit.** The quantum analogue of a bit. Its state is `α|0⟩ + β|1⟩` with complex
`α, β` satisfying `|α|² + |β|² = 1`. Measuring in the computational basis yields
0 with probability `|α|²`.

**State vector.** The complete description of an *n*-qubit system: a vector of
`2ⁿ` complex amplitudes. For our 8 qubits that is 256 amplitudes — about 4 KB,
which is why classical simulation is trivially cheap here.

**Superposition.** A qubit in a combination of |0⟩ and |1⟩ simultaneously, rather
than one or the other.

**Entanglement.** A multi-qubit state that cannot be written as a product of
individual qubit states. Created here by `CX` gates. Without entanglement, an
*n*-qubit circuit is just *n* independent single-qubit circuits.

**Product state.** The opposite: a state that *does* factorise. Note that our
encoding at reps = 1 produces a product state; all entanglement comes from the
ansatz.

---

## Gates

**`RY(θ)`.** Rotation about the Y-axis of the Bloch sphere:

```
RY(θ)|0⟩ = cos(θ/2)|0⟩ + sin(θ/2)|1⟩      giving  ⟨Z⟩ = cos(θ)
```

Real-valued matrix entries, so it introduces no complex phase. The only
parameterised gate in our circuit.

**`CX` (CNOT).** Two-qubit gate: flips the target qubit if the control is |1⟩.
The standard entangling primitive.

**`CZ`.** Controlled-Z. A native two-qubit gate on IBM Heron hardware; our `CX`
gates are translated into `CZ` plus single-qubit rotations during transpilation.

**`H` (Hadamard).** Maps |0⟩ → (|0⟩ + |1⟩)/√2, creating equal superposition.
Appears in `ZZFeatureMap` and is the reason it produces a phase state.

**Phase gate (`P`, `RZ`).** Applies a phase `e^{iφ}` to the |1⟩ component.
**Crucially, it does not change measurement probabilities in the Z basis** —
which is the entire mechanism behind the ZZ feature map failure.

---

## Circuit structure

**Feature map / encoding.** The part of the circuit that embeds classical data
into a quantum state. Ours applies `RY(x_i)` to qubit *i*.

**Angle encoding.** Encoding each feature as a rotation angle. Simple, shallow,
and — importantly here — visible in the Z measurement basis.

**Amplitude encoding.** Encoding `2ⁿ` values in the amplitudes of an *n*-qubit
state. Exponentially compact but requires exponentially deep state preparation,
which is why it is impractical on current hardware.

**Phase encoding.** Encoding data in the *phases* of a uniform superposition.
Compact and expressive, but **invisible to Z-basis measurement** — see
`04-quantum-circuit.md` §4.7.

**Ansatz.** The trainable part of the circuit — a fixed gate structure with free
parameters, analogous to a neural network architecture.

**`RealAmplitudes`.** Qiskit's `RY`-plus-`CX` ansatz. Named because every gate has
real matrix entries, so the prepared state always has real amplitudes.

**Data re-uploading.** Repeating the *same* input parameters in several layers,
interleaved with trainable layers. Increases the expressivity of the encoded
function without adding input parameters. Available here (`feature_map_reps > 1`),
but the sweep rejected it.

**Depth.** The number of sequential gate layers — roughly, how long the circuit
takes to execute. Gates on disjoint qubits run in parallel and share a layer.

**Entanglement topology.** Which qubit pairs are entangled. `full` = all pairs;
`linear` = a chain `0–1, 1–2, …`.

**Light cone (of an observable).** The gates, qubits and inputs that can
influence a measurement — its causal past. Anything outside it can be removed
without changing the expectation value, for every input and every weight. Round
1's readout, `Z` on qubit 0, had a light cone of qubits 0–2: the model used 3 of
its 8 inputs. See `04-quantum-circuit.md` §4.5a.

**Heisenberg picture.** Evolving the observable backwards (`U† Z U`) instead of
the state forwards. Makes light cones easy to trace by hand: follow where the
operator spreads as each gate is undone.

**Live parameter / live gate.** One that can change the model's output. Round 1:
6 of 24 weights and 3 of 14 CX gates were live.

**Readout coverage.** The set of input features inside the readout's light cone.
Now checked automatically before training (`quantum/coverage.py`), and training
refuses an incomplete readout unless told it is reproducing round 1.

---

## Measurement

**Observable.** A Hermitian operator whose expectation value is measured. Ours is
`Z₀` — Pauli-Z on qubit 0.

**Expectation value `⟨Z⟩`.** The average measurement outcome, in `[−1, +1]`.
Estimated on hardware by repeated measurement; computed exactly on a simulator.

**Pauli operators.** `I` (identity), `X`, `Y`, `Z`. In Qiskit, Pauli strings are
**little-endian**: `IIIIIIIZ` means `Z` on qubit **0**, the rightmost character.

**Local versus global observable.** Local acts on few qubits (our `Z₀`); global
acts on all (parity `Z⊗8`). Global observables induce barren plateaus and decay
much faster under hardware noise.

**Shots.** The number of repeated circuit executions used to estimate an
expectation value. Standard error scales as `1/√shots`, so `precision =
1/√shots`. 4,096 shots gives precision 0.015625.

---

## Training

**Variational Quantum Circuit / VQC.** A parameterised circuit whose parameters
are optimised classically. The quantum computer evaluates; the classical
optimiser updates.

**Parameter-shift rule.** An **exact** analytic gradient for parameterised
rotation gates:

```
∂⟨Z⟩/∂θ = ½ [ f(θ + π/2) − f(θ − π/2) ]
```

Costs 2 circuit evaluations per parameter — 48 for our 24 weights.

**Barren plateau.** A regime where gradients vanish exponentially with qubit
count, making training infeasible. Caused by excessive expressibility, global
observables, hardware noise, or excess entanglement. **At 8 qubits we are well
below this regime**, and our measured gradients were healthy.

**`EstimatorQNN`.** Qiskit Machine Learning's wrapper turning a parameterised
circuit plus observable into a differentiable function.

**`TorchConnector`.** The bridge making an `EstimatorQNN` a PyTorch `Module`, so
standard autograd and optimisers work.

**Primitive.** Qiskit's execution abstraction. `Estimator` returns expectation
values; `Sampler` returns measurement distributions.

**`StatevectorEstimator`.** The exact, noiseless reference estimator — pure NumPy
linear algebra, no GPU support.

---

## Hardware

**Transpilation.** Rewriting a circuit into a device's native gate set and
mapping logical qubits onto physical ones, inserting SWAPs where connectivity
requires.

**Basis gates.** The gates a device physically implements. On `ibm_marrakesh`:
`cz, id, rz, sx, x`.

**Coupling map.** Which physical qubit pairs support two-qubit gates.

**Heavy-hex lattice.** IBM's qubit topology — a hexagonal arrangement where each
qubit couples to at most 3 neighbours, chosen to reduce crosstalk. Sparse
connectivity is why all-to-all entanglement is expensive.

**Heron.** IBM's current processor family. `ibm_marrakesh` is Heron r2 with 156
qubits.

**SWAP overhead.** Extra two-qubit gates inserted to move quantum states between
non-adjacent qubits. Measured here: 2.35× for full entanglement, **1.00×** (none)
for linear.

**PUB (Primitive Unified Bloc).** Qiskit Runtime V2's job unit: a tuple of
(circuit, observable, parameter values). Parameter broadcasting lets one PUB carry
an entire dataset.

**Readout error.** Probability of misreading a qubit's final state. Typically
1–2% per qubit on current hardware.

**Circuit fidelity.** Probability the circuit executes without error,
approximately `(1 − p)^N` for *N* two-qubit gates at error rate *p*.

---

## Error mitigation

**Error mitigation versus correction.** *Correction* uses redundant physical
qubits to detect and fix errors, requiring far more qubits than we have.
*Mitigation* post-processes noisy results to estimate the noiseless value, needing
no extra qubits — practical today.

**Zero-noise extrapolation (ZNE).** Run the circuit at several *amplified* noise
levels, observe the degradation, extrapolate back to zero noise.

**Gate twirling.** Randomise gate implementations so coherent errors average into
stochastic ones, which are easier to model and correct.

**Resilience level.** Qiskit Runtime's mitigation setting. Level 0 = none;
level 2 = ZNE plus twirling. Measured cost: **3.22×** the QPU time.

**Physical qubits / layout / placement.** Which of the device's 156 qubits the
circuit actually runs on. The transpiler chooses them from that day's calibration
unless they are pinned (`--layout`). It mattered more than mitigation: the same
circuit, on one device on one day, kept 0.859 of its signal on one chain and 0.435
on another.

**Signal retention ("signal kept").** How much of the ideal ⟨Z⟩ reaches the
hardware readout: the least-squares scale of hardware values on ideal values, so
1 keeps everything. Noise pulls values toward zero.

**Paired control.** An unmitigated run on the *same* physical qubits, the same day,
as a mitigated run. It is the only fair baseline for what mitigation does.

**Output offset.** A shift of every hardware value up or down, beyond the
shrinkage. With a threshold the model already sits away from, an offset can flip
decisions in one direction only, and can make hardware look *better* than the
simulator. Check accuracy at the calibrated threshold.

---

## Machine learning and statistics

**Data leakage.** Information from the test set influencing training, inflating
apparent performance. Here it arises through augmentation: rotations of one tissue
tile landing on both sides of the split.

**Prototype group.** All augmented images derived from one original tissue tile.
The unit of statistical independence in this project.

**Group-disjoint split.** No prototype group contributes images to more than one
split.

**Bootstrap.** Estimating uncertainty by resampling with replacement. **The unit
you resample defines what you treat as independent** — the central point of D7.

**Paired test.** Comparing two methods on the *same* samples, removing shared
variance. More powerful than comparing independent samples.

**Confidence interval.** A range that would contain the true value in 95% of
repeated experiments. Wider intervals mean less evidence, not a worse model.

**p-value.** The probability of observing a difference at least this extreme if
there were truly no difference. Below 0.05 (our pre-declared threshold) is
conventionally "significant".

**Inconclusive.** Our verdict when the interval spans zero — we report **no
difference in either direction**, rather than asserting one.

**PCA.** Principal Component Analysis — projects onto the directions of greatest
variance. Fitted on training data only.

**Transfer learning.** Reusing a network pretrained on one task (ImageNet) as a
feature extractor for another (histopathology).

**Frozen backbone.** A pretrained network whose weights are not updated.

**ROC-AUC.** Area under the receiver operating characteristic curve. Measures
*ranking* quality independently of the decision threshold.

**Balanced accuracy.** Mean of per-class recall. Guards against a majority-class
artifact.

---

## Project-specific terms

**Working set.** The 10,000 colon images after ingestion.

**Split manifest.** The frozen record of which groups and images belong to which
split, with a content hash.

**Working-set hash.** A hash of every (key, label, group) triple, used to detect a
stale split.

**Evaluation subset.** The frozen 100 test samples used for hardware execution.

**Arm.** One experimental condition — ideal, unmitigated, or mitigated.

**Pre-declared analysis plan.** Arms, metric and significance threshold fixed and
timestamped before results existed.

**Provenance manifest.** `artifacts/manifest/manifest.json` — content hash, seed,
producing stage, and upstream links for every artifact.

**Dry run.** The hardware campaign's default: everything except submission.

---

## External validation

**Internal validation.** Testing on data held out from the *same* collection
used for training. Catches memorisation; cannot catch dependence on scanner,
stain or cohort.

**External validation.** Testing on data from a *different* source — other
patients, another institution, a different scanner. The standard evidence that a
medical-imaging model learned biology rather than acquisition artifacts.

**Patient-disjoint split.** No patient contributes images to more than one
split. Stronger than our prototype-group split, which guarantees only that no
augmented *tile* spans the boundary.

**Cohort.** A distinct group of patients. NCT-CRC's training and validation sets
come from disjoint cohorts, which is what makes it usable as an external set.

**Domain shift.** The systematic difference between two datasets of the same
nominal task — here, different staining intensity, scanner optics and
preparation protocol. The thing external validation measures resistance to.

**Negative transfer.** When a representation that performs well on its source
dataset performs poorly on a new domain. A reportable finding, not a failure.

**NCT-CRC-HE-100K / CRC-VAL-HE-7K.** Kather et al.'s colorectal histology
datasets (Zenodo `1214456`): 100,000 training tiles and 7,180 validation tiles
from separate patient cohorts, 224x224 at 0.5 um/pixel.

**TUM / NORM.** The two NCT-CRC classes used here: colorectal adenocarcinoma
epithelium (label 1) and normal colon mucosa (label 0). Chosen to match the
existing LC25000 binary task.

**Majority-class rate.** The accuracy of always predicting the commonest class
-- 0.6246 on CRC-VAL-HE-7K. The floor that any accuracy figure must be read
against, and the reason balanced accuracy is used instead.

**Go/no-go gate.** A decision rule fixed *before* the measurement, which decides
whether later work proceeds. Ours: best classical balanced accuracy >= 0.85 on
the patient-disjoint holdout. A threshold chosen afterwards is a
rationalisation, not a rule.

**Covariate shift.** A change in the distribution of a model's *inputs*
between training and deployment, with the input-to-label relationship assumed
unchanged. Measured here per PCA component as the shift in mean, in units of
training standard deviation: 0.16 SD on LC25000's test split, 0.62 SD on
NCT-CRC's.

**Inverted ranking.** An ROC-AUC significantly *below* 0.5: the model ranks the
negative class above the positive one more often than chance. Different from an
AUC of 0.5, which means no ranking at all. The class-weighted quantum arm's AUC
of 0.4501, with a 95% interval excluding 0.5, is an inverted ranking.

**Bootstrap interval for AUC.** Resample the test set with replacement many
times (2,000 here), recompute AUC each time, and take the 2.5th and 97.5th
percentiles. `P(AUC < 0.5)` is the fraction of resamples below chance.

**Class weighting.** Scaling each sample's loss by a weight inversely
proportional to its class's frequency, so the minority class is not drowned out.
Normalised here to mean 1 so the effective learning rate is unchanged.

**Dumbbell plot.** One vertical segment per category joining two values — here
validation and test AUC. The segment length is the gap. Used instead of a line
plot because joining categories with lines implies a trend across them.

**Range request.** An HTTP request for a byte interval of a file
(`Range: bytes=0-1023`), answered with status 206. What lets `data/fetch.py`
download eight parts of one archive concurrently.

---

**Next:** `14-viva-questions.md` -- then `15-external-validation.md`
