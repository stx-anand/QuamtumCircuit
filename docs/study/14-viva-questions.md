# 14 — Likely Examiner Questions

Grouped by theme, with answers grounded in recorded evidence. The hard ones are
marked **★** — expect those.

---

## A. Scope and contribution

**★ What is actually novel here? A quantum classifier on LC25000 has been done.**

Two things. First, methodological: LC25000's 10,000 colon images come from 500
tissue tiles, so a random split leaks badly. We split at tile level and compute
all statistics by resampling tiles. Our classical baselines reach 96–98%, *below*
much published LC25000 work — which we argue is a feature of the protocol.

Second, execution: we got an 8-qubit circuit to run on real IBM Heron hardware
with **zero prediction disagreements from ideal simulation** across 100 samples.
That required cutting transpiled two-qubit gates from 394 to 14 through three
specific design corrections.

We also report two negative results that are reusable: the ZZ-feature-map /
expectation-readout mismatch, and AI transpilation adding nothing once topology
matches hardware.

**★ Does this show quantum computing is useful for medical imaging?**

No, and we do not claim it. A classical SVM on the same features reaches 0.9790.
The quantum model has 24 parameters and sees 8 numbers; ResNet18 does the
perceptual work with 11 million. What we show is that a small variational circuit
*executes faithfully* on current hardware — a prerequisite for future work, not a
demonstration of advantage.

**Why this dataset?**

Public, balanced, widely used, medically meaningful, and small enough to be
tractable. Its augmentation structure also made it an unexpectedly good vehicle
for the protocol point.

---

## B. The quantum circuit

**Walk me through your circuit.**

8 qubits, one per PCA component. First 8 `RY(x_i)` gates encode the data — one
rotation per qubit, no entanglement at this stage. Then `RealAmplitudes` with 2
repetitions: three layers of 8 `RY` gates with trainable angles, separated by two
linear `CX` chains. 24 trainable parameters, 46 gates total, depth 13, 14
two-qubit gates. We measure Pauli-Z on qubit 0 and threshold the expectation at
zero.

**★ Your encoding at reps=1 has no entanglement. Isn't the encoding then
classical?**

Correct, and worth being precise about: the encoded state before the ansatz is a
product state. All entanglement comes from the ansatz's `CX` chains. The sweep
tested an entangling encoding (reps=2, which adds 7 `CX`) and it scored *worse* —
0.8667 against 0.9553 at equal ansatz depth. So the extra encoding entanglement
cost gates and bought nothing here.

**Why `RY` and not `RX` or `RZ`?**

`RZ` would be useless: it applies a phase and leaves `⟨Z⟩` unchanged, so the data
would be invisible to our readout — the same failure as the ZZ feature map. `RY`
rotates the amplitude between |0⟩ and |1⟩ in a real-valued way, giving
`⟨Z⟩ = cos(θ)`. `RX` would work similarly; `RY` is the conventional choice and
keeps all amplitudes real.

**Why 8 qubits?**

The qubit count sets the feature count. Eight is enough for the classical
baselines to reach 96–98% on these PCA components, and small enough to simulate
exactly and execute reliably. More qubits would mean more gates and worse
fidelity for no demonstrated benefit.

**★ Why a single-qubit observable rather than parity?**

Hardware survivability. An 8-fold parity expectation decays roughly as the
product of all eight qubits' fidelities, so with 1–2% readout error per qubit the
signal is swamped. A single-qubit Z depends on one readout channel. Since the
hardware comparison *is* our contribution, we chose the observable that survives
it. There is a secondary benefit — local observables avoid cost-function-induced
barren plateaus — but at 8 qubits that is a bonus, not the reason.

We also tested it: under the ZZ feature map, single-qubit Z, parity, and sum-of-Z
all scored AUC 0.52–0.55. The observable was ruled out before we blamed the
encoding.

---

## C. The ZZ feature map finding

**★ Explain why the ZZ feature map could not learn.**

A `ZZFeatureMap` applies Hadamards then phase gates. After the Hadamards every
qubit is in |+⟩, so the state is an equal superposition of all 2ⁿ basis states.
Phase gates change only phases, never magnitudes. So every amplitude has
identical magnitude `1/√2ⁿ`, and

```
⟨Z_i⟩ = Σ_z (−1)^{z_i} |amp|² = (1/2ⁿ) Σ_z (−1)^{z_i} = 0
```

exactly, because half the basis states have `z_i = 0` and half have `z_i = 1`
with equal weight. We measured it: `⟨Z₀⟩ ≈ 1e-17` for every sample, and verified
all 256 amplitude magnitudes were equal to within 1.46e-17.

So the data is entirely in phases, and a Z-basis measurement is provably blind to
phases. Training could not converge: loss flat at 1.0 across 1,250 steps,
accuracy 0.5716.

**Then why does `ZZFeatureMap` exist?**

It comes from Havlíček et al. 2019, where it serves **quantum kernel
estimation** — the measured quantity is an overlap `|⟨φ(x)|φ(x′)⟩|²`, which *is*
phase-sensitive. A phase state is exactly right for that method. Our mistake, and
a common tutorial pattern, was pairing it with an expectation-value readout:
combining two different methods from the same paper.

**Could you have fixed it by deepening the ansatz?**

In principle the ansatz could learn to rotate phase into amplitude. In practice a
shallow `RealAmplitudes` cannot, and deepening it fights the encoding — more
gates, worse hardware fidelity. The sweep had already shown deeper ranking worse.
We considered it and rejected it; switching the encoding gave better signal at
*half* the circuit cost.

**Is this finding specific to reps=1?**

The exact-zero proof holds at reps=1. At reps=2 the second Hadamard layer leaks
some phase into amplitude, giving `⟨Z⟩` up to ~0.10. But the AUC evidence shows
the leaked signal is not useful — 0.55 against a classical probe's 0.9992. We
test the structural and empirical claims separately.

---

## D. Data and methodology

**★ Why are your accuracies lower than published LC25000 results?**

Because our split is honest. Those 10,000 images come from 500 tissue tiles with
~20 augmentations each. Under a random split, a tile's rotations land on both
sides with ~99% probability, so test accuracy partly measures recall of tissue
already seen. We split at tile level, which removes that inflation.

We would argue LC25000 results should always state how the split was constructed,
and that cross-paper comparisons using different protocols are not meaningful.

**How did you recover which tile each image came from? Filenames don't say.**

They don't — `colonca1.jpeg` through `colonca5000.jpeg` with no grouping
information. We used the published LC25000-clean clustering, which recovered
source-tile identity for exactly this problem. It maps to our image keys
directly. We validate it against the structural prior: we expect ~500 groups of
~20; we measured 506 groups, mean 19.76, median exactly 20, with no group
spanning both classes.

**What if that external grouping is wrong?**

Two defences. It is peer-reviewed and published for this purpose, which is more
defensible than a grouping we invent. And we validate it independently — the
median of exactly 20 strongly corroborates it. We also implemented an
embedding-clustering fallback, though it was never needed.

**★ You only keep 50.31% of the variance with 8 components. Isn't that a
problem?**

It is a real ceiling and it is in our limitations. But empirically the retained
variance carries the signal: a *linear* classifier on those 8 components reaches
0.9640, and an RBF SVM 0.9790. We checked this deliberately *before* committing
to a long quantum training run, precisely to avoid training on features with no
signal.

**Why fit PCA on training data only?**

PCA directions are learned from data. Fitting on all 10,000 images would encode
test-set structure into the representation, biasing test accuracy upward. It is a
subtler leak than a bad split because it hides inside a transform — it would
survive a perfectly correct group split. A test spies on `PCA.fit` and fails if
any validation or test row reaches it.

---

## E. Statistics

**★ All three of your comparisons are inconclusive. Isn't that a failed
experiment?**

No — it is the correct answer given the evidence. The mitigated and unmitigated
arms differ by **one sample out of 100**. With 56 independent tissue groups behind
those 100 images, a one-sample difference cannot be distinguished from noise.

The alternative is worse: a per-image bootstrap would give intervals roughly 4.5×
narrower and could have reported a "statistically significant 1% regression from
error mitigation" on the basis of one flipped image. Our pre-declared plan
committed to the inconclusive verdict in advance, so it is not a post-hoc retreat.

The positive result does not need significance anyway: the unmitigated arm agreed
with the simulator on **every** sample. That is a descriptive fact.

**Why √20 for the interval width?**

For clustered data with cluster size *m*, effective sample size is roughly `n/m`,
and standard error scales as `1/√n`. So treating `n` correlated samples as
independent understates the interval by about `√m`. With ~20 images per tile that
is ~4.5×.

**Why do your confidence intervals reach 1.0000?**

With 56 groups and 98% accuracy, many bootstrap resamples contain no errors at
all, so the upper bound saturates at 1.0. It is a genuine feature of a percentile
bootstrap near a boundary, not a bug.

**Could you narrow them?**

Only with more **independent tissue**, not more augmentations of the same tissue.
That is a dataset limitation, not an analysis choice.

**★ Your quantum model scored 0.9800 and the SVM 0.9790. Didn't you beat it?**

No, and this is the most important thing not to claim. Those are measured on
different sample sets: the quantum figure on a 100-sample hardware subset (56
groups), the SVM on the full 1,474-image test split (77 groups). Their
group-level intervals overlap substantially. The numerical ordering is not
evidence of anything, and reading it as advantage would be exactly the error our
protocol is designed to prevent.

---

## F. Hardware

**How do you know the hardware result is real and not a simulator?**

Two provider job IDs are recorded — `da1hqpe3kjvs7386osog` and
`da1hrq4dedkc73er2hl0` — and every hardware number traces back to them through
the manifest. We also captured a calibration snapshot of the physical qubits used
at submission time, giving a measured mean two-qubit error of 0.00192.

**★ Zero disagreements out of 100 looks suspiciously good. Explain it.**

It follows from two measurements we made beforehand. The circuit has 14 two-qubit
gates at a measured 0.00192 error rate, implying circuit fidelity ≈ 0.973. And
the shot-noise bridge showed the median decision margin is ~29× the sampling
noise at 4,096 shots. A high-fidelity circuit plus a wide decision margin predicts
exactly this. The result is what the two preceding checks said it would be.

**Why did error mitigation make accuracy worse?**

It did not, in any meaningful sense. Mitigation *improved* the expectation values
— mean absolute deviation from ideal fell 0.0282 → 0.0182, a 35% improvement,
which is precisely what ZNE is designed to do. But one sample sat near the
threshold and crossed it, so thresholded accuracy moved from 0.9800 to 0.9700.
The difference is statistically inconclusive.

The real explanation is that the unmitigated arm was already perfect. There was
no error left to recover, so mitigation could only add variance. That suggests a
general criterion: mitigation earns its cost — here 3.22× the QPU time — when the
unmitigated arm is *measurably degraded*.

**Why did AI transpilation show no benefit?**

Because after we chose linear entanglement, the circuit already routes onto
heavy-hex at multiplier 1.00 — zero SWAPs. There was nothing left to optimise.
Under the original all-to-all entanglement the AI arm would likely have shown a
large apparent win, but it would have been undoing routing damage we inflicted on
ourselves. The honest finding is that AI transpilation adds nothing when the
ansatz topology already matches the hardware.

**★ Your cost estimate was wrong by 13×. Why is that in the paper?**

Because the roadmap listed a "cloud execution cost audit" as a deliverable, and an
audit that reports only convenient numbers is not an audit. More importantly, a
cost gate that *under*-predicts is worse than no gate — it grants false
confidence. The campaign stayed within budget by margin, not because the guard
worked. We recalibrated from measurement with a safety factor; the same campaign
now estimates 752 s and is refused. It is also the single most useful number for
anyone planning a similar experiment on a free tier.

---

## G. Engineering and reproducibility

**How do I know these numbers are real?**

`python -m qml_colon.reproduce --all` regenerates every figure and table from
recorded artifacts, validates provenance in both directions, traces every
manuscript number to a recorded output, and checks the environment against pinned
versions. It exits non-zero on any failure.

**What does "provenance in both directions" mean?**

Every manifest entry resolves to a stored file, **and** every stored file has a
manifest entry. The second direction is the one that catches things — it found
three unrecorded artifacts and a test that had polluted the production manifest
with a path pointing into a pytest temporary directory.

**★ Did you write any bugs?**

Several, and they are documented in `11-findings-and-bugs.md`. Four would have
silently corrupted results: a float32 clip that pushed 15 rotation angles past π;
`EstimatorQNN`'s shot-noise default that would have made the "ideal" baseline
stochastic; a budget guard that never fired on short epochs; and the cost model.
None were found by inspection — each was caught by a test asserting a specific
checkable property. That is the argument for the test suite.

**How much of this is quantum versus classical?**

Honestly: most of the work is classical. ResNet18 has ~11M parameters; the
quantum circuit has 24. The quantum part is the classifier operating on 8
compressed features. We state this plainly rather than overselling the quantum
contribution.

---

## H. Future work

**What would you do next?**

Three directions in order of value:

1. **Run the quantum arm on the full test split**, not 100 samples, so it is
   directly comparable to the classical baselines. Blocked only by QPU budget.
2. **Try the quantum kernel method** with `ZZFeatureMap` used as designed — it
   would directly contrast the two methods from Havlíček et al. on the same data,
   with our leakage-controlled protocol.
3. **More qubits, more components.** Eight components retain 50% variance; 16
   qubits would retain more, at the cost of fidelity. The fidelity/variance
   trade-off is itself a measurable question.

**What is the main limitation?**

Effective sample size. Ten thousand images, but ~506 independent tissue tiles,
and only 56 groups in the hardware subset. That is why everything is inconclusive,
and it can only be fixed with more independent tissue.

**Would this scale?**

Not straightforwardly. Parameter-shift gradients cost 2 evaluations per parameter,
so cost grows linearly in parameters and the circuit grows with qubits. At 50
qubits, barren plateaus become a real obstacle — and there is a 2025 result
arguing that circuit families provably free of barren plateaus tend to be
classically simulable, which is a genuine tension for the whole field rather than
for this project specifically.

---

## I. External validation

**Q. Why did you add a second dataset late in the project?**
Because LC25000 — even split correctly by source tile — comes from one collection.
A within-dataset split cannot test whether the model learned tissue or that
collection's acquisition. NCT-CRC publishes a patient-disjoint train/test
division, so it can.

**Q. What happened?**
Classical models transferred (0.9379 balanced accuracy). The first quantum circuit
fell to chance (AUC 0.5039), and a pre-specified class-weighted arm below it
(0.4501). Tracing why, we found the readout could see only 3 of its 8 inputs.
With the readout corrected, the circuit transferred: test AUC 0.968.

**Q. Why report AUC instead of accuracy?**
The test set is 62.46% tumour, so "always tumour" scores 0.6246 accuracy. AUC is
threshold-free and balance-free; 0.50 means no ranking survived.

**Q. You first explained the failure by periodicity. What changed?**
A pre-registered control: a *linear* classifier on the same three components
inverts on the external cohort too (test AUC 0.41). So the inversion belongs to
those components, not to the quantum readout. We withdrew the periodicity
account and say so.

**Q. Is your validation split leaky, since NCT-CRC has no patient IDs?**
It is per-image, so validation is optimistic. But the classical arms use the same
split and lose at most 0.0124 AUC from validation to test, and so does the
round-2 circuit (it gains 0.003). The reported test figures are on the authors'
independent cohort.

**Q. Did you tune round 2 on the test set?**
No. Readout position was fixed by the light-cone argument; reps were chosen on
validation by rules recorded before any round-2 result; each final model was
evaluated on test once. The test splits had been seen in round 1 and by a smoke
test of the runner — that is disclosed with every round-2 result.

**Q. Is the corrected circuit as good as classical?**
No: test AUC 0.968 against 0.982, balanced accuracy 0.877 against 0.938. It
transfers; it does not win. We make no advantage claim.

**Q. What would you do with more time?**
A lower learning rate (training oscillated on NCT-CRC), more epochs, and a second
external cohort. On hardware: repeated runs on fixed qubits across days, to
measure how much placement varies; and choosing qubits before running rather than
leaving it to the day's calibration.

**Q. Your round-2 mitigation made the results worse. Why report it?**
Because the declared comparison said so: deviation 0.0644 → 0.2122. Then we found
out why. The mitigated run landed on different physical qubits from the
unmitigated one. A control declared beforehand, unmitigated on the *same* qubits,
kept only 0.435 of the signal against 0.850 the day before. So the qubits halved
the signal, and on those qubits mitigation helped a little (0.2382 → 0.2122). We
report the declared result and the explanation, and labelled the control
exploratory.

**Q. On some hardware runs accuracy was higher than the simulator's. How?**
It isn't a real improvement. On the poorer qubits the hardware shrank the outputs
and shifted them up by about 0.06. Our NCT-CRC model's outputs sit too low for
the zero threshold (its calibrated threshold is −0.0856), so the shift happened to
fix decisions; all 12 flips went upward. At the calibrated threshold the
advantage disappears: simulator 0.89, same-qubit control 0.86.

**Q. How do you know it was the qubits and not just a bad day?**
We put the circuit back on the previous day's qubits on the same day. It kept
0.859 of the signal, against 0.435 on the other qubits a few hours earlier.

**Q. Did you use several IBM accounts to get more QPU time?**
Some runs used teammates' own accounts. They are members of this project team,
and each used their own allowance. Each account is accounted separately, and
every run records which account it used.

---

## J. The light cone (the question you most need to answer well)

**Q. How many of your 24 parameters actually affect the output?**
In round 1, six. The readout is `Z` on qubit 0, and under a linear CX ladder with
two entangling layers its light cone covers qubits 0–2 only. The six weights in
that cone are the only ones that can move the output. We measured it by
perturbing each weight; we also derived it by hand.

**Q. So your classifier used three of its eight features?**
Yes — PCA components 0, 1 and 2. Scrambling any of components 3–7 changes the
output by about `1e-15`. On LC25000 three components were enough (a classical
model on them reaches 0.993), which is why it did not show up. On NCT-CRC they
were not.

**Q. How do you find a light cone?**
Evolve the observable backwards — the Heisenberg picture, `U† Z U` — and track
where it spreads. A CX copies `X` from control to target and `Z` from target to
control. `Z` on qubit 0 only ever sits on a control, so it spreads one rung per
entangling layer: two layers, qubits 0–2.

**Q. Why did you pick qubit 0?**
Honestly, it was the default and the light cone was never measured. It is the
worst choice on a linear ladder. `Z` on qubit 7 sees every input on the same
circuit, because `Z` travels target-to-control and the ladder is undone in
exactly that direction.

**Q. Does that invalidate your hardware result?**
No, but it narrows it. Zero disagreements was achieved with only 3 of 14 CX gates
able to carry noise to the measured qubit. Round 2, with all 21 inside the light
cone, deviated from ideal 2.3× as much and had 2 disagreements in 100 — but the
same accuracy. More noise in the numbers, same decisions. It is not a controlled
comparison: the device and date differ, and so do the physical qubits, which we
later found can matter even more: on one device on one day, the same circuit kept 0.859 of its signal on one chain of physical qubits and 0.435 on another.

**Q. And the classical comparison?**
The inputs were identical, the information was not: 8 components for the
classical arms, 3 for the circuit. The fair, information-matched comparison is
a classical model on components 0–2 — and on NCT-CRC a *linear* model there
inverts on the external cohort (test AUC 0.41), which is also what explained
round 1's failure, not anything quantum.

**Q. What did you do about it?**
Treated it as an error, not a footnote: wrote the fix and the selection rules
down before running anything (an OpenSpec change with a timestamped design),
moved the readout to qubit 7, re-ran both datasets choosing configurations on
validation data only, and evaluated each final model on test once. The training
stage now checks coverage automatically and refuses a readout that cannot see
every input.

---

## Three sentences to have ready

> The interesting result is not that a quantum classifier reached 98% — a
> classical SVM on the same features reaches 97.9%. It is that the quantum model
> ran on real hardware with zero disagreements from ideal simulation, once we
> fixed three circuit design choices that cut the gate count 28-fold.

> We also found that the common tutorial pairing of a ZZ feature map with an
> expectation-value readout cannot learn at all, for a structural reason: the
> feature map produces a state whose Pauli-Z expectations are exactly zero.

> All our comparisons are statistically inconclusive, and that is deliberate —
> with 56 independent tissue groups, a one-sample difference is noise, and
> reporting it as significant would be the exact error our protocol prevents.

> Our first quantum circuit fell to chance on patients from a different hospital
> because its readout could only see three of its eight inputs — a light cone we
> had never measured. Moving one observable fixed it: test AUC 0.97, close to but
> still below the classical models.
