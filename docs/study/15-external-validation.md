# 15 — External Validation on NCT-CRC

Why a second dataset was added, what it proves that LC25000 cannot, and how the
go/no-go gate works.

**Status:** the Day-1 gate has run and **passed** — best classical balanced
accuracy **0.9379** on the patient-disjoint holdout, CI [0.9258, 0.9488]. The
representation transfers across cohorts. Full numbers in `09-results.md` §9.15
and `docs/logs.md` §10. Round 1's quantum arm failed to transfer; the cause was
its readout's light cone, and **round 2's corrected circuit transfers** (§15.6b–c).

---

## 15.1 The objection this answers

LC25000's 10,000 colon images derive from roughly 500 original tissue tiles,
each augmented about twenty times by rotation and flipping. `02-data-leakage-and-
splitting.md` explains the consequence: under a naive random split, rotations of
the *same* tile land in both train and test, and the reported accuracy measures
memorisation rather than generalisation.

This project already handles that correctly — the split is **group-disjoint**,
so no prototype group spans the boundary. That is the right fix, and it is the
project's main methodological contribution.

But it has a ceiling. Group-disjoint splitting removes the augmentation leak; it
cannot remove the fact that **all 500 tiles come from one source collection**.
Train and test still share scanner, staining protocol, laboratory, and patient
cohort. A model can score well by learning the colour cast of one lab's
haematoxylin batch, and a within-dataset split will never reveal it.

The honest limit of an LC25000-only result is therefore:

> "accurate on held-out tissue tiles from the same collection"

which is weaker than what a reader assumes a classifier claims.

---

## 15.2 What external validation adds

| | Internal split (LC25000) | External validation (NCT-CRC) |
|---|---|---|
| Removes augmentation leak | yes, via grouping | not applicable |
| Different patients | no | **yes** |
| Different scanner / stain | no | **yes** |
| Different institution | no | **yes** |
| Answers | "did it memorise tiles?" | "does it transfer at all?" |

Training on one cohort and testing on an entirely separate one is the standard
evidence that a medical-imaging classifier has learned tissue morphology rather
than acquisition artifacts. It is the difference between a result and a claim.

---

## 15.3 The dataset

**NCT-CRC-HE-100K** and **CRC-VAL-HE-7K**, Kather et al., Zenodo record
`1214456`.

- 100,000 training tiles from 86 slides; 7,180 validation tiles from a
  **separate patient cohort**
- 224×224 pixels at 0.5 µm/pixel, H&E stained, colorectal tissue
- Nine tissue classes; this project uses two

The authors publish the train/test division themselves, and the two sides are
**patient-disjoint by construction**. That published boundary is what carries
the claim — it is not a split we chose, so we cannot have chosen it favourably.

### The two classes used

To keep the task identical to the existing one:

| Directory | Meaning | Label code |
|---|---|---|
| `NORM` | Normal colon mucosa | 0 |
| `TUM` | Colorectal adenocarcinoma epithelium | 1 |

Same label codes as LC25000 (`colon_n` → 0, `colon_aca` → 1), so the two
results are directly comparable. The other seven classes (adipose, background,
debris, lymphocytes, mucus, smooth muscle, stroma) are not extracted.

### Counted contents

| Set | TUM | NORM | Total |
|---|---|---|---|
| `CRC-VAL-HE-7K` (test) | 1,233 | 741 | **1,974** |
| `NCT-CRC-HE-100K` (train pool) | 14,317 | 8,763 | 23,080 |

These are read from each archive's own zip central directory, not quoted from
the paper. That distinction caught a real error: an earlier draft recorded the
test set as 1,235 TUM, a figure carried from the literature, which the archive
contradicts by two files. The error was caught by counting the archive's zip
directory directly — `scripts/nct_count_archive.py`, which exits non-zero on a
mismatch and was run before any GPU time was spent.

**A correction worth knowing about.** These notes originally said that
`ingest_set(strict=True)` itself refused to load on a count mismatch. It did not:
it printed a note and carried on. The archive counter was the real guard. Strict
mode has since been fixed to fail the stage, so the description is now true —
but it was not true when the Day-1 run happened.

**Exam point.** The test set is **62.46% TUM**. A classifier that answers "TUM"
every time scores 0.6246 accuracy. This is why every metric on this dataset is
reported as *balanced* accuracy — the mean of per-class recall — which scores
that degenerate classifier at 0.50, where it belongs.

---

## 15.4 A limitation that is stated, not hidden

**The filenames contain no patient identifiers.** They look like
`TUM-TCGA-YYKLKLPC.tif`, where `TCGA` is a constant literal in all 7,180
entries — a source-archive label, not a patient ID — and the trailing block is
an opaque per-tile code.

So tiles **cannot** be grouped by patient *within* either archive. Three
consequences, and they are different from one another:

1. **Across** the published boundary, patient disjointness holds. This is the
   authors' guarantee, and it is what the external-validation claim rests on.
2. **Within** the training pool, the train/validation split must use one group
   per image. Tiles from the same slide can land on both sides, so the
   **validation** score is optimistic — the same kind of optimism LC25000 has.
3. The **test** score is unaffected by (2), because the test set is the authors'
   held-out cohort and is never touched during training.

Point 2 is a real weakness and belongs in the limitations section of the write-
up. It affects *model selection*, not the headline number. The split manifest
records `grouping_method: one-group-per-image (no patient IDs distributed)` so
the caveat travels with the artifact rather than living only in prose.

**Likely examiner question.** *"Your validation split leaks — why should I trust
anything?"* Because the number being claimed is the **test** number, measured on
a cohort of different patients that the model never saw in any form. A leaky
validation split can cause you to pick a slightly sub-optimal model; it cannot
inflate a score on data from different people.

---

## 15.5 Nothing about the model changed

The same frozen ResNet18, the same PCA to 8 components, the same MinMax scaling
to `[0, π]`, the same 8-qubit circuit. `features/nct_pipeline.py` imports
`features.extract` and `features.reduce` **unmodified**.

This is deliberate and worth being able to defend: if the representation were
retuned for the second dataset, the two results would no longer be comparable,
and the comparison is the entire point. PCA is of course re-fitted — on NCT
**training** rows only — because the principal axes of a different cohort are
different; but the *procedure* is byte-identical.

One happy accident: NCT-CRC tiles are 224×224, exactly ResNet18's native input,
so no resizing occurs. LC25000's 768×768 images are downsampled to 224. The NCT
images therefore pass through the backbone at full resolution.

---

## 15.6 The go/no-go gate

Five days were available. Spending two of them training a quantum model on a
representation that does not transfer would be a waste, so the decision was made
**before** the numbers existed, in `analysis/nct_gate.py`:

| | |
|---|---|
| **Metric** | balanced accuracy |
| **Threshold** | 0.85 |
| **Measured by** | the best of three classical baselines |
| **Evaluated on** | the 1,974-image patient-disjoint holdout |
| **PASS** | train the quantum arm |
| **STOP** | report negative transfer as the finding; do not train |

### Why classical baselines decide a quantum question

Because they establish the **ceiling of the representation**. All four arms —
logistic regression, SVM, MLP, and the quantum circuit — consume the identical 8
numbers. If 8 PCA components of an ImageNet-pretrained backbone cannot separate
TUM from NORM on a new cohort, no classifier on those 8 numbers can, quantum
included. The baselines are the cheap measurement that decides whether the
expensive one is worth taking.

### Why the threshold is pre-declared

A threshold chosen after seeing the results is not a decision rule, it is a
rationalisation. The value, the metric and the reasoning are written in the
module's source with the date, and the module records them into the decision
artifact, so the rule can be checked against what was actually applied.

### Why a STOP is a result

If the gate fails, the finding is:

> A frozen ImageNet backbone compressed to 8 principal components does not
> transfer across cohorts for this tissue classification task, despite scoring
> highly within a single cohort.

That is a genuine, publishable negative result about the method — and it is
*more* interesting than another high number, because it quantifies exactly how
much of the LC25000 performance was cohort-specific. The code reflects this: a
failing gate returns a decision record and exits 2; it does not raise.

Exit codes: `0` proceed, `2` clean stop, `1` could not be evaluated. A crash and
a negative result must not look alike to whatever runs the pipeline.

---

## 15.6a Reporting the quantum arm: ranking versus threshold

A single accuracy number on an imbalanced dataset conflates two different
things, and `analysis/nct_evaluate.py` reports them separately.

**Ranking quality — ROC-AUC.** Threshold-free. It asks: does the model score
tumour tiles higher than normal ones? This is what the circuit has learned about
the data, independent of where any decision boundary is drawn.

**Threshold placement.** Where the boundary sits on the expectation value. The
model's pre-declared rule is `<Z_0> > 0`, which is the natural choice for a
balanced problem. NCT-CRC is 62.5% TUM, so a boundary fixed at zero *could* sit
badly and make a well-ranking model look broken.

Both are reported. The calibrated threshold is chosen on the **validation**
split and applied unchanged to test — choosing it on test would be fitting the
decision rule to the data it is scored on, which is a subtle form of the leakage
this whole project is about.

### A diagnostic worth imitating

Mid-training, the quantum arm's validation accuracy sat near 0.70 against a
0.6246 majority rate. The obvious hypothesis was bad threshold placement. A
cheap probe on the epoch-2 checkpoint settled it:

| measurement | value |
|---|---|
| `<Z_0>` range | −0.653 to +0.960, mean +0.192 |
| fraction scoring above 0 | 0.6362 |
| class prior (TUM) | 0.6388 |
| **ROC-AUC** | **0.7782** |
| balanced accuracy at threshold 0 | 0.7109 |
| balanced accuracy at calibrated +0.144 | 0.7292 |

The fraction above zero matched the class prior almost exactly, so the threshold
was *already* well placed, and calibration bought only two points. The weakness
was in the **ranking** — AUC 0.78 against the classical arms' 0.98 on identical
features.

**The lesson is methodological, and it is the useful part.** The plausible
explanation was not the correct one, and one cheap threshold-free measurement
distinguished them in seconds. Had the probe not been run, the hypothesis might
have been written up as the finding. Compare `11-findings-and-bugs.md`: the
ZZ-encoding failure was diagnosed the same way, by measuring rather than
reasoning about what the circuit was doing.

**Exam point.** If asked why AUC is reported alongside accuracy: because on a
62/38 split accuracy mixes the model's discriminative ability with an arbitrary
boundary choice, and the two have different remedies. A low AUC means the model
has not learned; a low accuracy with high AUC means the boundary is misplaced
and is fixed by calibration, not by more training.

---

## 15.6b Round 1: the quantum arm fails — and why

| arm | val AUC | test AUC | 95% CI | P(AUC < 0.5) |
|---|---|---|---|---|
| round 1 (config unchanged from LC25000) | 0.7715 | **0.5039** | [0.4766, 0.5303] | 0.382 |
| round 1, class-weighted (D13) | 0.7671 | **0.4501** | [0.4242, 0.4761] | **1.000** |
| best classical (logistic regression) | 0.9789 | 0.9815 | — | — |

**What we first thought, and why it was wrong.** The class-weighted arm's ranking
was *inverted* — significantly below chance — which looked like the signature of
a periodic readout (`cos`, `sin`) whose response reverses under a covariate
shift. We wrote that up as "supported, not established". It was wrong.

**What it actually was.** The readout, `Z` on qubit 0, has a light cone of qubits
0–2 (`04` §4.5a): the circuit could only ever use PCA components 0, 1 and 2.

| on NCT-CRC | val AUC |
|---|---|
| logistic regression, all 8 components | 0.9789 |
| logistic regression, components 0–2 | 0.7307 |
| best model of the circuit's own form on components 0–2 | 0.8474 |

And the control that settled it (pre-registered, exploratory):

| on components 0–2 | val AUC | **test AUC** | P(AUC < 0.5) |
|---|---|---|---|
| **linear** model | 0.7307 | **0.4060** | 1.000 |
| circuit's function class | 0.8474 | 0.7060 | 0.000 |

A plain linear classifier on the same three components inverts *more* strongly
than the circuit did. The inversion belongs to those components on this cohort,
not to anything quantum or periodic. The largest shift the round-1 circuit could
see was 0.53 SD (component 0) — the 0.62 SD shift was on component 5, invisible
to it.

**Lesson worth saying aloud:** the plausible mechanism fitted the most striking
number and was false; one cheap control falsified it, and the real cause needed
no data at all to find.

## 15.6c Round 2: fix the readout, re-run under fixed rules

Written down before running (an OpenSpec change, `fix-readout-light-cone`): the
readout moves to qubit 7 (sees all 8 inputs, same circuit); screen readouts 0–7
as a dose-response; select ansatz/encoding reps at qubit 7 on **validation
only**; tie band 0.005, ties broken by fewest two-qubit gates; train the winner
20 epochs; evaluate on test **once**.

**Dose-response (validation AUC, 3-epoch screens):** NCT-CRC rises from 0.787 at
qubit 0 (3 inputs) to 0.950–0.953 at qubits 2–3 (5–6 inputs), then dips at full
coverage (0.906–0.923) — a larger live circuit trains less readily in three
epochs. LC25000 stays near 0.99 throughout: three inputs were already enough
there. Figure `coverage_dose_response.png`.

**Selected on both datasets independently:** RY encoding ×1, RealAmplitudes ×3,
`Z` on qubit 7 — 21 CX, 32 weights. The deeper ansatz recovered what full
coverage cost.

**The result, evaluated once:**

| NCT-CRC | round 1 | **round 2** | classical |
|---|---|---|---|
| validation AUC | 0.7715 | **0.9654** | 0.9789 |
| **test AUC** | 0.5039 | **0.9680** [0.9598, 0.9746] | 0.9815 |
| balanced accuracy, calibrated threshold | 0.4957 | **0.8774** | 0.9379 |

That is row 1 of the pre-registered table: *round 1's failure is attributable to
the readout; the circuit transfers once it can see its inputs.* It is still below
the classical arms, outside the intervals — no advantage claim.

LC25000: test AUC 0.9873, matching round 1 (0.9875), as expected.

**On hardware (`ibm_kingston`):** with all 21 CX gates in the light cone (round 1:
3 of 14), expectation values deviated from ideal 2.3× as much on LC25000 and 2 of
100 predictions disagreed (round 1: 0) — yet accuracy was unchanged (0.91 → 0.91
LC25000, 0.79 → 0.78 NCT-CRC; both differences inconclusive). Different device
and date from round 1, so not a controlled comparison. Later controls showed the
physical qubits alone can matter more than either: on one device on one day, the same circuit kept 0.859 of its signal on one chain of physical qubits and 0.435 on another (`07`).

**Disclosures to be ready to state:** both test splits were read in round 1 and by
a smoke test of the round-2 runner; selection used validation and circuit
analysis only, by rules recorded first; training at the unchanged learning rate
oscillated on NCT-CRC (validation AUC 0.899–0.965), and a lower rate was not
tried because it was not in the declared search.

## 15.7 Infrastructure note: the download

Not science, but it was the day's real obstacle and it illustrates a habit worth
having.

The training archive is 11.69 GB. A single connection to Zenodo ran at
0.68 MB/s — **4.6 hours**. The initial estimate of 15–20 minutes was wrong by an
order of magnitude, which is worth recording as a reminder that transfer
estimates should be measured rather than assumed.

Zenodo honours HTTP range requests (`Accept-Ranges: bytes`), so
`data/fetch.py` fetches eight byte ranges concurrently and concatenates them:
**5.2 MB/s, about 35 minutes.** Each range is its own part file, so an
interruption resumes per segment instead of from zero.

The important part is the last step: a segmented download has more ways to go
subtly wrong than a sequential one, so the assembled file is **MD5-checked
against the publisher's digest** before anything reads it, and assembly refuses
to run if any part is the wrong size. `CRC-VAL-HE-7K.zip` verified as
`2fd1651b4f94ebd818ebf90ad2b6ce06`.

---

## 15.8 What this adds to the write-up

With both arms, the claims available are:

1. **Internal, leakage-controlled:** the existing LC25000 result under
   group-disjoint splitting.
2. **External, cross-cohort:** the representation transfers (classical arms
   at 0.9379 balanced accuracy); the round-1 circuit did not (AUC 0.5039)
   because its readout saw 3 of 8 inputs; the corrected circuit does (AUC
   0.9680).
3. **Quantum versus classical:** matched controls on both datasets, with the
   same conclusion mechanism.
4. **Methodological:** that dataset leakage changes the apparent answer, now
   demonstrated on two datasets rather than argued about one.

Claim 2 is what a reviewer looks for and what LC25000 alone cannot support.

---

## 15.9 Commands

```bash
# everything, stopping at the gate
python -m qml_colon.nct_validation

# continue into quantum training if the gate passes
python -m qml_colon.nct_validation --train
```

Individual stages:

```bash
python -m qml_colon.data.fetch                  # resumable; safe to re-run
python scripts/nct_count_archive.py NCT-CRC-HE-100K
python -m qml_colon.data.nct_crc                # ingest + split
python -m qml_colon.features.nct_pipeline       # -> artifacts/nct/
python -m qml_colon.analysis.nct_gate           # exit 0 pass / 2 stop
```

---

## 15.10 Questions to expect

**"Why not just move to NCT-CRC entirely and drop LC25000?"**
Because the LC25000 work is the leakage contribution — showing that the standard
split inflates results on a widely used dataset. Dropping it would discard the
finding. Adding NCT-CRC answers the generalisation question without giving up
the methodological one. With five days, re-running everything on a new dataset
was also simply not feasible, and that constraint is stated rather than
disguised as a design preference.

**"Is this really external validation if you re-fit PCA on NCT data?"**
Yes. The *test* cohort is untouched: PCA is fitted on NCT **training** rows and
applied to the test rows. What is shared across the two datasets is the
procedure, not any fitted parameter. Reusing the LC25000 PCA basis would be a
different and also interesting experiment — domain transfer of the
representation itself — but it is not what is claimed here.

**"Your first quantum model failed on the external cohort. Why?"**
Its readout could only see three of its eight inputs — a light cone of qubits 0–2.
Those three components were enough on LC25000 and not on NCT-CRC; even a linear
classifier restricted to them fails there. Nothing quantum about it.

**"How do you know it wasn't brittleness of the quantum readout?"**
Because a classical linear model on the same three components inverts too (test
AUC 0.41), and because moving the readout so it sees all eight inputs — the same
circuit otherwise — takes the test AUC from 0.50 to 0.97.

**"Didn't you just tune until it worked?"**
No. The readout position was fixed by the light-cone argument, not searched; the
reps were chosen on validation data by a rule recorded before any round-2
result; each final model was evaluated on test once. We disclose that the test
splits had been seen in round 1.

**"Is the corrected circuit as good as the classical models?"**
No — test AUC 0.968 against 0.982. It transfers; it does not win.

---

**Previous:** `14-viva-questions.md` · **Next:** `16-hardware-code-and-formulas.md` · **Index:** `00-START-HERE.md`
