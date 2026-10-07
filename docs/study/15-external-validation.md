# 15 — External Validation on NCT-CRC

Why a second dataset was added, what it proves that LC25000 cannot, and how the
go/no-go gate works.

**Status:** the Day-1 gate has run and **passed** — best classical balanced
accuracy **0.9379** on the patient-disjoint holdout, CI [0.9258, 0.9488]. The
representation transfers across cohorts. Full numbers in `09-results.md` §9.15
and `docs/logs.md` §10. **The quantum arm does not transfer** — see §15.6b.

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

## 15.6b The quantum result

Two quantum arms were trained on NCT-CRC and scored once on the sealed holdout.

| arm | val AUC | **test AUC** | 95% CI | P(AUC < 0.5) |
|---|---|---|---|---|
| pre-declared (config unchanged from LC25000) | 0.7715 | **0.5039** | [0.4766, 0.5303] | 0.382 |
| class-weighted (D13, declared in advance) | 0.7671 | **0.4501** | [0.4242, 0.4761] | **1.000** |
| best classical (logistic regression) | 0.9789 | 0.9815 | — | — |

**Both quantum arms fail.** The classical arms, on the same rows and the same 8
features, lose essentially nothing.

### Two different kinds of failure

This is the subtle part, and the part most worth understanding.

- The **pre-declared** arm's interval *straddles* 0.50. It has learned nothing
  that survives the change of cohort. That is what an under-fitted model looks
  like.
- The **class-weighted** arm's interval lies *entirely below* 0.50 — all 2,000
  bootstrap replicates ranked below chance — while it scores 0.7671 on
  validation. It has learned something, and on the new cohort that something
  points the **wrong way**.

An under-fitted model drifts *to* 0.50. It does not flip consistently. A flip
is what you would expect from a **periodic** response: the circuit's output is
built from `cos(x_i)` and `sin(x_i)`, features live in `[0, π]`, and a shift
that carries samples past a turning point reverses the direction of the
response. A linear decision function has no turning points and cannot do this.

### Why validation gave no warning

On NCT-CRC the validation split comes from the same archive as training. Its
largest per-component shift from training is **0.033 SD**; the external test
cohort's is **0.62 SD** — about 19 times larger. Validation measured the model
on the distribution it was trained on, which is exactly the distribution it
works on.

### What was excluded, and how

| explanation | why not |
|---|---|
| validation leakage | classical arms share the identical split and lose −0.003 to +0.012 AUC |
| features do not transfer | classical arms reach 0.976–0.982 test AUC on the same 8 components |
| too few parameters | the same 24-parameter circuit reaches 0.9926 validation AUC on LC25000 |
| a misplaced threshold | AUC is threshold-free, and a validation-calibrated threshold changed balanced accuracy by under 0.01 |

### What the class weighting did

It worked exactly as derived. Validation mean `⟨Z₀⟩` moved from **+0.192**
(pulled toward the majority class) to **−0.018** (centred on the threshold).
It fixed the bias it was designed to fix — and transfer got *worse*. Both facts
are reported.

### How strong the conclusion is

**Supported, not established.** The pre-declared decision table (logs §12.6)
required a *well-fitted* external circuit — validation AUC near 0.95 — to call
brittleness proven. Neither arm got there. One arm inverts significantly and one
sits at chance: suggestive, and more consistent with a sign-flipping readout
than with simple under-fitting, but two runs of one circuit on one cohort.

### A disclosure that belongs with this result

The test split was opened **for diagnosis** at an interim checkpoint of the first
arm, before that run finished — a departure from the LC25000 discipline of
reading test once. The weighted arm's configuration had already been specified,
implemented and recorded before any test number existed, and nothing was tuned
afterwards. This is stated in the manuscript and in `docs/logs.md` §12.1, and
you should state it too if asked about the order of events.

---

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
   at 0.9379 balanced accuracy) and the quantum circuit does not (AUC 0.5039 and
   0.4501).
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

**"So the quantum model failed — is the project a failure?"**
No. A study on LC25000 alone would have reported 0.98 and let the reader assume
it generalises. The external cohort shows it does not, and shows that the
classical controls do. Exposing that is the purpose of external validation, and
it is a stronger result than a second high number would have been.

**"Couldn't it just be undertrained?"**
Partly, and we say so: the external circuit reached 0.77 validation AUC against
0.99 on LC25000. But an undertrained model lands *at* chance. The class-weighted
arm landed significantly *below* it while scoring 0.77 on validation — its
ranking reversed. That asymmetry is information about the mechanism, not noise.

**"Did you look at the test set before you were finished?"**
Yes, once, to diagnose the first arm at an interim checkpoint. The second arm
was already specified and recorded before that, and nothing was changed
afterwards. The disclosure is in the manuscript.

**"What would settle the mechanism?"**
A circuit trained to a strong fit on the external training distribution —
validation AUC near 0.95 — that still fails on the external cohort. Neither of
our arms reached that fit within the training budget available.

---

**Previous:** `14-viva-questions.md` · **Index:** `00-START-HERE.md`
