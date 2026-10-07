# 02 — Data Leakage and the Splitting Protocol

This is the methodological core of the project. If an examiner asks "what is
novel here beyond running a circuit", this is the answer.

## 2.1 The problem

LC25000's 10,000 colon images come from **500 original tissue tiles**, each
rotated and flipped to produce about 20 variants.

Consider the standard approach: shuffle 10,000 images and take 80% for training,
20% for testing.

A given tile has ~20 images. For *none* of them to land in the test set, all 20
must fall in the training 80%. The probability of that is roughly:

```
0.8^20 ≈ 0.0115
```

So for any one tile there is a **~98.8% chance** that at least one of its images
is in the test set while others are in training. Across 500 tiles, essentially
every tile is split across the boundary.

### Why that destroys the measurement

The model sees tile *T* rotated 15° during training. At test time it sees tile
*T* rotated −10°. These are the same tissue, same cells, same glands —
photometrically near-identical, differing by a rigid rotation.

A model that has memorised tile *T* scores a correct answer. **The test set is
no longer measuring generalisation to unseen tissue; it is partly measuring
recall of tissue already seen.** Reported accuracy is inflated, and the amount
of inflation is unknown.

This is a textbook case of **data leakage**: information from the test set
leaking into training. Here it leaks through augmentation rather than through a
preprocessing mistake.

### Evidence this affects published work

The LC25000-clean project (MICCAI 2024 DEMI workshop) quantified exactly this
and noted that many published LC25000 results report near-perfect accuracy
attributable to it. Our own classical baselines reach 96.4–97.9% under a correct
split — **lower** than much of the literature, which we treat as a feature of
the protocol rather than a weakness of the model.

## 2.2 The fix: group-disjoint splitting

The rule: **no original tissue tile may contribute images to more than one
split.** All ~20 images from one tile go entirely to train, or entirely to
validation, or entirely to test.

This is standard practice in medical imaging under names like *patient-level
splitting* or *subject-wise cross-validation*. The unit of independence is the
patient or specimen, not the image.

To apply it we need to know which tile each image came from — and filenames do
not say.

## 2.3 Recovering the prototype groups

### Primary path: a published clustering

We use the grouping published by **LC25000-clean**
(`github.com/GeorgeBatch/LC25000-clean`), which clustered the dataset to recover
source-tile identity. The file is
`kaggle/lc25000_image_groups.csv`, with columns:

```
stem, filename, label, tissue, local_cluster_label, group_id
```

`stem` matches our `ImageRecord.key` exactly, so the mapping is a direct lookup.
Group IDs are namespaced by class (`colon_aca:0`, `colon_n:12`, …) so they
cannot collide with the lung groups sharing the same integer space.

**Why an external grouping rather than our own?** A clustering published and peer
reviewed for precisely this problem is far more defensible in a write-up than one
we invent. We do not have to argue our clustering is correct.

### Fallback path

If the published file is unavailable, `cluster_groups_from_embeddings()` clusters
within each class into 250 k-means clusters over vision-model embeddings, then
validates against the same structural prior. It has not been needed.

**What we never fall back to is a random split.**

### Validation of the recovered grouping

Whatever the source, the grouping must pass structural checks before any split
is emitted:

| check | rule | outcome |
|---|---|---|
| Coverage | every image has exactly one group | **fail** if not |
| Class purity | no group spans both class labels | **fail** if not |
| Group count | between 450 and 550 (prior: 500) | **fail** if not |
| Maximum size | no group larger than 60 members | **fail** if not |
| Minimum size | groups smaller than 5 members | **warn and record** |

Measured on the real data:

| metric | value |
|---|---|
| groups (colon) | **506** (249 adenocarcinoma, 257 benign) |
| mean size | 19.76 |
| median size | 20.0 |
| min / max size | 1 / 53 |
| groups spanning both labels | 0 |
| groups with < 5 members | 9 (all in `colon_n`) |

The median of exactly 20 is a strong confirmation that the recovered grouping
matches the documented ~20-augmentations-per-tile structure.

### Why the size thresholds are asymmetric

This is a subtle point worth understanding for a defence.

- **Over-merging** (two real tiles placed in one group) keeps correlated images
  on the *same* side of the split. It costs a little statistical efficiency but
  **never leaks**. It is the safe direction.
- **Over-splitting** (one real tile divided into two groups) places correlated
  images on *different* sides. This is the error that **does** leak.

So the hard failure (max size 60) guards the harmless direction, while the
warning (min size 5) flags the harmful one for audit.

The ceiling was originally specified as 40 and was **raised to 60 after
measurement**: three real groups exceed 40 (140 images, 1.4% of the data), and a
ceiling of 40 would have rejected a sound, peer-reviewed grouping. The threshold
was wrong, not the data. This is recorded in design D1.

## 2.4 The split itself

**Ratio:** 70 / 15 / 15 by *group*, stratified by class.

Stratifying means each class's group pool is split independently, so class
balance holds by construction rather than by luck.

**Determinism:** group IDs are sorted before shuffling, and the shuffle is seeded
(`seed = 20260816`). Two runs with the same seed produce byte-identical split
manifests — there is a test asserting exactly that.

### Measured result

| split | groups | images | adenocarcinoma | benign | % aca |
|---|---|---|---|---|---|
| train | 354 | 7,116 | 3,500 | 3,616 | 49.18% |
| validation | 75 | 1,410 | 742 | 668 | 52.62% |
| test | 77 | 1,474 | 758 | 716 | 51.42% |

All within 2.62 percentage points of 50/50, inside the 5-point tolerance.

Note the counts are not exactly 70/15/15 of 10,000, because groups vary in size
(1 to 53 members). We split *groups* evenly; image counts follow.

### Validation applied to every split

```
- no group appears in two splits          (pairwise intersection empty)
- no image assigned twice
- the union covers the working set exactly
- each split's class ratio within 5 points of the overall ratio
- no split is empty
```

## 2.5 Freezing the split

Once written, the split manifest is **immutable**.

- Re-running with the **same seed** is idempotent: identical content, no error.
- Re-running with a **different seed** raises and exits 1, leaving the original
  file untouched.

Verified behaviour:

```
$ python -m qml_colon.data.pipeline --seed 999
FAILED: refusing to overwrite the frozen split manifest at
  C:\project\artifacts\data\split.json with different content. ...
$ exit code 1
```

**Why this matters:** without it, "which split did this result come from?"
becomes unanswerable. A silently re-rolled split is one of the easiest ways to
accidentally fabricate an improvement.

### The staleness guard

The split manifest records a `working_set_hash` — a hash of every
(key, label, group) triple. Downstream stages call `require_split()`, which
recomputes that hash and **refuses to run** if it differs:

```
SplitError: stale split manifest at artifacts/data/split.json: it was built for
working set 84f335bd6f3e... but the current working set is <other>....
Refusing to run.
```

So if the dataset or the grouping changes, every downstream stage halts instead
of quietly mixing artifacts from two different runs.

## 2.6 The consequence that propagates everywhere

**The effective number of independent samples is ~506, not 10,000.**

This single fact determines the statistics in `08-statistics.md`: confidence
intervals resample **groups**, not images. With 1,474 test images but only 77
test groups, honest intervals are roughly √20 ≈ 4.5× wider than a naive
per-image bootstrap would give.

Those wide intervals are why all three hardware arm comparisons come out
**inconclusive**. That is the correct answer, not a disappointing one.

---

**Key files:** `src/qml_colon/data/ingest.py`, `grouping.py`, `splitting.py`,
`pipeline.py`
**Design decisions:** D1 (grouping), D7 (group-level statistics), D8 (split ratio)

**Next:** `03-classical-feature-pipeline.md`
