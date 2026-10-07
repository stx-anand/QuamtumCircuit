# 08 — Statistics and Evaluation

Why the error bars are wide, why every hardware comparison came out
"inconclusive", and why that is the correct answer rather than a disappointing
one.

## 8.1 The central statistical problem

The dataset has 10,000 images but only ~506 independent tissue tiles. The
hardware subset has 100 images but only **56** prototype groups.

**Twenty rotations of one tissue tile are not twenty independent observations.**
They are one observation, measured twenty times with a rigid transformation
applied.

Treating correlated samples as independent inflates apparent sample size, which
shrinks confidence intervals and manufactures statistical significance.

### The magnitude of the error

For clustered data with cluster size *m* and high within-cluster correlation, the
effective sample size is roughly `n/m` rather than `n`. Since standard error
scales as `1/√n`, intervals computed per-image are too narrow by about

```
√m = √20 ≈ 4.5×
```

So a per-image bootstrap on our test split would report intervals roughly
**4.5× narrower than honest**.

## 8.2 The fix — bootstrap over groups

A bootstrap estimates uncertainty by resampling the data with replacement many
times and observing how the statistic varies. **The unit you resample defines
what you treat as independent.**

```python
unique = np.unique(groups)
rows_by_group = {g: np.flatnonzero(groups == g) for g in unique}

for _ in range(n_boot):
    drawn = rng.choice(unique, size=len(unique), replace=True)   # resample GROUPS
    rows = np.concatenate([rows_by_group[g] for g in drawn])     # take all their images
    ...compute the metric on `rows`...
```

Each replicate draws `n_groups` **groups** with replacement and pools every image
belonging to them. Correlated augmentations therefore move **together as a unit**
— which is the whole point.

Confidence intervals are percentile-based: the 2.5th and 97.5th percentiles of
the bootstrap distribution give a 95% interval.

### A test enforces this

The test suite constructs synthetic data where whole groups are right or wrong
together, then asserts the **group** interval is more than **twice** as wide as a
per-image interval on the same data. If someone later "optimised" the bootstrap
to resample images, that test fails.

## 8.3 Paired comparison between arms

Comparing two arms on the same samples requires a **paired** test. Both arms are
resampled through the **same group draw**:

```python
correct_a = (values_a > threshold) == labels
correct_b = (values_b > threshold) == labels
observed  = correct_b.mean() - correct_a.mean()

for i in range(n_boot):
    drawn = rng.choice(unique, size=len(unique), replace=True)
    rows = np.concatenate([rows_by_group[g] for g in drawn])
    differences[i] = correct_b[rows].mean() - correct_a[rows].mean()
```

The question asked is "does arm B beat arm A **on the same tissue**", not "do two
independent samples differ". Pairing removes the variance shared by both arms and
is strictly more powerful than comparing them separately.

A two-sided bootstrap p-value counts how often the resampled difference lands on
the opposite side of zero from the observed difference:

```python
tail = (differences <= 0).mean() if observed >= 0 else (differences >= 0).mean()
p_value = min(1.0, 2.0 * tail)
```

## 8.4 The verdict rule

```python
conclusive = p_value < plan.significance_threshold and not (low <= 0.0 <= high)
```

A difference is **conclusive** only if both:

1. the p-value is below the pre-declared threshold (0.05), **and**
2. the confidence interval does **not** span zero

Otherwise the result is reported as **INCONCLUSIVE**, with explicit wording:

> INCONCLUSIVE: the −0.0100 difference between mitigated and unmitigated is not
> distinguishable from zero (95% CI [−0.0326, 0.0000] spans 0, p=0.7275, 56
> prototype groups). Reported as inconclusive, not as an improvement or a
> regression.

The pre-declared analysis plan commits to this in advance, and the code applies
it automatically rather than leaving it to judgement after seeing the numbers.

## 8.5 The measured results

### Accuracy with group-level intervals (100 samples, 56 groups)

| arm | accuracy | 95% CI | balanced acc | F1 | AUC |
|---|---|---|---|---|---|
| ideal | 0.9800 | [0.9485, 1.0000] | 0.9800 | 0.9804 | 0.9868 |
| unmitigated | 0.9800 | [0.9485, 1.0000] | 0.9800 | 0.9804 | 0.9856 |
| mitigated | 0.9700 | [0.9333, 1.0000] | 0.9700 | 0.9703 | 0.9840 |

### Paired comparisons — all inconclusive

| comparison | difference | 95% CI | p | verdict |
|---|---|---|---|---|
| unmitigated vs ideal | +0.0000 | [0.0000, 0.0000] | 1.0000 | inconclusive |
| mitigated vs ideal | −0.0100 | [−0.0326, 0.0000] | 0.7275 | inconclusive |
| mitigated vs unmitigated | −0.0100 | [−0.0326, 0.0000] | 0.7275 | inconclusive |

Every interval spans zero. We report **no difference in any direction**.

### What would have happened with a naive analysis

The mitigated arm differs from the unmitigated arm by **one sample out of 100**.
With per-image bootstrapping, intervals roughly 4.5× narrower could plausibly
have excluded zero — and the paper would have reported a "statistically
significant 1% regression from error mitigation" on the basis of a single
flipped image.

**That is the headline argument for the group-level method.**

## 8.6 Classical baselines

Three control arms on the **identical** 8 features and **identical** group split,
evaluated on the full 1,474-image test split (77 groups):

| arm | accuracy | 95% CI | balanced acc | F1 | AUC |
|---|---|---|---|---|---|
| logistic regression | 0.9640 | [0.9361, 0.9866] | 0.9636 | 0.9655 | 0.9957 |
| **SVM (RBF)** | **0.9790** | [0.9575, 0.9946] | 0.9785 | 0.9798 | 0.9956 |
| MLP (32, 16) | 0.9654 | [0.9399, 0.9866] | 0.9648 | 0.9670 | 0.9947 |

### Why baselines exist at all

Without matched controls the quantum result has nothing to be measured against.
The evaluation spec requires them in every comparison table **including when they
win**, which on this dataset was the expected outcome.

### Input identity is asserted, not assumed

```python
if recorded.sha256 != observed:
    raise BaselineError("feature artifact hash mismatch: ... The baselines would
                         be trained on different inputs from the quantum model.")
```

Baselines refuse to run unless the feature artifact hash and split hash match
what the quantum model used. A plumbing mismatch cannot masquerade as a
modelling result.

### Interpretation

Even a **linear** classifier reaches 0.9640, which establishes that the 8 PCA
components carry ample separable signal — the dimensionality reduction is not the
bottleneck. This was checked **before** committing to a long quantum training run.

## 8.7 Metrics reported, and why

| metric | why it is included |
|---|---|
| accuracy | the primary pre-declared metric |
| balanced accuracy | guards against a class-imbalance artifact |
| precision / recall | asymmetric costs matter in a medical setting |
| F1 | harmonic mean of the two |
| ROC-AUC | threshold-free; separates ranking quality from threshold choice |
| confusion matrix | the raw counts behind everything above |
| sample count + group count | the honest denominators |

Metrics computed over fewer than 100 samples are flagged with an explicit
small-sample marker.

**AUC is particularly useful here**: it measures how well the model *ranks*
samples independently of where the threshold sits, so a result that looks
threshold-sensitive can be distinguished from one that is genuinely weak.

## 8.8 Why "inconclusive" is the right answer

An examiner may read three inconclusive results as a weak outcome. The defence:

1. **The intervals are honest.** The narrow version would be wrong, and would
   have produced a false positive from one flipped sample.
2. **The width is a true statement about the evidence.** 100 augmented images
   from 56 tissue tiles simply do not contain enough independent information to
   resolve a 1% difference.
3. **It could only be narrowed with more independent tissue**, not more
   augmentations — a dataset limitation, not an analysis choice.
4. **The pre-declared plan committed to this verdict in advance**, so it is not a
   post-hoc retreat from a disappointing number.

The positive result stands on its own and does not need significance: the
unmitigated hardware arm **agreed with the simulator on every single sample**.
That is a descriptive fact, not a statistical inference.

---

**Key files:** `src/qml_colon/analysis/metrics.py`, `hardware_analysis.py`,
`baselines.py`
**Design decision:** D7 (group-level statistics)
**Figure:** `figures/accuracy_intervals.png`

**Next:** `09-results.md`
