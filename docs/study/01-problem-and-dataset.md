# 01 — The Problem and the Dataset

## 1.1 The classification task

Binary classification of colon tissue histopathology images:

| class | label code | meaning |
|---|---|---|
| `colon_benign` | 0 | healthy colon tissue |
| `colon_adenocarcinoma` | 1 | colon cancer |

Histopathology is the microscopic examination of stained tissue sections. A
pathologist looks at tissue structure — gland shape, nuclear size, cell
arrangement — to decide whether it is cancerous. Adenocarcinoma disrupts the
regular glandular architecture of healthy colon tissue, which is what makes the
two classes visually distinguishable.

This is a well-posed, balanced, two-class problem, which is why it suits an
early quantum machine learning experiment: the question is whether the pipeline
*runs faithfully*, not whether the task is hard.

## 1.2 LC25000

**Source:** Borkowski et al. (2019), *Lung and Colon Cancer Histopathological
Image Dataset (LC25000)*, arXiv:1912.12142.

The full dataset has 25,000 images across five classes:

| class | images |
|---|---|
| colon adenocarcinoma | 5,000 |
| colon benign tissue | 5,000 |
| lung adenocarcinoma | 5,000 |
| lung benign tissue | 5,000 |
| lung squamous cell carcinoma | 5,000 |

**We use only the two colon classes: 10,000 images.** The lung classes are
excluded in code, and ingestion fails loudly if a lung image reaches the working
set.

**Image format:** 768 × 768 pixels, RGB, JPEG. Verified directly on the
downloaded files.

## 1.3 The critical fact about how LC25000 was made

This single fact drives most of the project's methodology.

The 25,000 images were **not** 25,000 independent tissue samples. They were
generated from **1,250 original images** (250 per class) using the `Augmentor`
Python package, applying:

- left and right rotations up to ±25°, probability 1.0
- horizontal flips, probability 0.5
- vertical flips, probability 0.5

For the colon subset specifically: **500 original tissue tiles → 10,000 images**,
so roughly **20 near-duplicate images per original tile**.

Why this matters is the subject of `02-data-leakage-and-splitting.md`. In short:
twenty rotations of one tissue tile are not twenty independent observations, and
treating them as such inflates both accuracy and confidence.

## 1.4 How the data reaches the project

Downloaded via `kagglehub` from the mirror `javaidahmadwani/lc25000`
(1.76 GB, no authentication required):

```python
import kagglehub
path = kagglehub.dataset_download("javaidahmadwani/lc25000")
```

It lands in the local cache, resolved by
`src/qml_colon/data/ingest.py::default_dataset_path()`, which also honours an
`LC25000_PATH` environment variable override.

### A trap in the distributed copy

The Kaggle mirror ships the images **already partitioned**:

```
lung_colon_image_set/
├── Test Set/                      (500 images per class)
│   ├── colon_aca/  colon_n/  lung_aca/  lung_n/  lung_scc/
└── Train and Validation Set/      (4,500 images per class)
    ├── colon_aca/  colon_n/  lung_aca/  lung_n/  lung_scc/
```

**That partition is a random split of augmented images — exactly the leaky split
this project exists to avoid.** Using it would place rotations of the same
tissue tile on both sides.

Our loader therefore **pools both directories** and discards the vendor split
entirely. Measured: 9,000 images from "Train and Validation Set" plus 1,000 from
"Test Set" = 10,000 colon images, which are then re-split by our own protocol.

This is implemented in `find_image_root()`, which deliberately returns the
*common ancestor* of all class directories rather than the first directory that
happens to contain them. An earlier version returned the first match and silently
loaded only 500 images per class; the count guard caught it.

## 1.5 Filenames carry no grouping information

Files are named `colonca1.jpeg` … `colonca5000.jpeg` and `colonn1.jpeg` …
`colonn5000.jpeg`. Indices are contiguous 1–5000 with no gaps.

**There is nothing in the filename indicating which original tile an image came
from.** This is why the prototype grouping has to be recovered from an external
source (see `02`), and why "just split on filename ranges" was rejected: it
assumes `Augmentor` emitted contiguous blocks per prototype, which is unverified
and silently wrong if false.

## 1.6 Ingestion guarantees

`src/qml_colon/data/ingest.py` enforces:

1. **Only colon classes.** Lung directories are excluded; a lung image reaching
   the working set raises.
2. **Exactly 5,000 per class.** Fewer raises an error naming the class and the
   observed count, and writes no partial artifacts.
3. **Unique keys.** The filename stem (e.g. `colonca1`) is the identifier used by
   every downstream stage; a duplicate raises.
4. **Deterministic ordering.** Records are sorted by key, so the working set does
   not depend on filesystem traversal order.

Each image becomes an `ImageRecord`:

```python
@dataclass(frozen=True, order=True)
class ImageRecord:
    key: str          # "colonca1"      - stable identifier
    path: Path        # on-disk location
    label: str        # "colon_adenocarcinoma"
    label_code: int   # 1
    class_dir: str    # "colon_aca"
```

## 1.7 Why this dataset for a quantum experiment

Honest answer: because it is a **real, recognisable medical task that is small
enough to be tractable**, not because quantum computing is expected to help with
it.

The quantum circuit has 8 qubits and sees only 8 numbers per image. Any dataset
reducible to 8 informative features would serve. LC25000 was chosen because it
is public, balanced, widely used (so results are comparable), and medically
meaningful — and, as it turned out, because its augmentation structure makes it
an excellent vehicle for a methodological point about evaluation protocols.

A fair criticism to anticipate: the task is **too easy**. Classical baselines
reach 96–98% on 8 PCA components. That ceiling is why the project's contribution
is hardware fidelity and protocol, not accuracy.

---

**Next:** `02-data-leakage-and-splitting.md` — why a random split destroys this
dataset's validity, and what we do instead.
