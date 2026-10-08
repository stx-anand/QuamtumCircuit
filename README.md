# Hybrid Classical–Quantum Classifier for Colon Histopathology

A ResNet18 → PCA → 8-qubit circuit classifier for colon tissue images, trained
in simulation, executed on IBM Quantum hardware, and tested on a second,
patient-disjoint cohort. The project's main finding is about the circuit itself:
its original readout could see only 3 of its 8 inputs, which passed every
internal check and failed on new patients. Fixing it under pre-declared rules
made the circuit transfer.

> **Status:** final-year project; manuscript in draft (`manuscript/manuscript.md`).
> Every number in the manuscript is traced to a recorded output by
> `python -m qml_colon.reproduce --validate`.

## Pipeline

```
H&E image ─► ResNet18 (ImageNet, frozen) ─► 512 features ─► PCA (8) ─► MinMax to [0, π]
          ─► RY angle encoding on 8 qubits ─► RealAmplitudes (linear CX ladder)
          ─► ⟨Z⟩ on one qubit ─► sign = class
```

PCA and scaling are fitted on training rows only. LC25000 is split by
**prototype group** (its images are augmentations of a smaller set of source
tiles), so no tile is on both sides of a split.

## Results

Test ROC-AUC, 95% bootstrap intervals (group-level on LC25000, image-level on
NCT-CRC):

| | LC25000 (internal, 1,474 test images) | NCT-CRC (external patients, 1,974 test images) |
|---|---|---|
| Quantum, round 1 — `Z` on qubit 0 | 0.9875 | **0.5039** [0.4766, 0.5303] — chance |
| Quantum, round 2 — `Z` on qubit 7 | 0.9873 [0.9719, 0.9972] | **0.9680** [0.9598, 0.9746] |
| Best classical (logistic regression, same 8 features) | 0.9957 | 0.9815 |

On NCT-CRC, round 2 reaches balanced accuracy 0.8774 at a validation-calibrated
threshold, against 0.9379 for the best classical model. **The circuit transfers;
it does not beat the classical models.**

### Why round 1 failed: the readout light cone

Measuring `Z` on qubit 0 after a linear CX ladder means only qubits 0–2 can
influence the answer: 3 of 8 inputs, 6 of 24 weights, 3 of 14 CX gates. Those
three PCA components were enough on LC25000 and not on NCT-CRC. A plain *linear*
classifier on the same three components also fails there (test AUC 0.4060), so
the failure was structural, not quantum. Moving the readout to qubit 7 lets all
8 inputs reach it with the same circuit.

Round 2 was run under rules recorded before any result (OpenSpec change
`openspec/changes/fix-readout-light-cone/`): readouts 0–7 screened as a
dose-response, circuit depth selected on **validation** only, each final model
evaluated on test once. Both datasets independently selected RY encoding ×1,
RealAmplitudes ×3, readout on qubit 7 (21 CX, 32 weights).

### On IBM hardware

`ibm_kingston`, 4,096 shots, 100 frozen test samples per dataset:

| | round 1, LC25000 | round 2, LC25000 | round 2, NCT-CRC |
|---|---|---|---|
| CX gates in the readout's light cone | 3 of 14 | 21 of 21 | 21 of 21 |
| mean \|hardware − ideal\| | 0.0282 | 0.0644 | 0.0414 |
| accuracy, ideal → hardware | 0.98 → 0.98 | 0.91 → 0.91 | 0.79 → 0.78 |

More gates in the light cone let more noise into the expectation values without
changing the decisions. Round 1 ran on a different device two months earlier,
so the comparison across rounds is not controlled.

**Physical qubits matter more than mitigation.** The transpiler picks physical
qubits from each day's calibration. On the same device on the same day, one chain
kept 0.859 of the ideal signal and another 0.435. Error mitigation, compared on the
same qubits, lowered the deviation by 11% (LC25000) and 7% (NCT-CRC), with no
detectable change in accuracy. Each comparison was declared before it ran. See
`manuscript/figures/hardware_qubits.png`.

### Disclosures

- Both test splits were read in round 1, before the readout defect was found.
  Round-2 selection used validation data and circuit analysis only.
- Training oscillated on NCT-CRC (validation AUC 0.899–0.965 across epochs). A
  lower learning rate was not tried; it was not in the declared search.
- Hardware runs used four IBM accounts: the primary and three teammates' own.
  Each allowance is accounted separately, and every run records its account.
- Two hardware controls are exploratory: they were declared before they ran, but
  were not in the original plan.
- On poorer qubits and at the pre-declared zero threshold, hardware accuracy can
  exceed the simulator's through an output shift. It is not reported as an
  improvement (manuscript section 3.3b).

## Repository layout

```
src/qml_colon/
  data/          LC25000 ingestion, prototype-group split, NCT-CRC download and split
  features/      ResNet18 extraction, PCA, scaling
  quantum/       circuit construction, light-cone coverage analysis, weights provenance
  training/      training loop, depth sweep, pipeline
  hardware/      IBM backends, cost ledger and budget gate, campaigns (dry run by default)
  analysis/      metrics, group bootstrap, baselines, hardware analysis, figures
  manifest/      content-hashed provenance for every artifact
  round2.py      the pre-registered round-2 runner
  reproduce.py   one-command reproducibility check
tests/           537 tests (17 need the data, the network or IBM credentials)
manuscript/      manuscript, 15 figures (incl. circuit diagram and light cone), figure guide, tables;
                 figure-gallery.html shows every figure with its caption (open in a browser)
docs/study/      study guide, 00-START-HERE.md first
docs/logs.md     full project log, including errors and corrections
openspec/        design decisions and pre-registration, as OpenSpec changes
```

## Setup

Python 3.12 (3.11 or later; CI uses 3.12). Versions are pinned exactly.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
python check.py            # secret scan, lint, pinned versions, tests
```

### Data (not in the repository)

- **LC25000** (1.76 GB): `pip install kagglehub`, then
  `python -c "import kagglehub; kagglehub.dataset_download('javaidahmadwani/lc25000')"`.
  It is found in the kagglehub cache, or set `LC25000_PATH`.
- **NCT-CRC-HE-100K / CRC-VAL-HE-7K** (Zenodo, about 12.5 GB):
  `python -m qml_colon.nct_validation` downloads (resumable, MD5-checked),
  extracts features and runs the classical gate.

### IBM Quantum credentials (hardware only)

Set `QISKIT_IBM_TOKEN` and `QISKIT_IBM_INSTANCE`, or copy the values into a
gitignored `credentials.local.toml` (see `.env.example` and
`src/qml_colon/credentials.py`). Never commit them; `python -m
qml_colon.secretscan` fails the build if one is tracked.

## Reproducing

```bash
# LC25000: data, features, classical controls
python -m qml_colon.data.pipeline
python -m qml_colon.features.pipeline
python -m qml_colon.analysis.baselines

# NCT-CRC: download, features, classical gate
python -m qml_colon.nct_validation

# Round 2 (pre-registered): rules, then each dataset; resumable
python -m qml_colon.round2 rules
python -m qml_colon.round2 run --dataset lc25000
python -m qml_colon.round2 run --dataset nct-crc
python -m qml_colon.round2 control-b

# Hardware: a dry run unless --submit, which spends metered QPU time
python -m qml_colon.hardware.round2_campaign --priority
python -m qml_colon.analysis.round2_hardware

# Figures, then the full reproducibility check
python -m qml_colon.analysis.transfer_analysis
python -m qml_colon.analysis.figures
python -m qml_colon.reproduce --validate
```

Outputs land in `artifacts/` (not versioned) with provenance in
`artifacts/manifest/manifest.json`. The round-1 pipeline and every other stage are
listed in `docs/study/12-code-map.md` §12.5.
