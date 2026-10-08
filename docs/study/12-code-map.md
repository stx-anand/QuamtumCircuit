# 12 — Code Map

12,082 lines of implementation across 51 modules, 5,675 lines of tests across 27
files. Every stage runs as `python -m qml_colon.<module>`.

## 12.1 Directory layout

```
C:\project\
├── src/qml_colon/
│   ├── data/            ingestion, grouping, splitting
│   ├── features/        ResNet18, PCA, scaling
│   ├── quantum/         circuit construction, transpilation
│   ├── training/        training loop, benchmarking, tuning
│   ├── hardware/        IBM Quantum execution
│   ├── analysis/        metrics, baselines, figures
│   ├── manifest/        provenance store
│   ├── credentials.py   credential loading and redaction
│   ├── secretscan.py    committed-secret scanner
│   ├── versioncheck.py  pinned-dependency check
│   └── reproduce.py     regeneration and validation gate
├── tests/               13 test files, 282 tests
├── artifacts/           gitignored; all recorded outputs
├── manuscript/          paper, figures, tables, this study guide's sibling
├── docs/                logs.md, cuda-setup.md, study/
└── check.py             lint + scan + versions + tests
```

## 12.2 The pipeline in execution order

```
data.pipeline  →  features.pipeline  →  training.tuning  →  training.pipeline
      ↓                   ↓                    ↓                    ↓
 split.json      quantum_features.npy    reps_sweep.json   quantum_weights.npy

→ analysis.baselines → analysis.shot_noise → hardware.campaign
→ analysis.hardware_analysis → analysis.figures → reproduce --all
```

## 12.3 Module reference

### `data/` — the leakage-safe foundation

| file | lines | responsibility |
|---|---|---|
| `ingest.py` | 194 | Load the colon subset. Pools the vendor Test/Train directories. Fails on a short class. Emits `ImageRecord`s sorted by key. |
| `grouping.py` | 286 | Recover prototype groups from the published clustering; validate against the structural prior; embedding-clustering fallback. |
| `splitting.py` | 274 | Group-disjoint, class-stratified, seeded split. Immutable manifest. `require_split()` refuses a stale one. |
| `pipeline.py` | 133 | Stage runner: ingest → group → freeze split → record provenance. |

**Key functions:** `ingest()`, `find_image_root()`, `load_published_grouping()`,
`validate_grouping()`, `build_split()`, `validate_split()`, `require_split()`

### `features/` — classical compression

| file | lines | responsibility |
|---|---|---|
| `extract.py` | 168 | Frozen ResNet18 with head replaced by Identity; CUDA with recorded CPU fallback; platform-aware worker default. |
| `reduce.py` | 155 | PCA to 8 components and MinMax to `[0, π]`, both fitted on training rows only. Clip counts and overshoot magnitudes. |
| `pipeline.py` | 164 | Stage runner. Verifies the split hash **before** spending GPU time. |

**Key functions:** `build_backbone()`, `extract_embedding_matrix()`,
`resolve_device()`, `reduce_and_scale()`

### `quantum/` — the circuit

| file | lines | responsibility |
|---|---|---|
| `model.py` | 304 | `angle_feature_map()`, `build_model()`, `build_qnn()`, `single_qubit_z()`, `predict_labels()`. All circuit configuration lives here. |
| `transpile.py` | 310 | Conventional and AI transpilation arms; backend validity checking; graceful degradation when the AI service is unavailable. `initial_layout` pins physical qubits. |

**This is the file to read first.** `ModelConfig` is the single source of truth
for circuit structure, and `describe()` produces the manifest record.

### `training/` — the optimisation loop

| file | lines | responsibility |
|---|---|---|
| `loop.py` | 471 | `train()`: TorchConnector binding, epoch subsampling, checkpointing with RNG state, budget projection and guard, best-validation selection. |
| `data.py` | 124 | `TrainingData` with the **sealed test split** — `access("test")` raises. Access log enables the zero-reads assertion. |
| `benchmark.py` | 351 | Simulator throughput measurement; the GPU benchmark gate keyed by circuit signature; platform reporting. |
| `tuning.py` | 166 | The reps sweep, recording every configuration rather than only the winner. |
| `pipeline.py` | 253 | Full training run; adopts the sweep's choice and refuses a sweep run under a different encoding. |

### `hardware/` — IBM Quantum

| file | lines | responsibility |
|---|---|---|
| `backends.py` | 260 | Least-busy device resolution; pinned-name validation; the `NoInstanceError` distinction between a bad key and a missing service instance. |
| `subset.py` | 199 | The frozen 100-sample evaluation subset; class balance; group-leak validation; refuses alteration. |
| `cost.py` | 216 | `CostEstimate`, `CostLedger`; the ceiling check that withholds a breaching submission. Calibrated constants with a 1.3 safety factor, applied once (stage 2; stage 1 applied it twice to mitigated arms). |
| `execution.py` | 368 | PUB construction with parameter broadcasting; matched resilience arms; calibration capture; job records; `mitigation_lift()` refuses unpaired arms. |
| `plan.py` | 114 | The pre-declared analysis plan; cannot be re-declared; `require_predates()` enforces ordering. |
| `campaign.py` | 245 | The driver. **Dry run by default**; `--submit` required to spend QPU time. |

### `analysis/` — evaluation

| file | lines | responsibility |
|---|---|---|
| `metrics.py` | 239 | The full metric set; `group_bootstrap()` — the D7 implementation; small-sample flagging; results table rendering. |
| `baselines.py` | 223 | Three classical control arms; `assert_matching_inputs()` refuses mismatched feature or split hashes. |
| `shot_noise.py` | 290 | The shot-noise bridge; margin analysis; exits non-zero when the margin fails. |
| `hardware_analysis.py` | 388 | `paired_group_test()`; per-sample ideal/unmitigated/mitigated table; conclusive-versus-inconclusive verdicts; transpilation reporting. |
| `figures.py` | 705 | All fifteen figures and three tables, built from recorded artifacts only (seven of them via `figures_round2.py`). |

### Infrastructure

| file | lines | responsibility |
|---|---|---|
| `manifest/store.py` | 349 | Content hashing, provenance links, atomic writes, two-way verification, credential redaction on save. |
| `reproduce.py` | 381 | One command: regenerate, validate provenance both ways, trace claims, check the environment. Exits non-zero on any failure. |
| `credentials.py` | 213 | Environment or gitignored TOML; named profiles for a team member's own account (unknown profile fails); module-level secret registry covering every token in the file; longest-first redaction. |
| `secretscan.py` | 186 | Scans tracked files for committed credentials; `# pragma: allowlist secret` opt-out. |
| `versioncheck.py` | 257 | Installed versions against the pins; accepts PEP 440 local build tags like `+cu130`. |

## 12.4 Test files

| file | lines | covers |
|---|---|---|
| `test_data_pipeline.py` | 447 | Ingestion, grouping validation, splitting, immutability, provenance |
| `test_quantum_model.py` | 447 | Circuit construction, observable, gradients vs finite differences, the phase-state proof |
| `test_hardware.py` | 367 | Subset freezing, cost ledger, plan ordering, arm pairing |
| `test_training.py` | 283 | Torch binding, determinism, checkpoint/resume, budget guard, test-split seal |
| `test_analysis.py` | 248 | Metric set, group bootstrap width, baseline hash assertions |
| `test_reproduce.py` | 230 | Regeneration, manifest validation both ways, claim traceability |
| `test_credentials_and_scan.py` | 282 | Redaction, scanner detection against planted secrets, credential profiles |
| `test_features.py` | 225 | `[0, π]` containment, fit isolation, clipping |
| `test_transpile.py` | 219 | Both arms, backend validity, semantics preservation |
| `test_shot_noise.py` | 193 | Shot/precision relationship, margin analysis, weight/model agreement |
| `test_hardware_analysis.py` | 185 | Paired test, verdict labelling, unpaired refusal |
| `test_benchmark.py` | 164 | GPU gate, platform reporting, signature keying |
| `test_versioncheck.py` | 139 | Pin parsing, platform markers, local build tags |

## 12.5 Commands

```powershell
# Everything at once
.venv\Scripts\python.exe check.py

# Individual checks
.venv\Scripts\python.exe -m qml_colon.versioncheck
.venv\Scripts\python.exe -m qml_colon.secretscan

# Pipeline
.venv\Scripts\python.exe -m qml_colon.data.pipeline
.venv\Scripts\python.exe -m qml_colon.features.pipeline
.venv\Scripts\python.exe -m qml_colon.training.benchmark
.venv\Scripts\python.exe -m qml_colon.training.tuning
.venv\Scripts\python.exe -m qml_colon.training.pipeline

# Analysis and hardware
.venv\Scripts\python.exe -m qml_colon.analysis.baselines
.venv\Scripts\python.exe -m qml_colon.analysis.shot_noise
.venv\Scripts\python.exe -m qml_colon.hardware.backends
.venv\Scripts\python.exe -m qml_colon.hardware.campaign          # DRY RUN
.venv\Scripts\python.exe -m qml_colon.hardware.campaign --submit # spends QPU
.venv\Scripts\python.exe -m qml_colon.analysis.hardware_analysis
.venv\Scripts\python.exe -m qml_colon.analysis.figures

# Reproducibility gate
.venv\Scripts\python.exe -m qml_colon.reproduce --all
```

**Always use `.venv\Scripts\python.exe`.** Two installs went to global Python
during development; both were detectable by pip citing pin versions that did not
match the venv.

## 12.6 Artifacts

| path | contents |
|---|---|
| `artifacts/data/split.json` | the frozen group-disjoint split |
| `artifacts/features/quantum_features.npy` | (10000, 8) in `[0, π]` |
| `artifacts/features/quantum_groups.npy` | prototype group per image |
| `artifacts/training/quantum_weights.npy` | the 24 trained weights |
| `artifacts/training/metrics.json` | per-epoch loss and accuracy |
| `artifacts/analysis/baselines.json` | classical arms with group CIs |
| `artifacts/analysis/reps_sweep.json` | the full sweep, winners and losers |
| `artifacts/analysis/shot_noise.json` | shot sweep and margin verdict |
| `artifacts/analysis/evaluation_subset.json` | the frozen 100-sample subset |
| `artifacts/analysis/analysis_plan.json` | the pre-declared plan |
| `artifacts/analysis/hardware_analysis.json` | per-sample arms and comparisons |
| `artifacts/analysis/cost_audit.json` | estimate versus actual |
| `artifacts/hardware/campaign.json` | job records, expectations, calibration |
| `artifacts/hardware/cost_ledger.json` | cumulative QPU seconds |
| `artifacts/manifest/manifest.json` | **the provenance record for all of it** |

## 12.7 Dependencies

| package | version | role |
|---|---|---|
| `qiskit` | 2.4.2 | circuits, primitives, transpilation |
| `qiskit-aer` | 0.17.2 | simulators (CPU) |
| `qiskit-machine-learning` | 0.9.0 | `EstimatorQNN`, `TorchConnector` |
| `qiskit-ibm-runtime` | 0.45.1 | hardware submission |
| `qiskit-ibm-transpiler` | 0.18.0 | AI transpilation |
| `torch` | 2.13.0+cu130 | autograd, GPU feature extraction |
| `torchvision` | 0.28.0+cu130 | ResNet18 and weights |
| `scikit-learn` | 1.9.0 | PCA, scaling, baselines, metrics |
| `numpy` / `scipy` / `pandas` / `matplotlib` | pinned | numerics, figures |

Python 3.12.10. **qiskit is held at 2.4.x deliberately**: 2.5.x removed a private
path that `qiskit-ibm-transpiler` imports, so the AI arm cannot load on 2.5.

---

**Next:** `13-glossary.md`

---

## External validation modules (added 2026-10-05)

These are **additive**. No LC25000 code path was altered except where noted, and
all 265 pre-existing tests still pass.

### `src/qml_colon/data/fetch.py` (277 lines)

Resumable segmented downloader. `plan_segments()` divides the file into N byte
ranges; `fetch_segment()` downloads one range with retry and resume
(appends to its own part file, so a restart continues where it stopped);
`assemble()` concatenates in order but refuses if any part is the wrong size;
`verify()` checks the MD5 against the publisher's digest.

Exists because a single Zenodo connection ran at 0.68 MB/s -- 4.6 hours for the
11.69 GB archive -- versus 5.2 MB/s over eight.

### `src/qml_colon/data/nct_crc.py` (440 lines)

NCT-CRC ingest for the binary TUM/NORM task.

- `ensure_extracted()` -- pulls only the TUM and NORM directories from each zip;
  unpacking all nine classes would cost about four times the disk for seven
  classes this study does not use
- `ingest_set()` / `ingest()` -- builds `ImageRecord`s, keys namespaced as
  `"<set>:<stem>"` so the two archives cannot collide
- `assign_groups()` -- one group per image, because no patient IDs are
  distributed (see `15-external-validation.md` 15.4)
- `build_split()` -- test split is **fixed** to `CRC-VAL-HE-7K`; validation is
  carved from the training pool, stratified and seeded
- `validate()` -- refuses any change to the test split, and any train/test
  crossing. The published patient boundary is the claim, so losing it is a hard
  error
- `EXPECTED` / `EXPECTED_VERIFIED` -- per-class counts, and which of them have
  been checked against an actual archive rather than quoted from the paper

### `src/qml_colon/features/nct_pipeline.py` (161 lines)

Feature stage. Imports `features.extract` and `features.reduce` **unchanged** --
same frozen ResNet18, same PCA to 8, same MinMax to `[0, pi]`, fitted on NCT
training rows only. Emits to `artifacts/nct/`, so the LC25000 artifacts are never
overwritten. Verifies the working-set hash against the split manifest *before*
spending GPU time.

### `src/qml_colon/analysis/nct_gate.py` (225 lines)

The Day-1 go/no-go. `verdict()` applies the pre-declared rule (best classical
balanced accuracy >= 0.85) and returns a decision record; `report()` renders it.
A failing gate returns rather than raising -- it is a result to write up. Exit
codes: 0 proceed, 2 clean stop, 1 could not evaluate.

### `src/qml_colon/analysis/nct_evaluate.py` (337 lines)

Evaluates the quantum arm on the external holdout, separating ranking quality
(ROC-AUC, threshold-free) from threshold placement.
`calibrate_threshold()` maximises balanced accuracy over quantiles of the
observed scores, fitted on **validation** and applied unchanged to test.
Reports both the pre-declared `<Z_0> > 0` rule and the calibrated one.
Takes an `arm` name for its manifest entries (defaulting to the output file's
stem), so evaluating a second arm cannot overwrite the first's record.

### `src/qml_colon/analysis/transfer_analysis.py` (357 lines)

The cross-dataset comparison behind the external-validation discussion: for each
arm on each dataset, validation and test ROC-AUC, a bootstrap interval and
`P(AUC < 0.5)` for the quantum test score, and per-component covariate shift in
training standard deviations. Exists because those numbers were first measured
interactively and the claim tracer rejected them as unsourced.

### `scripts/nct_weighted_arm.py` (77 lines)

Runs the declared class-weighted arm (D13) into its own directory and manifest
namespace. Refuses to run until the pre-declared arm has finished, since that
arm is the baseline it is compared against.

### `src/qml_colon/nct_validation.py` (128 lines)

One-command driver: fetch -> ingest -> features -> gate -> (training, with
`--train`). Each stage is skipped if its output exists, so it is safe to re-run.
The gate is a hard stop, not a warning.

### `scripts/nct_count_archive.py` (66 lines)

Counts TUM/NORM entries from a zip central directory without extracting, to
check `EXPECTED` against reality before committing GPU time.

### Changes to existing files

| File | Change | Why |
|---|---|---|
| `analysis/baselines.py` | added `artifact_prefix` (default `""`) and `manifest_path` | run the same three control arms against `nct_`-namespaced artifacts without a second copy of the code |
| `training/pipeline.py` | added `features_dir`, `split_path`, `artifact_prefix`, `class_weighted`, `selection_metric`; now records the checkpoint | train on either dataset's artifacts through one code path |
| `training/loop.py` | `artifact_prefix` on `train()`; opt-in `class_weighted` loss; `selection_metric`; balanced accuracy and AUC logged every epoch | namespacing fixed a real overwrite; the rest serves D13 |
| `analysis/metrics.py` | results footer states whichever bootstrap unit is true | it claimed group resampling on a dataset with one group per image |
| `analysis/figures.py` | `figure_transfer()` -- the dumbbell plot | figure 7 |
| `reproduce.py` | NCT and transfer artifacts registered as claim sources; numeric half-unit matching; headings and section references skipped | two false positives on correct claims |

Every new parameter defaults to the previous behaviour, so every existing
LC25000 call site behaves identically.

### Tests

| File | Tests | Covers |
|---|---|---|
| `tests/test_nct_crc.py` | 23 | Split logic on synthetic records; the test-split guards |
| `tests/test_nct_gate.py` | 18 | The decision rule, its boundary, degenerate arms, interval rendering |
| `tests/test_fetch.py` | 29 | Segment coverage, resume accounting, assembly guards, MD5 |
| `tests/test_nct_evaluate.py` | 13 | Balanced accuracy, threshold calibration, validation-only fitting |
| `tests/test_class_weighting.py` | 17 | Weights normalise to mean 1; constant optimum moves to 0; off by default |
| `tests/test_selection_metric.py` | 13 | The three selection metrics; old checkpoints still load |
| `tests/test_artifact_namespacing.py` | 14 | Every record call is prefixed -- checked by parsing source |
| `tests/test_claim_tracing.py` | 23 | Double rounding, section references, and that wrong values are still rejected |

150 tests collected across these eight files (148 run by default; one needs the
network and one needs the extracted dataset).

The split and gate tests use synthetic records deliberately, so a bug could not
survive until after a multi-hour download.

---

## Round-2 modules (added 2026-10-07/08)

| file | lines | purpose |
|---|---|---|
| `quantum/coverage.py` | 165 | Light-cone analysis: which inputs, weights and CX gates can affect the readout. No data read. Training refuses an incomplete readout unless reproducing round 1 |
| `quantum/provenance.py` | 145 | Every weights file gets a `.config.json` sidecar; every evaluator builds its circuit from it. Legacy weights → round-1 config, marked *inferred* |
| `round2.py` | 510 | The pre-registered runner: rules record, stage A/B screening, selection rule, final training, single test evaluation, control B. Resumable, parallel-safe, wake lock |
| `hardware/round2_campaign.py` | 390 | Round-2 hardware in amended R11 order; ceiling from the chosen account's live allowance, one ledger per account; `--account`, `--backend`, `--layout`, `--as-control` (paired control on the mitigated arm's qubits); dry runs and controls can never overwrite an arm's record |
| `analysis/round2_hardware.py` | 342 | Ideal vs hardware for round 2, set against round 1; signal retention, fitted slope and offset, flips up/down, accuracy at the calibrated threshold; diagnostics; mitigated vs unmitigated under the addendum; same-qubit control (planned preferred, exploratory labelled); account, device, dates and qubits per arm |

Changed: `manifest/store.py` (cross-process lock and merge-on-save — two writers
used to erase each other's records), `hardware/execution.py` (`arms` parameter;
QPU usage accessor fixed), `training/pipeline.py` (coverage guard, config
sidecar, resume), `analysis/nct_evaluate.py` (test-once guard, `P(AUC<0.5)`),
`analysis/transfer_analysis.py` (round-2 arms, group-level intervals, capacity on
components 0–2), `analysis/figures.py` (dose-response figure), `reproduce.py`
(round-2 claim sources), `data/nct_crc.py` (strict counts now fail).

| test file | tests | covers |
|---|---|---|
| `test_coverage.py` | 21 | the hand derivation for qubit 0; full coverage for qubit 7; the guard |
| `test_provenance.py` | 15 | sidecar round-trip; legacy inference pinned to literals; wrong circuit refused |
| `test_round2.py` | 17 | selection rule and every tie-break; rules declared once, drift refused |
| `test_round2_hardware.py` | 27 | priority, live ceiling, deviation and retention, usage accessor, per-account ledgers, mitigation addendum, dry-run and control naming, layout pinning |
| `test_manifest_concurrency.py` | 8 | three processes writing one manifest lose nothing |

Scripts added 2026-10-08: `scripts/r2_layout_control.py` (181 lines), the
exploratory hardware controls: same-qubit (`--question mitigation-or-qubits`,
logs §28.5) and qubits-or-day (`--question qubits-or-day`, logs §29.3), each
declared before it ran.

| file | lines | purpose |
|---|---|---|
| `analysis/figures_round2.py` | 602 | The overview figures: circuit diagram and light cone (read from the qiskit circuit, liveness from `quantum/coverage.py`), pipeline, results, round-2 training, hardware placement, project story |
| `tests/test_figures_round2.py` | 79 | 11 tests: every gate drawn, the ladder as a staircase, greyed gates exactly those outside the light cone, hardware runs in submission order, the lesson follows the declared rule |
