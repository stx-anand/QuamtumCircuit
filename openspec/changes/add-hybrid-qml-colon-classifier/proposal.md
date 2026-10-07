## Why

We need a reproducible, publishable hybrid classical-quantum pipeline that classifies colon histopathology images (LC25000: adenocarcinoma vs. benign) using an 8-qubit `EstimatorQNN` bound into PyTorch, evaluated on both GPU statevector simulation and IBM Quantum hardware. The classical front half (ResNet18 feature extraction → PCA to 8 components → MinMax scaling to `[0, π]`) is already complete and emits `quantum_features.npy` / `quantum_labels.npy`; the quantum half, the hardware campaign, and the analysis/manuscript machinery do not exist yet.

Three findings surfaced while validating the roadmap change the plan materially, and this proposal exists partly to get them fixed **before** compute is spent:

1. **LC25000 leaks catastrophically under a random split.** All 10,000 colon images are rotation/flip augmentations of only **500 source images** (250 per class), giving ~20 near-duplicates per prototype. An 80/20 random split puts semantic duplicates of the same tile in both train and test with ~99% probability. Any accuracy number produced this way is uninterpretable and will not survive peer review. Splitting must be **group-wise by source prototype**, decided before any model is trained.
2. **`qiskit-aer-gpu` has no Windows build.** Wheels are `manylinux_2_17_x86_64` only; GPU acceleration is Linux-only. The stated environment is Windows 11, so Phase 3 as written cannot run natively.
3. **GPU statevector simulation will not help at 8 qubits.** An 8-qubit state is 256 amplitudes. cuStateVec kernel-launch overhead exceeds the linear algebra, so the GPU path is expected to be *slower* than CPU. The real bottleneck is per-circuit primitive/Python overhead under parameter-shift gradients (~65 circuit evaluations per sample per step), not matrix math. The 12–48 hour estimate is achievable only via batching and epoch subsampling, not via CUDA.

## What Changes

- **Leakage-safe data foundation.** Add prototype-group recovery for the LC25000 colon subset and a `GroupShuffleSplit`-style train/val/test split keyed on source prototype, with the split manifest hashed and version-controlled. Regenerate `quantum_features.npy` / `quantum_labels.npy` carrying group IDs alongside features. **BREAKING** relative to the completed classical phases: existing feature artifacts lack group IDs and any split derived from them is invalid.
- **Quantum model construction.** Add an 8-qubit circuit built from an RY angle encoding (data encoding) and `RealAmplitudes` (trainable ansatz), wrapped in `EstimatorQNN` over `StatevectorEstimator` with a Pauli-Z observable, `input_gradients=True` available. The roadmap specified `ZZFeatureMap`; design D11 replaced it after measurement showed it prepares a phase state that a Pauli-Z readout cannot see. It remains selectable so that failure stays reproducible.
- **Hybrid training.** Add a `TorchConnector`-based training loop with checkpointing, deterministic seeding, per-epoch metric logging, and a wall-clock budget guard. Default the simulator backend to **CPU Aer with batched PUBs**; treat GPU as an opt-in path that must beat CPU on a benchmark before it is used.
- **Classical control arms.** Add matched baselines evaluated on the *identical* 8-dimensional scaled features and identical group split: logistic regression, SVM (RBF), and a small MLP. Without these the quantum result has nothing to be measured against.
- **Circuit transpilation.** Add a Qiskit Transpiler Service path (`AIRouting`, `AIPauliNetworkSynthesis`) targeting Heron heavy-hex topology, with a local Qiskit preset-pass-manager control arm and recorded depth / two-qubit-gate-count deltas.
- **Hardware execution.** Add a Qiskit IBM Runtime submission harness building PUBs for `EstimatorV2`, running matched unmitigated (resilience level 0) and mitigated (resilience level 2: ZNE + gate twirling) arms, recording job IDs, backend calibration snapshots, and QPU-seconds consumed.
- **Analysis and statistical validation.** Add ideal-vs-hardware comparison, mitigation lift with confidence intervals, and correlation of measured accuracy against reported two-qubit gate fidelity.
- **Reproducibility package and manuscript.** Add a pinned environment, a figure/table regeneration pipeline driven only by recorded artifacts, and the manuscript source targeting *Quantum* / *PRX Quantum*.
- **External validation on an independent patient cohort** (added late, after the mentor's objection that LC25000 alone cannot support a generalization claim; design D12, D13). Add an NCT-CRC data layer — train on `NCT-CRC-HE-100K`, test on the patient-disjoint `CRC-VAL-HE-7K`, tumour versus normal mucosa — that reuses the feature stages unchanged; a go/no-go gate on classical balanced accuracy declared before external features existed; quantum training on the external cohort, including an opt-in class-weighted secondary arm; and a transfer analysis of validation against test for every arm. Additive: no LC25000 behaviour changes, and every external artifact is namespaced separately.
- **Backend selection is programmatic.** The roadmap names `ibm_montecarlo`; that name could not be verified against IBM's published Heron fleet (`ibm_fez`, `ibm_kingston`, `ibm_aachen`, `ibm_torino`). Selection will use `least_busy()` filtered to the Heron family, recording the resolved name in run metadata. No device name is hardcoded.

## Capabilities

### New Capabilities

- `data-pipeline`: LC25000 colon ingestion, prototype-group recovery, leakage-safe splitting, ResNet18 feature extraction, PCA to 8 components, `[0, π]` scaling, and artifact provenance; plus an external-validation cohort (NCT-CRC) with a fixed, patient-disjoint test split.
- `quantum-model`: 8-qubit feature map + ansatz construction, `EstimatorQNN` assembly, observable definition, and transpilation to Heron heavy-hex topology with measured depth reduction.
- `hybrid-training`: `TorchConnector` binding, parameter-shift gradient training, batching strategy, checkpointing, determinism, and compute-budget enforcement.
- `hardware-execution`: IBM Runtime session/PUB construction, backend resolution, resilience-level arms, job provenance capture, and QPU cost accounting.
- `evaluation`: classical baseline arms, metric definitions, ideal-vs-hardware comparison, statistical validation with confidence intervals, and external-validation transfer analysis.
- `reproducibility-package`: pinned environment, artifact manifest, one-command figure/table regeneration, and manuscript assembly.

### Modified Capabilities

None — this is a greenfield project with no existing specs under `openspec/specs/`.

## Impact

- **Affected code**: entire repository. `C:\project` currently contains no source code, so this change establishes the initial structure. The "completed" ResNet18 and PCA stages are not present in this repo and must be imported (or re-run) under the new group-aware contract before anything downstream is valid.
- **Dependencies added**: `qiskit~=2.4`, `qiskit-ibm-runtime`, `qiskit-machine-learning~=0.9`, `qiskit-ibm-transpiler`, `qiskit-aer` (CPU), optional `qiskit-aer-gpu` (Linux/WSL2 only), `torch`, `torchvision`, `scikit-learn`, `numpy`, `pandas`, `matplotlib`. Python 3.10+.
- **External services**: IBM Quantum Platform on IBM Cloud (API credentials, instance CRN) and the Qiskit Transpiler Service. Both are network-dependent and metered. Zenodo (record 1214456) for the external-validation archives — unmetered, but slow on a single connection, so fetched in parallel byte ranges.
- **Data**: the external-validation archives total about 12.5 GB; only their tumour and normal-mucosa classes are extracted.
- **Environment**: Phase 3 GPU work requires WSL2 with CUDA passthrough, or the GPU arm is dropped in favor of CPU batching. This is a decision the design must resolve.
- **Unresolved and assumed** (flagged for review, assumptions recorded in `design.md`): the IBM Quantum access tier and QPU-minute budget were not specified. Plans assume a constrained budget and scope the hardware campaign to a test-set subset rather than all 10,000 images.
- **Risk**: LC25000 colon is close to linearly separable under ResNet18 features; classical baselines are expected to reach very high accuracy. The publishable contribution was therefore planned as the *hardware-vs-ideal and mitigation* analysis, not a claim of quantum advantage. After D12 it also includes the external result: the classical arms transfer to the independent cohort and the quantum arm does not. The manuscript framing must reflect both.
