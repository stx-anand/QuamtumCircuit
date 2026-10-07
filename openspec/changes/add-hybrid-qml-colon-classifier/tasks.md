Task groups are ordered by dependency. Week ranges map to the six-phase roadmap; note that the leakage fix (group 2) is new work the original roadmap did not budget for, and it gates everything downstream.

## 1. Scaffolding and environment (Weeks 1–3)

- [x] 1.1 Create the repository layout from design D9 (`src/qml_colon/{data,features,quantum,training,hardware,analysis,manifest}`, `configs/`, `artifacts/`, `manuscript/`, `tests/`), with `artifacts/` gitignored
- [x] 1.2 Pin Python 3.10+ and all runtime dependencies with exact versions; mark `qiskit-aer-gpu` optional with its Linux-only platform constraint
- [x] 1.3 Add a version-check command that reports installed versions against the pinned specification and exits non-zero on drift
- [x] 1.4 Add credential loading from environment or gitignored local config, with redaction in all logs and manifests; add a repository scan for committed secrets
- [x] 1.5 Verify IBM Quantum credentials by listing available backends and recording the account's device names and access tier (resolves assumption A1)
- [x] 1.6 Set up the test harness and CI entry point running lint, unit tests, and the secret scan
- [x] 1.7 Write the literature review notes on barren plateaus and quantum kernel methods into `manuscript/related-work.md`

## 2. Leakage-safe data foundation (Weeks 3–5) — gates all downstream work

- [x] 2.1 Implement LC25000 ingestion restricted to the two colon classes; fail with class and count when either class has fewer than 5,000 images
- [x] 2.2 Obtain the published LC25000-clean prototype clustering and map it onto the local image set (design D1 primary path)
- [x] 2.3 Implement the fallback embedding-clustering path behind the same interface, for use only if 2.2 proves unusable
- [x] 2.4 Implement group-assignment validation: 450–550 groups, no group exceeding 40 members, no group spanning both class labels; fail with the size distribution when violated
- [x] 2.5 Record the grouping method and its validation evidence in the run manifest
- [x] 2.6 Implement seeded group-disjoint splitting at 350/75/75 groups (design D8); assert empty group intersection between every pair of splits
- [x] 2.7 Assert per-split class balance within 5 percentage points of 50/50
- [x] 2.8 Write the split manifest with its content hash; make it immutable and require downstream stages to verify the hash before running
- [x] 2.9 Test: two runs at the same seed produce byte-identical split manifests
- [x] 2.10 Test: a downstream stage given a stale split manifest refuses to run and reports the mismatch

## 3. Feature pipeline (Weeks 5–6)

- [x] 3.1 Implement frozen ResNet18 feature extraction with the classification head replaced by identity, emitting 512-dimensional vectors on CUDA
- [x] 3.2 Fit PCA to 8 components on training-split data only; apply the fitted transform unchanged to validation and test
- [x] 3.3 Fit MinMax scaling to `[0, π]` on training-split data only; clip out-of-range validation and test values to the boundary and count the clips
- [x] 3.4 Emit `quantum_features.npy` (10000, 8), `quantum_labels.npy` (10000,), and a parallel group-ID array
- [x] 3.5 Record retained explained variance and clip counts in the run manifest
- [x] 3.6 Test: emitted feature values all fall within `[0, π]`
- [x] 3.7 Test: the PCA and scaler transforms observe zero validation or test samples during fitting
- [x] 3.8 Implement artifact hashing and provenance links for every emitted artifact, plus a chain-verification command

## 4. Quantum model construction (Weeks 6–8)

- [x] 4.1 Build the 8-qubit circuit from `ZZFeatureMap` (reps=2) and `RealAmplitudes` (reps=2) composed via `qnn_circuit`
- [x] 4.2 Reject construction when the feature width is not 8, reporting expected and observed width
- [x] 4.3 Expose input and weight parameter sets as separately addressable collections with a documented, stable feature-to-parameter ordering
- [x] 4.4 Define the single-qubit Pauli-Z observable per design D4 and make the decision threshold configuration-driven, recorded in the manifest
- [x] 4.5 Assemble the `EstimatorQNN` over `StatevectorEstimator` with `input_gradients=True` available as a supported capability
- [x] 4.6 Test: N inputs produce exactly N outputs, each within `[-1, 1]`
- [x] 4.7 Test: analytic gradients for both weights and inputs match finite differences within a documented tolerance
- [x] 4.8 Test: binding the same feature vector in separate sessions produces identical bound circuits

## 5. Hybrid training loop (Weeks 7–10)

- [x] 5.1 Bind the QNN into PyTorch via `TorchConnector`; verify the weight tensor receives non-null gradients and appears in optimizer state
- [x] 5.2 Implement parameter broadcasting so shifted-parameter evaluations batch into few PUBs rather than one call per sample (design D3)
- [x] 5.3 Implement per-epoch subsampling (default 2,000 samples drawn fresh from training groups)
- [x] 5.4 Set `input_gradients=False` for the primary training config, with a comment recording why (frozen upstream stack, ~25% evaluation saving)
- [x] 5.5 Implement seeding for data order, weight init, and stochastic simulation; write all seeds to the manifest before epoch one
- [x] 5.6 Implement per-epoch checkpointing of weights, optimizer state, epoch index, and RNG state
- [x] 5.7 Implement resumption from the last checkpoint; test that an interrupted-and-resumed run matches an uninterrupted run within tolerance
- [x] 5.8 Implement the throughput measurement window and total-runtime projection; halt before the first full epoch when the projection exceeds the configured wall-clock budget
- [x] 5.9 Implement clean stop-on-budget with a final checkpoint and a recorded stop reason distinguishing budget from convergence
- [x] 5.10 Log training loss, training accuracy, and validation accuracy per epoch to a structured metrics file
- [x] 5.11 Guard the test split against any read during training; test that the access log shows zero test reads between first and last epoch
- [x] 5.12 Promote the best-validation-accuracy epoch (not the final epoch) as the weights carried to hardware; record the selected epoch index
- [x] 5.13 Test: two runs at the same seed and config produce identical per-epoch metric sequences

## 6. Simulator backend benchmarking (Weeks 9–11)

- [x] 6.1 Make CPU the default simulator path and record the choice in the manifest
- [x] 6.2 Implement the benchmark gate: refuse the GPU path when no benchmark result exists for the current circuit and batch shape
- [x] 6.3 Report platform limitations explicitly rather than surfacing an opaque import error when no supported GPU build exists
- [x] 6.4 Benchmark CPU throughput on the real circuit and batch shape; record circuit evaluations per second
- [ ] 6.5 Set up WSL2 with CUDA passthrough and install `qiskit-aer-gpu`, then benchmark the GPU path identically
- [ ] 6.6 Record the CPU-versus-GPU comparison and the resulting decision; if GPU loses as design D2 predicts, drop the arm and report the measurement as a finding
- [x] 6.7 Tune `ZZFeatureMap` and `RealAmplitudes` reps within the compute budget, recording the sweep (resolves assumption A4)
- [x] 6.8 Run full training to completion and record baseline zero-noise accuracy on the validation split

## 7. Classical baselines (Weeks 10–12)

- [x] 7.1 Implement logistic regression, RBF SVM, and a small MLP consuming the same feature artifact hash and split manifest hash as the quantum model
- [x] 7.2 Assert at run time that baseline inputs match the quantum model's artifact and split hashes
- [x] 7.3 Implement the shared metric set: accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, confusion matrix, and sample count
- [x] 7.4 Implement group-level bootstrap confidence intervals resampling prototype groups rather than images (design D7), reporting the independent group count with every metric
- [x] 7.5 Flag any metric computed over fewer than 100 samples
- [x] 7.6 Generate the headline results table containing every baseline and the quantum model on identical test samples

## 8. Transpilation (Weeks 11–13)

- [x] 8.1 Implement conventional preset-pass-manager transpilation against the resolved backend as the control arm
- [x] 8.2 Implement the Qiskit Transpiler Service arm using `AIRouting` and `AIPauliNetworkSynthesis` for Heron heavy-hex topology
- [x] 8.3 Record depth, total gate count, and two-qubit gate count for untranspiled, conventional, and AI-assisted circuits
- [x] 8.4 Degrade gracefully when the AI service is unreachable: record the failure, mark the arm unavailable, continue with the control arm
- [x] 8.5 Test: each transpiled circuit is valid against the backend coupling map and basis gates
- [x] 8.6 Test: transpiled and untranspiled circuits produce matching ideal expectation values within tolerance

## 9. Shot-noise bridge (Week 13)

- [x] 9.1 Evaluate the trained model on a shot-based noisy simulator at the exact shot count planned for hardware (design D5)
- [x] 9.2 Compare shot-noise accuracy against exact statevector accuracy to isolate sampling error from device error
- [x] 9.3 Verify the decision margin exceeds shot noise at the planned shot count; increase shots or revisit the observable if it does not, before spending QPU time

## 10. Hardware execution (Weeks 14–17)

- [x] 10.1 Implement least-busy backend resolution filtered to Heron family and minimum qubit count, with no hardcoded device names (design D6)
- [x] 10.2 Validate any config-pinned device name against the account's device list and fail before submission if absent
- [x] 10.3 Record resolved device name, processor family, qubit count, and resolution timestamp before any submission
- [x] 10.4 Capture a calibration snapshot covering the physical qubits in the transpiled layout, linked to the job ID; record the gap explicitly when unavailable
- [x] 10.5 Draw the hardware evaluation subset (~100 samples, class-balanced, seeded) from the test split only; freeze and record it before the first submission
- [x] 10.6 Assert no selected sample's prototype group appears in the training or validation splits
- [x] 10.7 Reject any attempt to alter the evaluation subset after hardware results exist for it
- [x] 10.8 Build `EstimatorV2` PUBs and submit the unmitigated arm at resilience level 0
- [x] 10.9 Submit the mitigated arm at resilience level 2 (ZNE plus gate twirling) over identical samples, parameters, and shot count, close in time to the unmitigated arm
- [x] 10.10 Persist job ID, timestamps, backend name, status, and raw returned data for every job
- [x] 10.11 Record QPU time per job and maintain a cumulative total against the configured ceiling
- [x] 10.12 Estimate and log batch cost before submission; withhold submissions that would breach the ceiling while preserving collected results
- [x] 10.13 Handle single-arm failure: retain the surviving arm, mark it unpaired, and block mitigation-lift reporting from unpaired data
- [x] 10.14 Write the pre-declared analysis plan (arms, primary metric, significance threshold) with a timestamp before the earliest hardware job completes

## 11. Analysis and statistical validation (Weeks 17–20)

- [x] 11.1 Verify the pre-declared analysis plan exists and predates the earliest hardware job completion; fail the analysis stage if not
- [x] 11.2 Produce the per-sample table of ideal, unmitigated, and mitigated expectation values with deviations from ideal
- [x] 11.3 Report accuracy for ideal, unmitigated, and mitigated arms plus the mitigation-attributable change with a group-level confidence interval
- [x] 11.4 Refuse to state a mitigation lift when the two arms do not cover an identical sample set
- [x] 11.5 Apply a paired significance test across arms on shared samples; record statistic and p-value
- [x] 11.6 Label differences not distinguishable from zero as inconclusive in both tables and prose
- [x] 11.7 Report depth and two-qubit gate deltas between transpilation arms alongside measured hardware accuracy and calibration-implied expected fidelity; state whether observed accuracy tracked the predicted ordering
- [x] 11.8 Report single-arm transpilation results explicitly as non-comparable when only one arm has hardware data
- [x] 11.9 Label every analysis absent from the pre-declared plan as exploratory
- [x] 11.10 Generate all final plots and hardware performance tables

## 12. Reproducibility package (Weeks 19–21)

- [x] 12.1 Implement the one-command regeneration of every manuscript figure and table from recorded artifacts alone, with no retraining or resubmission
- [x] 12.2 Report precisely which artifacts are missing and which outputs depend on them; never emit a partially-sourced figure
- [x] 12.3 Test: two regeneration runs produce numerically identical table content
- [x] 12.4 Implement manifest validation in both directions — every stored artifact has an entry, every entry resolves to a stored artifact
- [x] 12.5 Test: a tampered artifact fails validation, naming the artifact and producing stage
- [x] 12.6 Implement the claim-traceability check mapping each quantitative claim to a generated output and, for hardware numbers, to job IDs
- [x] 12.7 Verify a clean-machine install from the pinned specification reproduces the declared versions exactly

## 13. Manuscript (Weeks 21–24)

- [x] 13.1 Draft Abstract, Introduction, Methods, Results, and Discussion, sourcing every number from generated outputs
- [x] 13.2 Write the limitations section covering LC25000's augmentation-derived structure and the ~500 effective independent samples, the bounded hardware subset, and the boundary of the claims
- [x] 13.3 Audit the manuscript against its own results tables to confirm no advantage claim exceeds what the statistical comparison supports
- [x] 13.4 Run the claim-traceability check across the full manuscript and resolve every untraceable claim
- [ ] 13.5 Format to the target journal's guidelines (resolves assumption A3)
- [ ] 13.6 Internal peer review, then address the review findings
- [ ] 13.7 Assemble the submission package including the reproducibility artifact bundle
