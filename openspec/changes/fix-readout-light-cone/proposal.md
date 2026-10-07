## Why

The classifier's readout is Pauli-Z on qubit 0, the head of a linear CX ladder. Its light cone under `RealAmplitudes(reps=2)` covers qubits 0–2 only, so the model's output is mathematically independent of PCA components 3–7: 6 of 24 weights and 3 of 14 CX gates can affect it. Measured: scrambling any of features 3–7 changes `<Z_0>` by about 1e-15, for random and trained weights alike. LC25000 is separable on three components (validation AUC 0.9930 for logistic regression on them), so round 1 never exposed this. NCT-CRC is not: the best model in the circuit's own function class reaches only 0.8474 validation AUC on those three components, against 0.9789 using all eight. The external-validation failure recorded in `add-hybrid-qml-colon-classifier` (D12, D13) is therefore confounded with a readout that could not see most of its input. Every comparison against "matched classical controls on identical features" was also unmatched in information.

This change fixes the readout, re-runs the study on both datasets under a selection protocol fixed before any new result exists, and corrects the record.

## What Changes

- **Readout coverage analysis.** Compute, for any model configuration, which input features, trainable weights, and two-qubit gates can influence the observable, and record it with every trained model. Training under a configuration whose readout misses inputs requires an explicit opt-in, so the round-1 configuration stays reproducible but cannot recur silently.
- **Model configuration travels with weights.** Every weights artifact records the full model configuration that produced it, and every stage that evaluates stored weights builds the circuit from that record. Weights recorded before this change carry no configuration and are evaluated under the round-1 configuration. Without this, changing any model setting would cause existing evaluators to score old weights with a different circuit, silently.
- **Round 2, pre-declared.** Re-run both datasets with the readout moved to qubit 7, whose light cone covers all eight inputs on the same 14-CX circuit. Configuration selection uses validation data only, under rules written into `design.md` before any round-2 result exists. Each dataset's selected model is evaluated on its test split exactly once. Round-1 results remain reported alongside.
- **Round-1 mechanism control.** A classical control, pre-registered in the exploration that found the light cone, on the NCT-CRC test split: logistic regression on components 0–2 (linear) against the same on their 27 trigonometric basis functions (the circuit's function class). Labelled exploratory.
- **Hardware re-run within the monthly allowance**, gated on a valid API key: the round-2 LC25000 model on the frozen 100-sample subset, then a round-2 NCT-CRC subset, then the mitigated arm, in that priority order under the existing budget gate. No additional accounts are used to exceed the per-account allowance.
- **Record corrected.** Manuscript, study material and logs state the light cone, the information-matched controls, the shift on the components the round-1 circuit could see (−0.53 SD on component 0, not the 0.62 SD on component 5), and the round-2 results.

## Capabilities

### New Capabilities

- `readout-coverage`: light-cone analysis of a model configuration — which inputs, weights and two-qubit gates can affect the observable — recorded with each trained model, with a guard against training a readout that cannot see every input.
- `weights-provenance`: the model configuration that produced a weights artifact is recorded with it, and evaluation stages construct the circuit from that record rather than from current defaults.
- `configuration-selection`: model configurations are selected on validation data under rules declared before results exist; each selected model is evaluated on test once; earlier reads of a test split are disclosed with any later result on it.

### Modified Capabilities

None. The capabilities above are new and distinct from those introduced by the unarchived change `add-hybrid-qml-colon-classifier`, whose requirements are unchanged.

## Impact

- **Code**: `quantum/` (coverage analysis), `training/pipeline.py` (records configuration and coverage), every stage that evaluates stored weights (`analysis/nct_evaluate.py`, `analysis/transfer_analysis.py`, `analysis/shot_noise.py`, `hardware/`), a round-2 orchestrator, and figure generation. Defaults are not changed: round-1 weights keep evaluating as before.
- **Compute**: about 6 hours of unattended simulator time — screening both datasets, then two full 20-epoch runs.
- **QPU**: up to the account's 600 s monthly allowance, under the existing cost gate. Requires a valid API key in the gitignored `credentials.local.toml`; the stored key no longer authenticates.
- **Results**: round-1 results are not withdrawn; round 2 is reported alongside them, and the manuscript's framing changes to whatever round 2 shows.
