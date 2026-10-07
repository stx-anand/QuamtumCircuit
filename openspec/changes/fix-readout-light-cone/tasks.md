## 1. Weights provenance (before anything else moves)

- [x] 1.1 Write a `<weights>.config.json` sidecar and mirror the full model configuration into the weights' provenance entry whenever the training stage promotes weights; verify with a test that the sidecar round-trips to an identical configuration
- [x] 1.2 Add one loader that returns the configuration for a weights file — recorded if a sidecar exists, otherwise the round-1 configuration marked as inferred; verify both paths with tests
- [x] 1.3 Route every evaluator through the loader (`nct_evaluate`, `transfer_analysis`, `shot_noise`, `hardware_analysis`, `hardware/campaign`) and report the configuration used; verify with a test that weights recorded under a qubit-7 configuration are scored with a qubit-7 circuit, and that round-1 outputs reproduce unchanged
- [x] 1.4 Refuse evaluation when the stored weight count does not match the configuration's parameter count, reporting both; verify with a test

## 2. Readout coverage

- [x] 2.1 Implement the coverage analysis of design R10 (features, weights, two-qubit gates); verify against the hand derivation for qubit 0 (features {0, 1, 2}, 6 of 24 weights, 3 of 14 CX) and full coverage for qubit 7
- [x] 2.2 Test that the analysis is deterministic and reads no dataset
- [x] 2.3 Record coverage in the training stage's run record before the first epoch, and refuse an incomplete readout unless `allow_incomplete_coverage` is set; verify refusal, opt-in, and the recorded unseen features with tests

## 3. Carried-over fix from `add-hybrid-qml-colon-classifier`

- [x] 3.1 Make the NCT-CRC strict count check fail on a mismatch, as that change's data-pipeline spec requires; verify with a test, and correct the two documents that described the old behaviour as a hard stop

## 4. Round-2 runner

- [x] 4.1 Write the selection rules of design R2–R4 to a timestamped record before the first screening run; verify the record exists and predates every screening result
- [x] 4.2 Implement the resumable runner of design R12 (per-dataset processes, prefixed artifacts, skip-if-recorded, process-scoped wake lock); verify by interrupting and resuming a screening unit without repeating completed ones
- [x] 4.3 Assert zero test-split reads across all screening runs from the access record; verify in the runner's output
- [x] 4.4 Implement the R3 selection rule as a pure function over recorded scores; verify with tests covering the tie band and each tie-break

## 5. Round 2: screening and selection

- [ ] 5.1 Run stage A (readout on qubits 0–7) on both datasets; verify 16 recorded screening runs with per-epoch validation AUC
- [ ] 5.2 Run stage B (six configurations, readout on qubit 7) on both datasets, reusing the shared stage-A run; verify 10 additional recorded runs
- [ ] 5.3 Apply the selection rule per dataset and record the decision with the scores it used; verify the record reproduces the selection

## 6. Round 2: final models and evaluation

- [ ] 6.1 Train each dataset's selected configuration for 20 epochs with coverage asserted complete; verify the promoted weights carry their sidecar and the run shows zero test reads
- [ ] 6.2 Evaluate each final model on its test split once under design R6, with the disclosure attached; verify a second evaluation is refused
- [x] 6.3 Run the round-1 mechanism control of design R8 and label it exploratory; verify the result is recorded with its pre-registered interpretation table
- [ ] 6.4 Extend the transfer analysis with the round-2 arms and their coverage; verify all arms appear with validation and test AUC, intervals, and covariate shift on the features each model can see

## 7. Hardware (gated on a valid API key)

- [ ] 7.1 Confirm the API key authenticates and record the account's remaining monthly allowance; if it does not authenticate, mark 7.2–7.5 blocked and continue
- [ ] 7.2 Freeze a 100-sample class-balanced NCT-CRC hardware subset from its test split and write the round-2 hardware analysis plan before any job; verify both precede the first submission
- [ ] 7.3 Dry-run the priority order of design R11 and confirm the cost estimates against the allowance; verify the dry run submits nothing
- [ ] 7.4 Submit within the gate in priority order; verify job IDs, raw results, and QPU seconds are recorded and the ceiling is not exceeded
- [ ] 7.5 Analyse ideal versus hardware for each round-2 arm alongside round 1's; verify the comparison reports the live two-qubit gate count of each circuit

## 8. Record

- [ ] 8.1 Generate the coverage dose-response figure (validation AUC against features covered, both datasets) and the updated transfer figure through the figure pipeline; verify regeneration from artifacts alone
- [ ] 8.2 Correct the manuscript: light cone, information-matched controls, the −0.53 SD shift on the features the round-1 circuit could see, round-2 results, the disclosure of R6, and the hardware trade-off; verify the claim-traceability check passes
- [ ] 8.3 Update the study material (circuit, results, design decisions, findings, viva questions, glossary, code map) and the session log; verify every count quoted against the files
- [ ] 8.4 Full verification: test suite, lint, secret scan, version check, and reproducibility validation all pass
