## Purpose

Guarantees that stored model weights are always evaluated with the circuit that produced them, so that changing a model setting can never silently change what an earlier result means.

## ADDED Requirements

### Requirement: Weights carry their model configuration

Every stored weights artifact SHALL be accompanied by the complete model configuration that produced it — feature encoding and its repetitions, ansatz and its repetitions, entanglement, observable qubit, and decision threshold — recorded both alongside the file and in its provenance entry.

#### Scenario: Configuration written with weights

- **WHEN** a training run writes its promoted weights
- **THEN** the full model configuration is written alongside the weights and into the weights' provenance entry

### Requirement: Evaluation uses the recorded configuration

Every stage that evaluates stored weights SHALL construct the circuit from the configuration recorded with those weights, not from current defaults.

#### Scenario: Recorded configuration honoured

- **WHEN** a stage evaluates weights that carry a recorded configuration differing from the current defaults
- **THEN** the circuit is built from the recorded configuration, and the configuration used is reported with the results

#### Scenario: Legacy weights

- **WHEN** a stage evaluates weights recorded before configurations were stored
- **THEN** it uses the configuration in force when those weights were produced, and reports that the configuration was inferred rather than recorded

#### Scenario: Shape mismatch refused

- **WHEN** the number of stored weights does not match the number of trainable parameters in the configuration used
- **THEN** evaluation refuses to proceed, reporting both counts
