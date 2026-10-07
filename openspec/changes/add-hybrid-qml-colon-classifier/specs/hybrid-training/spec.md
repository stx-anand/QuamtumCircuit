## Purpose

Governs training of the quantum model inside a classical automatic-differentiation graph, covering optimization, determinism, checkpointing, and the compute-budget guarantees that keep a multi-hour training run recoverable and honest.

## ADDED Requirements

### Requirement: Hybrid graph integration

The quantum model SHALL participate in a classical automatic-differentiation graph such that a single backward call updates the quantum weights. Training SHALL never require manual gradient plumbing at the call site.

#### Scenario: End-to-end backward pass

- **WHEN** a loss computed on the model's output is backpropagated
- **THEN** the quantum weight tensor receives a non-null gradient and the optimizer step changes its values

#### Scenario: Weights participate in optimizer state

- **WHEN** the optimizer is constructed
- **THEN** the quantum weight parameters appear in its parameter list, and a training step with a zero-gradient input leaves them unchanged

### Requirement: Deterministic training

Given identical data, split, seed, and configuration, two training runs SHALL produce identical weights and identical per-epoch metrics. All seeds SHALL be recorded in the run manifest.

#### Scenario: Repeat run reproduces metrics

- **WHEN** training is run twice with the same seed and configuration on the same split
- **THEN** the per-epoch loss and accuracy sequences are identical to a documented floating-point tolerance

#### Scenario: Seed recorded

- **WHEN** a training run starts
- **THEN** the seeds for data ordering, weight initialization, and any stochastic simulation are written to the run manifest before the first epoch

### Requirement: Checkpointing and resumption

Training SHALL write a checkpoint at least once per epoch containing model weights, optimizer state, epoch index, and RNG state. An interrupted run SHALL be resumable from the last checkpoint without loss of correctness.

#### Scenario: Checkpoint written each epoch

- **WHEN** an epoch completes
- **THEN** a checkpoint containing weights, optimizer state, epoch index, and RNG state is durably written

#### Scenario: Resume after interruption

- **WHEN** training is killed mid-run and restarted with resumption enabled
- **THEN** it continues from the last completed epoch, and the combined metric history matches an equivalent uninterrupted run to a documented tolerance

### Requirement: Compute budget enforcement

Training SHALL enforce a configured wall-clock budget. Before the first full epoch, the run SHALL measure throughput and project total runtime; if the projection exceeds the budget, the run SHALL stop and report rather than silently consuming the machine.

#### Scenario: Runtime projected before commitment

- **WHEN** the first measurement window of training steps completes
- **THEN** a projected total runtime for the configured epoch count is computed and logged

#### Scenario: Projection exceeds budget

- **WHEN** the projected total runtime exceeds the configured wall-clock budget
- **THEN** training halts before proceeding, reporting the projection, the budget, and the per-step cost breakdown

#### Scenario: Budget reached mid-run

- **WHEN** the wall-clock budget is exhausted during training
- **THEN** the run writes a final checkpoint, records that it stopped on budget rather than on convergence, and exits cleanly

### Requirement: Simulator backend selection is evidence-based

The training simulator backend SHALL default to the CPU path. A GPU path MAY be selected only when a recorded benchmark demonstrates it outperforms CPU on the actual circuit and batch shape in use.

#### Scenario: CPU is the default

- **WHEN** training starts with no explicit backend override
- **THEN** the CPU simulator path is used and the choice is recorded

#### Scenario: GPU selected without benchmark evidence

- **WHEN** the GPU path is requested but no benchmark result for the current circuit and batch shape exists
- **THEN** the run refuses the GPU path, reports that benchmark evidence is required, and either falls back to CPU or exits according to configuration

#### Scenario: GPU unavailable on the host platform

- **WHEN** the GPU path is requested on a platform with no supported GPU simulator build
- **THEN** the run reports the platform limitation explicitly and does not fail with an opaque import error

### Requirement: Per-epoch evaluation and metric logging

Each epoch SHALL log training loss, training accuracy, validation accuracy, validation balanced accuracy, and validation ROC-AUC. Test-split data SHALL NOT be evaluated during training.

#### Scenario: Metrics logged per epoch

- **WHEN** an epoch completes
- **THEN** training loss, training accuracy, and validation accuracy are appended to a structured metrics log

#### Scenario: Threshold-free metrics logged

- **WHEN** an epoch completes
- **THEN** validation balanced accuracy and validation ROC-AUC are logged alongside validation accuracy, whichever metric drives model selection

#### Scenario: Test split untouched during training

- **WHEN** a training run completes
- **THEN** the access log shows zero reads of test-split samples between the first and last epoch

### Requirement: Model selection

The weights carried forward SHALL be those of the epoch with the best value of the configured validation selection metric — validation accuracy by default — not those of the final epoch. The selected epoch and the selection metric SHALL be recorded.

#### Scenario: Best-validation checkpoint promoted

- **WHEN** training finishes
- **THEN** the promoted weight artifact corresponds to the epoch with the highest value of the configured selection metric, and that epoch index and the metric's name are written to the run manifest

#### Scenario: Default selection unchanged

- **WHEN** no selection metric is configured
- **THEN** validation accuracy is used, as in the primary LC25000 run

#### Scenario: Unknown selection metric refused

- **WHEN** a selection metric other than accuracy, balanced accuracy, or ROC-AUC is configured
- **THEN** training fails with an error naming the configured value and the accepted ones

### Requirement: Imbalance-aware objective

Training SHALL support an optional class-weighted loss whose weights are inversely proportional to class frequency in the training split and normalised to mean 1. Class weighting SHALL be disabled by default.

#### Scenario: Disabled by default

- **WHEN** training starts with no class weighting configured
- **THEN** the loss is unweighted, and the recorded training configuration says so

#### Scenario: Constant optimum moved to the threshold

- **WHEN** class weighting is enabled with targets in `{-1, +1}`
- **THEN** the loss-minimising constant output is 0, the decision threshold, for any class ratio

#### Scenario: Loss scale preserved

- **WHEN** class weights are computed
- **THEN** they average to 1, so the loss scale and effective learning rate match an unweighted run

#### Scenario: Single-class split rejected

- **WHEN** class weighting is enabled and the training split contains only one class
- **THEN** training refuses to start, reporting the class counts
