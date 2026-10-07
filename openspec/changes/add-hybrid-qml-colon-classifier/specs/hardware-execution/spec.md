## Purpose

Governs submission of the trained circuit to real quantum processors, covering backend resolution, the matched mitigated/unmitigated experimental arms, provenance capture for every job, and the cost controls that prevent an unbounded spend of metered QPU time.

## ADDED Requirements

### Requirement: Programmatic backend resolution

The target processor SHALL be resolved at run time by querying the provider for available devices and selecting the least busy device matching the configured processor-family and minimum-qubit filters. Device names SHALL NOT be hardcoded in source.

#### Scenario: Backend resolved and recorded

- **WHEN** a hardware run begins
- **THEN** the resolved device name, its processor family, qubit count, and the timestamp of resolution are written to the run manifest before any job is submitted

#### Scenario: No matching backend

- **WHEN** no available device satisfies the configured filters
- **THEN** the run fails with an error listing the devices considered and the filter that excluded each, and submits no jobs

#### Scenario: Configured device name is unverified

- **WHEN** configuration pins a specific device name that the provider does not list for the account
- **THEN** the run fails before submission, reporting the requested name and the set of device names actually available

### Requirement: Calibration snapshot capture

For every hardware run the pipeline SHALL capture the backend's calibration data at submission time, including per-qubit readout error and two-qubit gate error for the qubits actually used.

#### Scenario: Calibration captured per run

- **WHEN** a hardware job is submitted
- **THEN** a calibration snapshot covering the physical qubits in the transpiled circuit's layout is persisted and linked to that job's identifier

#### Scenario: Calibration unavailable

- **WHEN** calibration data cannot be retrieved for the resolved backend
- **THEN** the run records the gap explicitly in the manifest and proceeds, so that downstream analysis can mark those results as lacking fidelity context

### Requirement: Matched mitigation arms

Hardware evaluation SHALL execute two arms over the identical circuit, parameters, input samples, and shot count: an unmitigated arm and an error-mitigated arm applying zero-noise extrapolation and gate twirling. The two arms SHALL be submitted close enough in time to share comparable device conditions.

#### Scenario: Both arms executed on identical inputs

- **WHEN** a hardware evaluation completes
- **THEN** the unmitigated and mitigated result sets cover the same sample identifiers with the same parameter values and shot count

#### Scenario: Arm configuration recorded

- **WHEN** each arm is submitted
- **THEN** its resilience configuration, shot count, and the options applied are recorded in the run manifest

#### Scenario: One arm fails

- **WHEN** one arm completes and the other fails or is cancelled
- **THEN** the surviving arm's results are retained and marked as unpaired, and comparison analysis refuses to report a mitigation lift from unpaired data

### Requirement: Job provenance

Every submitted job SHALL have its provider-assigned job identifier, submission timestamp, completion timestamp, and returned metadata persisted, so that any published number can be traced back to a specific execution.

#### Scenario: Job record persisted

- **WHEN** a job reaches a terminal state
- **THEN** its identifier, timestamps, backend name, and status are written to durable storage alongside the raw returned data

#### Scenario: Result traced to job

- **WHEN** any hardware-derived figure or table is regenerated
- **THEN** each contributing data point resolves to one or more recorded job identifiers

### Requirement: Cost accounting and budget ceiling

The pipeline SHALL track consumed QPU time per run and enforce a configured ceiling. Submission SHALL stop when the ceiling would be exceeded.

#### Scenario: Usage recorded per job

- **WHEN** a job completes
- **THEN** the QPU time it consumed is recorded and added to the run's cumulative total

#### Scenario: Ceiling would be exceeded

- **WHEN** the estimated cost of the next submission would push cumulative usage past the configured ceiling
- **THEN** that submission is withheld, the run reports the remaining work, and already-collected results are preserved

#### Scenario: Cost estimate before large submissions

- **WHEN** a batch of jobs is about to be submitted
- **THEN** an estimated QPU-time cost for that batch is computed and logged before submission begins

### Requirement: Hardware evaluation scope is bounded and unbiased

Hardware evaluation SHALL run against a defined subset of the test split when full-test-set execution exceeds the budget. That subset SHALL be drawn by a recorded, seeded procedure preserving class balance, and SHALL be fixed before any hardware results are seen.

#### Scenario: Subset drawn and frozen

- **WHEN** the hardware evaluation subset is selected
- **THEN** its sample identifiers, seed, and class balance are recorded before the first hardware job is submitted

#### Scenario: Subset drawn only from test split

- **WHEN** the hardware evaluation subset is selected
- **THEN** every selected sample belongs to the test split, and no sample's prototype group appears in the training or validation splits

#### Scenario: Subset changed after results seen

- **WHEN** a run attempts to alter the recorded evaluation subset after hardware results exist for it
- **THEN** the change is rejected, preserving the pre-registered scope
