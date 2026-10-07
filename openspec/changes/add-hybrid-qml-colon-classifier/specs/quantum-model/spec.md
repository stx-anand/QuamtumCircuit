## Purpose

Defines the 8-qubit variational circuit that encodes classical features into quantum states and produces a differentiable expectation value for binary classification, together with the transpilation contract that prepares that circuit for execution on heavy-hex hardware.

## ADDED Requirements

### Requirement: Circuit width matches feature dimensionality

The quantum model SHALL use exactly 8 qubits, one per input feature component. A mismatch between the feature vector width and the circuit width SHALL be rejected at construction time.

#### Scenario: Model constructed with matching width

- **WHEN** the model is constructed against a feature set of width 8
- **THEN** construction succeeds and the resulting circuit reports 8 qubits

#### Scenario: Feature width mismatch

- **WHEN** the model is constructed against a feature set whose width is not 8
- **THEN** construction fails with an error stating both the expected and observed width, and no circuit is returned

### Requirement: Data encoding and trainable ansatz

The circuit SHALL consist of a data-encoding stage whose parameters are bound to input features, followed by a trainable stage whose parameters are the model weights. The two parameter sets SHALL be separately addressable, so that inputs and weights can be bound independently.

#### Scenario: Parameter sets are disjoint and addressable

- **WHEN** the composed circuit is inspected
- **THEN** it exposes an input parameter set of size 8 and a weight parameter set disjoint from it, and neither set is empty

#### Scenario: Encoding consumes features in fixed order

- **WHEN** the same feature vector is bound twice in separate sessions
- **THEN** the resulting bound circuits are identical, confirming a stable, documented feature-to-parameter ordering

### Requirement: Observable and output semantics

The model SHALL produce a single real-valued expectation value per input sample, derived from a Pauli-Z-based observable. The mapping from that expectation value to a class decision SHALL be explicit and recorded, including the decision threshold.

#### Scenario: Single scalar output per sample

- **WHEN** a batch of N feature vectors is evaluated
- **THEN** the model returns exactly N real values, each within the closed interval `[-1, 1]`

#### Scenario: Threshold is explicit

- **WHEN** expectation values are converted to class predictions
- **THEN** the decision threshold used is read from configuration and recorded in the run manifest, and is not hardcoded at the call site

### Requirement: Gradient support enabled

The model SHALL expose gradients with respect to both its weight parameters and its input parameters, so that it can be composed with upstream classical layers.

#### Scenario: Input gradients available

- **WHEN** a backward pass is requested through the quantum model
- **THEN** gradients are returned for both weights and inputs, with finite values and shapes matching their respective parameter sets

#### Scenario: Gradient correctness verified

- **WHEN** analytic gradients are compared against a finite-difference approximation on a small random sample
- **THEN** the maximum absolute deviation is below a documented tolerance

### Requirement: Hardware transpilation

Before hardware execution the circuit SHALL be transpiled to the target backend's native gate set and coupling map. The pipeline SHALL produce both an AI-assisted transpilation and a conventional preset-pass-manager transpilation of the same circuit, so that the two can be compared.

#### Scenario: Both transpilation arms produced

- **WHEN** transpilation runs for a resolved backend
- **THEN** two transpiled circuits are emitted — one AI-assisted, one conventional — each valid against that backend's coupling map and basis gates

#### Scenario: Depth and gate counts recorded

- **WHEN** each transpiled circuit is emitted
- **THEN** its depth, total gate count, and two-qubit gate count are recorded in the run manifest alongside the same metrics for the untranspiled circuit

#### Scenario: Transpilation service unavailable

- **WHEN** the AI transpilation service is unreachable or returns an error
- **THEN** the pipeline records the failure, continues with the conventional arm, and marks the AI arm as unavailable rather than aborting the run

#### Scenario: Transpiled circuit preserves semantics

- **WHEN** a transpiled circuit is evaluated on an ideal simulator with fixed parameters
- **THEN** its expectation value matches the untranspiled circuit's expectation value within a documented numerical tolerance
