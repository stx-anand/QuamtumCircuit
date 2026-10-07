## Purpose

Makes visible which parts of a quantum model can actually influence its measured output, so that a readout which cannot see some of its inputs is detected before training rather than discovered after a result has been reported.

## ADDED Requirements

### Requirement: Coverage analysis of a model configuration

For any model configuration, the system SHALL determine which input features, which trainable weights, and which two-qubit gates can change the expectation value of the configured observable. The determination SHALL be exact up to floating-point tolerance and SHALL NOT depend on any dataset.

#### Scenario: Inert inputs identified

- **WHEN** coverage is analysed for a configuration whose observable cannot depend on some input features
- **THEN** the analysis lists exactly the features that can affect the output and the features that cannot

#### Scenario: Inert weights and gates identified

- **WHEN** coverage is analysed
- **THEN** it reports the number and identity of trainable weights and two-qubit gates that can affect the output, alongside the totals in the circuit

#### Scenario: Analysis is data-independent

- **WHEN** coverage is analysed twice for the same configuration
- **THEN** both analyses report identical feature, weight, and gate sets, without reading any dataset

### Requirement: Coverage recorded with every trained model

Every trained model SHALL be recorded together with its coverage analysis.

#### Scenario: Coverage written at training time

- **WHEN** a training run starts
- **THEN** the covered features, live weight count, and live two-qubit gate count are written to the run record before the first epoch

### Requirement: Incomplete coverage requires an explicit opt-in

Training SHALL refuse a configuration whose observable cannot depend on every input feature, unless incomplete coverage has been explicitly permitted for that run.

#### Scenario: Incomplete coverage refused by default

- **WHEN** training is started with a configuration whose observable cannot depend on every input feature, without permission for incomplete coverage
- **THEN** training refuses to start and reports which features the observable cannot see

#### Scenario: Deliberate reproduction of an incomplete readout

- **WHEN** incomplete coverage is explicitly permitted, for example to reproduce an earlier result
- **THEN** training proceeds, and the run record states that coverage was incomplete and which features were unseen
