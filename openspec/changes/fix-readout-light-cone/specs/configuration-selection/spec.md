## Purpose

Keeps the choice of model configuration from leaking information out of the test split, so that a reported test result remains an honest estimate even after earlier rounds of the same study have read that split.

## ADDED Requirements

### Requirement: Selection rules declared before results

The candidate configurations, the screening procedure, the selection metric, and the tie-break rule SHALL be recorded, with a timestamp, before any result under them is produced.

#### Scenario: Rules predate results

- **WHEN** a selection is made
- **THEN** the recorded selection rules carry a timestamp earlier than the first screening result they govern

### Requirement: Selection uses validation data only

Configurations SHALL be compared and selected using validation-split data only. The test split SHALL NOT be read during screening or selection.

#### Scenario: Test split untouched during screening

- **WHEN** a screening sweep completes
- **THEN** the access record shows zero test-split reads across every screened configuration

#### Scenario: Selection is reproducible from the record

- **WHEN** the selection record is re-evaluated against the recorded screening results and declared rules
- **THEN** it yields the same selected configuration

### Requirement: One test evaluation per selected model

Each selected model SHALL be evaluated on its test split exactly once, and that evaluation SHALL be the one reported.

#### Scenario: Second evaluation refused

- **WHEN** a test evaluation is requested for a selected model that already has a recorded test evaluation
- **THEN** the request is refused unless explicitly forced, and a forced re-evaluation is recorded as such

### Requirement: Earlier test reads disclosed

Any result on a test split that was read in an earlier round SHALL be reported together with a statement of those earlier reads and of what the new configuration was selected on.

#### Scenario: Prior reads stated

- **WHEN** a round-2 test result is reported for a dataset whose test split was read in round 1
- **THEN** the report states that the split was read before and that the round-2 configuration was selected on validation data and data-independent circuit analysis only
