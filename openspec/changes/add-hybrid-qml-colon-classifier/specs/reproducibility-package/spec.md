## Purpose

Ensures the study ships as something a reviewer or a stranger can re-run: a pinned environment, a complete artifact manifest, and a regeneration path that rebuilds every figure and table in the manuscript from recorded data rather than from memory.

## ADDED Requirements

### Requirement: Pinned environment specification

The repository SHALL declare fully pinned versions for every runtime dependency, including the Python version and the quantum, machine-learning, and numerical libraries. Platform-specific dependencies SHALL be marked with the platforms they apply to.

#### Scenario: Environment reconstructible

- **WHEN** the environment specification is installed on a clean machine of a supported platform
- **THEN** installation completes without unpinned resolution, and a version check reports versions matching the specification exactly

#### Scenario: Platform-restricted dependency declared

- **WHEN** a dependency is unavailable on a supported development platform
- **THEN** the specification marks it optional with its platform constraint, and the core pipeline installs and runs without it

### Requirement: One-command regeneration of published outputs

Every figure and table appearing in the manuscript SHALL be regenerable by a single documented command operating solely on recorded artifacts, without re-running training or re-submitting hardware jobs.

#### Scenario: Full regeneration from artifacts

- **WHEN** the regeneration command runs against a complete artifact set
- **THEN** every manuscript figure and table is produced, and each output names the artifacts it was built from

#### Scenario: Missing artifact

- **WHEN** the regeneration command runs against an incomplete artifact set
- **THEN** it reports precisely which artifacts are missing and which outputs depend on them, and produces no partially-sourced figure

#### Scenario: Regeneration is stable

- **WHEN** regeneration runs twice against the same artifact set
- **THEN** the numeric content of every generated table is identical

### Requirement: Artifact manifest completeness

The repository SHALL maintain a manifest enumerating every artifact in the study — features, splits, checkpoints, transpiled circuits, hardware results, and calibration snapshots — with content hashes and provenance links.

#### Scenario: Manifest covers all artifacts

- **WHEN** the manifest is validated against the artifact store
- **THEN** every stored artifact has a manifest entry and every manifest entry resolves to a stored artifact

#### Scenario: Tampered artifact detected

- **WHEN** an artifact's content no longer matches its recorded hash
- **THEN** validation fails and names the artifact and the stage that produced it

#### Scenario: Records namespaced by dataset and arm

- **WHEN** more than one dataset or experimental arm records into the same manifest
- **THEN** every entry and artifact name carries a dataset- or arm-specific prefix, and recording one arm never overwrites or orphans another arm's records

### Requirement: Claims are traceable to evidence

Each quantitative claim in the manuscript SHALL be traceable to the specific generated output and underlying artifacts that support it.

#### Scenario: Claim resolves to evidence

- **WHEN** a quantitative claim in the manuscript is checked
- **THEN** it resolves to a named generated table or figure, which in turn resolves to recorded artifacts and, for hardware numbers, to provider job identifiers

#### Scenario: Unsupported claim detected

- **WHEN** a quantitative claim has no traceable generated output
- **THEN** the traceability check fails and identifies the claim

### Requirement: Reported limitations

The manuscript SHALL state the study's methodological limitations explicitly, including the dataset's augmentation-derived structure and the reduced number of independent prototypes it implies, the bounded hardware evaluation subset, and the scope of what the results do and do not demonstrate. Where an external cohort is evaluated, the limitations SHALL also state any limit on patient-level grouping and any unresolved cause of a failure to transfer.

#### Scenario: Limitations section present

- **WHEN** the manuscript is assembled
- **THEN** it contains a limitations section covering dataset provenance and effective independent sample count, hardware evaluation scope, and the boundary of the claims made

#### Scenario: External limitations stated

- **WHEN** the manuscript reports an external-validation result
- **THEN** its limitations section states whether patient-level grouping was possible within each archive and, for any arm that failed to transfer, which explanations were excluded and which remain open

#### Scenario: No unsupported advantage claim

- **WHEN** the manuscript is reviewed against its own results tables
- **THEN** it makes no claim of advantage over a classical baseline that the recorded statistical comparison does not support

### Requirement: Credential hygiene

Provider credentials SHALL be supplied through the environment or an ignored local configuration file and SHALL NOT appear in committed files, manifests, logs, or generated outputs.

#### Scenario: No credentials committed

- **WHEN** the repository contents are scanned
- **THEN** no provider API key, token, or instance credential is found in tracked files

#### Scenario: Credentials absent at run time

- **WHEN** a stage requiring provider access runs without configured credentials
- **THEN** it fails with a message naming the expected configuration source, and does not echo any partial credential value

#### Scenario: Logs redact credentials

- **WHEN** a run writes logs or a manifest containing provider configuration
- **THEN** credential values are redacted in the written output
