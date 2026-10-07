## Purpose

Turns the raw LC25000 colon histopathology images into an 8-dimensional, quantum-encodable feature set with a leakage-free train/validation/test split, so that every downstream accuracy number reflects generalization to unseen tissue rather than memorization of augmented duplicates.

## ADDED Requirements

### Requirement: Colon subset selection

The pipeline SHALL operate on exactly the two colon classes of LC25000 — colon adenocarcinoma and colon benign tissue — and SHALL exclude all lung classes. The resulting working set SHALL contain 10,000 images, 5,000 per class.

#### Scenario: Correct subset assembled

- **WHEN** the ingestion stage completes against a valid LC25000 source directory
- **THEN** the working set contains exactly 10,000 image records, 5,000 labelled adenocarcinoma and 5,000 labelled benign, and zero records originating from a lung class directory

#### Scenario: Source directory incomplete

- **WHEN** the ingestion stage finds fewer than 5,000 images in either colon class directory
- **THEN** the stage fails with an error naming the class and the observed count, and produces no partial feature artifacts

### Requirement: Prototype group recovery

Every image in the working set SHALL be assigned a prototype group identifier that maps it back to the source tissue image it was augmented from. LC25000's 10,000 colon images derive from 500 source images, so the assignment SHALL yield 500 distinct groups with approximately 20 members each.

#### Scenario: Group assignment covers all images

- **WHEN** prototype group recovery completes
- **THEN** every one of the 10,000 image records carries exactly one group identifier, and no group identifier spans both class labels

#### Scenario: Group count deviates from expectation

- **WHEN** group recovery produces a number of groups outside the range 450–550, or any group whose member count exceeds 60
- **THEN** the stage fails with a diagnostic report of the group size distribution rather than emitting a split

#### Scenario: Over-split prototypes are surfaced

- **WHEN** group recovery produces groups with fewer than 5 members
- **THEN** their count and identifiers are recorded in the run manifest and a warning is surfaced, without failing the stage

Rationale for the asymmetry: an over-merged group keeps correlated images on the
same side of the split, costing statistical efficiency but never leaking. An
over-split prototype places correlated images on both sides, which is the error
that inflates accuracy. The ceiling therefore fails, while small groups warn and
are recorded for audit.

#### Scenario: Grouping evidence is recorded

- **WHEN** group recovery completes
- **THEN** the method used to establish grouping and its validation evidence are written to the run manifest, so a reviewer can audit how prototypes were identified

### Requirement: Leakage-free splitting

The train, validation, and test splits SHALL be disjoint at the prototype-group level: no prototype group may contribute images to more than one split. Splitting SHALL be deterministic given a recorded seed, and the resulting split SHALL be persisted as a manifest and treated as immutable for the remainder of the study.

#### Scenario: No group spans splits

- **WHEN** the split manifest is generated
- **THEN** the intersection of prototype group identifiers between any two of the train, validation, and test splits is empty

#### Scenario: Split is reproducible

- **WHEN** splitting is run twice with the same seed and the same working set
- **THEN** both runs produce byte-identical split manifests

#### Scenario: Class balance preserved

- **WHEN** the split manifest is generated
- **THEN** each split's class ratio is within 5 percentage points of the 50/50 ratio of the full working set

#### Scenario: Attempt to reuse a stale split

- **WHEN** a downstream stage loads a split manifest whose recorded working-set hash does not match the current feature artifacts
- **THEN** that stage refuses to run and reports the mismatch

### Requirement: Feature extraction and reduction

The pipeline SHALL transform each image into an 8-dimensional feature vector by extracting a dense representation from a pre-trained vision network with its classification head removed, then reducing dimensionality to 8 components. The reduction transform SHALL be fitted on training-split data only.

#### Scenario: Output dimensionality

- **WHEN** feature extraction and reduction complete
- **THEN** the emitted feature array has shape (10000, 8) and the label array has shape (10000,)

#### Scenario: Reduction fitted without test contamination

- **WHEN** the dimensionality reduction transform is fitted
- **THEN** it is fitted exclusively on feature vectors belonging to the training split, and the same fitted transform is applied unchanged to validation and test data

#### Scenario: Explained variance reported

- **WHEN** reduction completes
- **THEN** the proportion of variance retained by the 8 components is recorded in the run manifest

### Requirement: Quantum encoding range guarantee

All emitted feature values SHALL lie within the closed interval `[0, π]`. The scaling transform SHALL be fitted on training-split data only, and values outside the interval after transformation SHALL be clipped to the boundary rather than silently wrapped.

#### Scenario: All values in range

- **WHEN** the final feature artifact is written
- **THEN** the minimum value across the array is greater than or equal to 0 and the maximum is less than or equal to π

#### Scenario: Out-of-range value from unseen data

- **WHEN** a validation or test feature value falls outside `[0, π]` after applying the training-fitted scaler
- **THEN** the value is clipped to the nearest boundary and the count of clipped values is recorded in the run manifest

### Requirement: Artifact provenance

Every emitted artifact SHALL be accompanied by a manifest recording the content hash of the artifact, the random seeds used, the version of each stage that produced it, and the identifier of the upstream artifact it derives from.

#### Scenario: Manifest written alongside artifacts

- **WHEN** any pipeline stage writes an artifact
- **THEN** a manifest entry is written containing the artifact hash, seed, stage version, and upstream artifact identifier

#### Scenario: Provenance chain is verifiable

- **WHEN** a verification command is run against a complete set of artifacts
- **THEN** it confirms every artifact's recorded hash matches its content and every declared upstream reference resolves, or reports the first break in the chain

### Requirement: External validation dataset

The pipeline SHALL support an external-validation cohort, ingested through a separate data layer that reuses the feature extraction and reduction stages unchanged. For NCT-CRC, the training pool SHALL be the `TUM` and `NORM` classes of `NCT-CRC-HE-100K`, and the test split SHALL be exactly the `TUM` and `NORM` classes of `CRC-VAL-HE-7K`, with label codes matching the primary dataset (normal 0, tumour 1). The LC25000-specific counts, prototype-group range, and 50/50 balance requirements above do not apply to this cohort.

#### Scenario: Archive integrity verified before use

- **WHEN** an external archive is fetched, including when it is already present on disk
- **THEN** its MD5 digest is compared against the published value, and a mismatch fails the fetch stage

#### Scenario: Counts verified against the archive

- **WHEN** external ingestion runs in strict mode
- **THEN** per-class image counts are compared against expected counts recorded from the archive itself, and any disagreement fails the stage naming the class and both counts

#### Scenario: Test split fixed by the distribution

- **WHEN** the external split is built or validated
- **THEN** the test split contains exactly the published test archive's images, and a split manifest in which any test image is missing, substituted, or moved into train or validation is rejected

#### Scenario: Validation carved from the training pool

- **WHEN** the external split is built
- **THEN** validation images are drawn only from the training archive, stratified by class and seeded, and train and validation together cover the training pool exactly

#### Scenario: Absent patient grouping recorded

- **WHEN** no patient identifiers are available within an archive
- **THEN** each image is assigned its own group, and the split manifest's grouping method states that patient-level grouping was not possible

#### Scenario: Transforms fitted on the external training split only

- **WHEN** external features are reduced and scaled
- **THEN** the dimensionality reduction and scaling transforms are fitted on the external training split only, and no fitted parameter is shared with the primary dataset

#### Scenario: Primary artifacts untouched

- **WHEN** the external pipeline writes artifacts
- **THEN** they are written under a separate artifact directory and manifest namespace, and no primary-dataset artifact or manifest record is modified
