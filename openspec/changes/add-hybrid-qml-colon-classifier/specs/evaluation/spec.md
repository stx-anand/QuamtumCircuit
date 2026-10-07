## Purpose

Defines how the study measures and compares performance — the classical control arms the quantum model is judged against, the metrics reported, and the statistical treatment that turns raw accuracy differences into claims a reviewer can check.

## ADDED Requirements

### Requirement: Matched classical baselines

The study SHALL evaluate at least three classical baseline classifiers on the identical 8-dimensional scaled features and the identical prototype-group split used by the quantum model. Baselines SHALL be reported in every comparison table alongside the quantum results.

#### Scenario: Baselines share inputs and split

- **WHEN** baseline classifiers are trained
- **THEN** each consumes the same feature artifact hash and the same split manifest hash as the quantum model

#### Scenario: Baselines reported with the quantum model

- **WHEN** any headline results table is generated
- **THEN** it contains a row for each baseline and for the quantum model, computed on the same test samples

#### Scenario: Baseline outperforms the quantum model

- **WHEN** a classical baseline achieves higher test accuracy than the quantum model
- **THEN** that outcome is reported plainly in the results table without omission or reframing

### Requirement: Reported metric set

For every arm the study SHALL report accuracy, balanced accuracy, precision, recall, F1, and area under the ROC curve, each with a confidence interval, together with the confusion matrix and the number of samples the metric was computed over.

#### Scenario: Full metric set emitted

- **WHEN** an arm is evaluated
- **THEN** all listed metrics, their confidence intervals, the confusion matrix, and the sample count are recorded

#### Scenario: Small-sample metrics flagged

- **WHEN** a metric is computed over fewer than 100 samples
- **THEN** the reported value carries an explicit small-sample flag alongside its confidence interval

### Requirement: Ideal versus hardware comparison

The study SHALL compare, sample by sample, the expectation values produced by ideal simulation against those produced by unmitigated and mitigated hardware execution over the same evaluation subset.

#### Scenario: Per-sample comparison produced

- **WHEN** hardware results and ideal simulation results exist for the same evaluation subset
- **THEN** a per-sample table of ideal, unmitigated, and mitigated expectation values is produced, along with the deviation of each hardware value from the ideal value

#### Scenario: Accuracy recovery quantified

- **WHEN** the mitigation comparison is computed
- **THEN** it reports accuracy for the ideal, unmitigated, and mitigated arms, and the change in accuracy attributable to mitigation with a confidence interval

#### Scenario: Comparison over unpaired arms refused

- **WHEN** the unmitigated and mitigated arms do not cover an identical sample set
- **THEN** the comparison reports the discrepancy and declines to state a mitigation lift

### Requirement: Statistical significance of arm differences

Differences in accuracy between arms SHALL be accompanied by a significance assessment appropriate to paired predictions on a shared sample set. A difference that is not statistically distinguishable from zero SHALL be reported as such.

#### Scenario: Paired significance test applied

- **WHEN** two arms are compared on the same evaluation samples
- **THEN** a paired significance test is applied and its statistic and p-value are recorded with the comparison

#### Scenario: Inconclusive difference

- **WHEN** the significance assessment does not distinguish the difference from zero at the pre-declared threshold
- **THEN** the result is labelled inconclusive in generated tables and prose, rather than reported as an improvement

### Requirement: Transpilation impact analysis

The study SHALL quantify how AI-assisted transpilation changed circuit depth and two-qubit gate count relative to conventional transpilation, and relate those changes to measured hardware accuracy.

#### Scenario: Depth and gate deltas reported

- **WHEN** transpilation analysis runs
- **THEN** it reports depth and two-qubit gate count for the conventional and AI-assisted arms and the relative change between them

#### Scenario: Fidelity relationship examined

- **WHEN** hardware results exist for circuits from both transpilation arms
- **THEN** the analysis reports measured accuracy per arm alongside the expected circuit fidelity implied by the calibration snapshot, and states whether observed accuracy tracked the predicted ordering

#### Scenario: Insufficient arms for correlation

- **WHEN** hardware results exist for only one transpilation arm
- **THEN** the analysis reports the single arm's metrics and explicitly states that no comparison was possible

### Requirement: Pre-declared analysis plan

The set of arms, primary metric, and significance threshold SHALL be recorded before hardware results are analyzed. Analyses added afterwards SHALL be labelled exploratory.

#### Scenario: Plan recorded before analysis

- **WHEN** the analysis stage first runs against hardware data
- **THEN** it verifies a pre-declared plan exists with a recorded timestamp preceding the earliest hardware job completion, and fails if it does not

#### Scenario: Post-hoc analysis labelled

- **WHEN** an analysis not present in the pre-declared plan is produced
- **THEN** its outputs are labelled exploratory wherever they appear

### Requirement: External validation analysis

The study SHALL evaluate the classical and quantum arms on an external cohort's test split under a decision rule declared before external features exist, and SHALL report the transfer from validation to test for every arm on every dataset.

#### Scenario: Pre-declared go/no-go gate

- **WHEN** the classical baselines are evaluated on the external test split
- **THEN** the best arm's balanced accuracy is compared against a threshold recorded in source before external features were extracted; quantum training on the external cohort proceeds only on a pass, and a fail is recorded as a decision artifact and exits distinctly from an error

#### Scenario: Metrics of record under class imbalance

- **WHEN** an external test split is class-imbalanced
- **THEN** balanced accuracy and ROC-AUC are reported alongside accuracy, together with the majority-class rate

#### Scenario: Quantum ranking reported with an interval

- **WHEN** a quantum arm is evaluated on the external test split
- **THEN** its ROC-AUC is reported with a bootstrap confidence interval and the fraction of resamples falling below 0.5

#### Scenario: Threshold calibrated on validation only

- **WHEN** a calibrated decision threshold is reported
- **THEN** it was chosen on the validation split and applied unchanged to test, and the result under the pre-declared threshold is reported alongside it

#### Scenario: Transfer reported for every arm

- **WHEN** external evaluation completes
- **THEN** validation and test ROC-AUC are reported for every arm on both datasets, with the per-component covariate shift between training and each evaluated split in units of training standard deviation

#### Scenario: Inversion distinguished from chance

- **WHEN** a test ROC-AUC confidence interval lies entirely below 0.5
- **THEN** the result is reported as an inverted ranking, distinct from an interval that contains 0.5

#### Scenario: Bootstrap unit stated truthfully

- **WHEN** confidence intervals are reported
- **THEN** the stated resampling unit is the one actually used: prototype groups where groups have several members, images where every image is its own group

#### Scenario: Diagnostic test reads disclosed

- **WHEN** a test split is read for diagnosis before an arm's final evaluation
- **THEN** the read and its timing are disclosed with the results, and no configuration specified afterwards is reported as pre-declared
