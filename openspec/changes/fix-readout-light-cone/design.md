## Context

See `proposal.md` — Why. Pre-registered **2026-10-07, before any round-2 result
exists**. Everything below that decides what gets reported — candidates,
screening, selection rule, tie-break, interpretation — is fixed here and must not
be revised after round-2 numbers are seen; any deviation is recorded as one.

Round 1 (`add-hybrid-qml-colon-classifier`): RY angle encoding with
`feature_map_reps=1`; `RealAmplitudes(reps=2)` with linear entanglement; `Z` on
qubit 0; MSE against targets `{-1, +1}`; Adam at lr 0.2; 20 epochs of 2,000
subsampled rows, batch 32; seed 20260816. The ResNet18 → PCA(8) → `[0, π]`
features for both datasets are recorded and are **reused unchanged** — this
change touches the circuit and its training only.

Measured coverage of the candidates (data-independent; random weights; a feature,
weight or gate counts as live when perturbing it moves `<Z>` by more than 1e-9):

| encoding reps | ansatz reps | readout | features seen | live weights | CX | depth |
|---|---|---|---|---|---|---|
| 1 | 2 | qubit 0 (round 1) | 0, 1, 2 | 6 / 24 | 14 | 13 |
| 1 | 1 | qubit 7 | all 8 | 9 / 16 | 7 | 10 |
| 1 | 2 | qubit 7 | all 8 | 17 / 24 | 14 | 13 |
| 1 | 3 | qubit 7 | all 8 | 25 / 32 | 21 | 16 |
| 2 | 1 | qubit 7 | all 8 | 9 / 16 | 14 | 13 |
| 2 | 2 | qubit 7 | all 8 | 17 / 24 | 21 | 16 |
| 2 | 3 | qubit 7 | all 8 | 25 / 32 | 28 | 19 |

Of the round-1 architecture's readouts, qubits 0–4 see 3–7 features and
qubits 5–7 see all 8.

## Goals / Non-Goals

**Goals:**

- Separate the three explanations left open by round 1 — missing information,
  brittleness under covariate shift, and trainability — with one experiment
  whose interpretation is fixed in advance.
- Leave every round-1 result reproducible and reported.

**Non-Goals:**

- Tuning learning rate, epochs, batch size, loss, or features. Each added search
  dimension is another forking path; only the readout and the reps are searched,
  because only they were confounded by the light cone.
- Selecting anything on test data.
- Additional IBM accounts to exceed the per-account allowance.

## Decisions

### R1: Readout on qubit 7, declared rather than searched

**Decision.** Round 2 measures `Z` on qubit 7, the last qubit of the ladder.

**Why.** A CX passes `Z` from target to control, and in the Heisenberg picture
the ladder's gates are undone last-first — the same direction — so `Z_7` reaches
every qubit within a single entangling layer. Qubits 5, 6 and 7 all see all eight
features at `ansatz_reps=2`; qubit 7 has the most live weights (17, tied with
qubit 6) and is the simplest rule to state. Searching over 5/6/7 would add a
selection step with no mechanism behind it.

**Alternatives rejected.** *Sum of `Z` over all qubits* — also full coverage, but
changes the observable family, not just its position; D4's single-qubit
rationale is kept. *Deeper ansatz at qubit 0* — `ansatz_reps=3` still sees only
4 features and costs 21 CX. *Reverse the ladder* — equivalent to moving the
readout, with more code.

**Trade-off accepted.** At qubit 0 only 3 of 14 CX gates affected the output, so
hardware noise on the other 11 could not reach it. At qubit 7 all 14 do. Expect
worse ideal-vs-hardware agreement; measure it rather than avoid it.

### R2: Two screening stages, on validation only

Settings for every screening run: identical to round 1 except `epochs=3`,
`selection_metric="roc_auc"`, and the objective in R4. Seed 20260816. Screening
records validation ROC-AUC at every epoch; the screening score of a run is its
best epoch's validation ROC-AUC.

- **Stage A — coverage dose-response (mechanism; not used for selection).**
  `feature_map_reps=1`, `ansatz_reps=2`, readout on each of qubits 0–7, both
  datasets. Pre-declared prediction: on NCT-CRC, validation ROC-AUC rises with
  the number of features covered, substantially from qubit 0 to qubits 5–7; on
  LC25000 it is roughly flat, since three components already carry 0.993.
- **Stage B — selection.** Readout on qubit 7, `feature_map_reps ∈ {1, 2}` ×
  `ansatz_reps ∈ {1, 2, 3}`: six configurations per dataset. The configuration
  `(1, 2, qubit 7)` is shared with stage A, and its stage-A run is reused.

**Why short screens.** Round 1 reached its best-validation band within the first
few epochs on both datasets. A three-epoch screen is a coarse ranking; R3's tie
band and the full final run absorb its noise.

### R3: Selection rule

Per dataset, among the six stage-B configurations: take the highest screening
score. Every configuration within **0.005** of it is tied; among tied
configurations choose the fewest two-qubit gates, then the fewest weights, then
the lower `feature_map_reps`. The rule is deterministic and is recorded with the
scores it was applied to.

### R4: Objective

`class_weighted=True` when the training split's majority-class fraction differs
from 0.5 by more than 0.05; otherwise unweighted. NCT-CRC (0.625) is weighted;
LC25000 (about 0.50) is not. The rule follows from the loss analysis in D13 — the
unweighted constant optimum `2p − 1` — and from no test result.

### R5: Final training

The selected configuration per dataset: 20 epochs, all other hyperparameters as
round 1, epoch promoted on validation ROC-AUC, coverage asserted complete before
the first epoch.

### R6: Test evaluation, once

Each final model is evaluated on its dataset's test split exactly once: ROC-AUC
with a 2,000-resample bootstrap interval and `P(AUC < 0.5)`; accuracy and
balanced accuracy under the pre-declared `<Z> > 0` rule and under a threshold
calibrated on validation. LC25000 intervals resample prototype groups (D7);
NCT-CRC intervals resample images. A second evaluation is refused unless forced.

**Disclosure attached to both results:** each test split was read in round 1;
round 2's configuration was selected on validation data and data-independent
circuit analysis only.

### R7: Interpretation, fixed in advance

NCT-CRC, final round-2 model:

| validation AUC | test AUC | reading |
|---|---|---|
| ≥ 0.95 | ≥ 0.90 | round 1's failure is attributable to the readout: the circuit transfers once it can see its inputs |
| ≥ 0.95 | ≤ 0.60 | the circuit fails to transfer *with* full information — evidence for brittleness under covariate shift |
| < 0.90 | any | the circuit cannot fit this cohort even with full coverage — a trainability limit, not an information one |
| other | other | reported as intermediate; no reading forced onto it |

LC25000: expected to match round 1 within 0.01 validation AUC; anything else is
reported.

### R8: Round-1 mechanism control (exploratory)

Pre-registered during exploration, before its result existed. On the NCT-CRC
test split, using round-1 features: logistic regression (`max_iter=5000`,
defaults otherwise) fitted on the training split, on (a) components 0–2 and (b)
the 27 products over `i ∈ {0, 1, 2}` of `{1, sin x_i, cos x_i}`, the round-1
circuit's exact function class.

| (a) linear, components 0–2 | (b) circuit function class | reading |
|---|---|---|
| near or below chance | near or below chance | components 0–2 do not transfer: round 1 failed on information and shift, not on anything quantum |
| holds near its validation AUC | collapses or inverts | the periodic function family is itself brittle under shift — the encoding, not the hardware model |
| holds | holds | the information was there; round 1's particular constrained solution failed |

Labelled exploratory wherever it appears.

### R9: Weights carry their configuration; defaults do not move

Every weights file gets a sidecar `<name>.config.json` with the full model
configuration, mirrored into its provenance entry. Every evaluator — external
evaluation, transfer analysis, shot noise, hardware — builds the circuit from the
sidecar. Weights without one were produced under round 1's configuration, which
is used and reported as *inferred*. `ModelConfig`'s defaults stay at round 1's
values, so nothing evaluated before this change can change meaning.

**Alternative rejected.** *Change the default readout to qubit 7.* Every
evaluator that calls `ModelConfig()` would then score round-1 weights with a
different circuit, with no error raised.

### R10: Coverage analysis and the guard

Perturbation analysis over three independent random weight draws: a feature,
weight or CX is live if perturbing it moves `<Z>` by more than 1e-9 under any
draw. Structural zeros hold for every weight setting, and non-zero dependence is
generic, so the result is exact with probability one. It is validated against
the hand derivation (qubit 0: features {0, 1, 2}, 6 weights, 3 CX). The study's
training stage (`training.pipeline`, which every recorded model passes through)
refuses an incomplete readout unless `allow_incomplete_coverage` is set, and
records the full analysis. The library-level optimisation loop stays unguarded,
so its unit tests need not pay for the analysis on every call. Reproducing
round 1 sets the flag explicitly.

### R11: Hardware, within one account's allowance

Gated on a valid API key; if absent, hardware tasks are recorded as blocked and
nothing else waits for them. Priority under the existing cost gate, against a
600 s ceiling:

1. LC25000 round-2 model, resilience 0, the frozen 100-sample subset
2. NCT-CRC round-2 model, resilience 0, a new frozen 100-sample class-balanced
   subset drawn from its test split, recorded before submission
3. LC25000 round-2 model, resilience 2

Dry run first. A hardware analysis plan is written before the first job, as the
round-1 campaign required.

**Outcome (2026-10-07).** Arms 1 and 2 ran on `ibm_kingston` (110 s each). Arm 3
was withheld: estimate 606 s against a 365 s ceiling.

**Amendment, 2026-10-08 12:30 UTC — declared before any round-2 mitigated job.**

1. *Cost gate.* The estimate applied the 1.3 safety factor twice for resilience
   2 (to the seconds per shot and to the multiplier), so it read 606 s for an arm
   measured at 357 s. Arm 3 could never pass on a 600 s allowance. Now applied
   once: 467 s (cost stage version 2).
2. *Arm 4 added:* NCT-CRC round-2 model, resilience 2, on its frozen subset.
3. *Accounts.* A team member's own IBM account (profile `teammate`) may run arms
   for this project. Allowances are never pooled: each account has its own
   ledger and a ceiling from its own live remaining allowance, and every arm
   records the account that ran it.
4. *Device.* Mitigated arms are pinned to `ibm_kingston`, where their
   unmitigated pairs ran. They run on later dates than those pairs; calibration
   drift is a confound, reported and not corrected.
5. *Mitigation addendum* to the analysis plan, written once before the first
   mitigated job. Its hypotheses are:
   - resilience 2 reduces mean |hardware − ideal| (round 1: 0.0282 → 0.0182);
   - the absolute reduction is larger than round 1's 0.0100, because every gate
     is in the light cone;
   - accuracy does not change detectably (round 1: inconclusive).

Schedule: arm 3 on the teammate account (600 s available) on 2026-10-08. Arm 4
on the primary account once the 2026-10-07 usage leaves its rolling 28-day
window (after 2026-11-04 21:37 UTC), or on whichever account first has room
under the gate.

**Outcome of arm 3 (2026-10-08).** 356 s. Mean |hardware − ideal| rose from
0.0644 (arm 1) to 0.2122, so addendum hypotheses 1 and 2 were not supported, and
hypothesis 3 was (accuracy +0.02, inconclusive). The cause was not the
mitigation. The transpiler chooses physical qubits from each day's calibration:
arm 1 ran on `[55, 59, 75, 74, 73, 79, 93, 94]` and kept 0.850 of the ideal
signal; arm 3 ran on `[0, 1, 2, 3, 16, 23, 22, 21]`. An exploratory control,
declared before it ran, re-ran resilience 0 on arm 3's qubits the same day, and
it kept 0.435. On the same qubits, mitigation lowered the deviation by 11%
(0.2382 → 0.2122).

**Amendment 2, 2026-10-08 — declared before arm 4 runs.** Comparing a
mitigated arm with an unmitigated arm run on other qubits on another day
measures mostly the qubits. Therefore:

1. Arm 4 runs on the layout the transpiler picks that day. Immediately after,
   resilience 0 re-runs on arm 4's exact physical qubits (`--as-control`, which
   reads them from arm 4's record): the **paired control**.
2. For NCT-CRC, the addendum's comparison is arm 4 against its paired control.
   The comparison with arm 2 (2026-10-07) is reported as secondary.
3. Arm 4 plus its control is estimated at 613 s, more than one account's 585 s
   ceiling. Arm 4 runs on the primary account and the control on the teammate
   account, the same day. Both have room after 2026-11-05 12:50 UTC.
4. For LC25000, the declared comparison (arm 3 against arm 1) stands as
   declared. The same-qubit control of 2026-10-08 is exploratory and is
   reported alongside it.

**Amendment 3, 2026-10-08 16:10 UTC — declared before arm 4 runs.** Two more
team members' own accounts are available (profiles `teammate2` and
`teammate3`; separate IBM accounts, Open Plan, 600 s each). Each allowance is
still accounted separately. Arm 4 therefore runs today on `teammate2` and its
paired control on `teammate3`, still the same day and the same qubits. The
protocol of amendment 2 is otherwise unchanged; only the accounts and the date
move.

**Outcome (2026-10-08).** Arm 4 ran on `teammate2` (356 s) and its paired control
on `teammate3` (110 s), both on `[0, 1, 2, 3, 16, 23, 22, 21]`. Against the paired
control, the deviation fell from 0.1526 to 0.1420; the absolute reduction of
0.0107 only just exceeds round 1's 0.0100; accuracy changed by −0.02 (inconclusive).
The secondary comparison with arm 2 (+0.11 accuracy) is an artefact of an output
shift on the poorer qubits meeting a miscalibrated zero threshold. The exploratory
qubits-or-day check (day 1's qubits on day 2) kept 0.859 against 0.435: the cause
is the placement, not the day.

### R12: Orchestration

One resumable runner: each unit of work (a screening run, a selection, a final
run, an evaluation) is skipped when its recorded output exists, so an
interruption costs at most one unit. The two datasets run as separate processes
— the simulator is single-threaded Python overhead on 8 cores — and every run
writes under `artifacts/round2/<dataset>/` with names prefixed
`r2_<dataset>_<config>_`. The runner holds a process-scoped wake lock that
releases when it exits.

## Risks / Trade-offs

- [Three-epoch screens mis-rank configurations] → R3's tie band; the final run is
  full length; all screening curves are reported.
- [More live gates degrade hardware agreement] → expected under R1 and measured;
  this is the D4 trade-off made explicit rather than hidden by a small light
  cone.
- [Round 2 is the second look at each test split] → selection never touches
  test, and the disclosure in R6 accompanies every round-2 test number.
- [Full coverage still fails to transfer] → that is the second row of R7 and is
  reported as evidence, not as a failure of the change.
- [Unattended runs interrupted] → resumable units, wake lock, sleep already
  disabled; a lid close still suspends the machine.
- [Missing API key] → hardware deferred; all simulator work proceeds.

## Migration Plan

None required. Defaults are unchanged, round-1 artifacts are untouched, and
round-2 artifacts live under their own directory and prefix. Rollback is deleting
`artifacts/round2/` and its manifest entries.
