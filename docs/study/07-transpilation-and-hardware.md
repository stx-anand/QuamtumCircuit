# 07 — Transpilation and Hardware Execution

Running the trained circuit on a real IBM quantum computer.

## 7.1 The account and the devices

| | |
|---|---|
| Platform | IBM Quantum Platform on IBM Cloud |
| Plan | **Open Plan** (free), instance `project1` |
| Monthly allocation | ~600 QPU-seconds |
| Channel | `ibm_quantum_platform` |

Devices visible at enumeration (all **Heron r2**, 156 qubits):

| device | qubits | queue depth |
|---|---|---|
| `ibm_fez` | 156 | 24,874 |
| `ibm_kingston` | 156 | 7 |
| **`ibm_marrakesh`** | 156 | **0** |

Basis gates on `ibm_marrakesh`: `cz`, `id`, `rz`, `sx`, `x`.

### Two findings from this step

**The device named in the original project plan does not exist.** The roadmap
specified `ibm_montecarlo`; no such backend is available on this account. Real
Heron devices are `ibm_fez`, `ibm_kingston`, `ibm_marrakesh` (and `ibm_aachen`,
`ibm_torino` elsewhere).

**The queue spread is four orders of magnitude** — 24,874 versus 0. Hardcoding a
device name could have meant waiting behind ~25,000 jobs. This is why selection
is programmatic.

## 7.2 Backend resolution (design D6)

```python
resolve_backend(families=("Heron",), min_qubits=8)
```

The target is resolved **at run time**: query the account's devices, filter to the
Heron family and a minimum qubit count, exclude simulators and non-operational
devices, then pick the **least busy**. The resolved name, family, qubit count and
resolution timestamp are recorded before any submission.

If a device name *is* pinned in configuration, it is validated against the
account's actual device list and fails **before** submission:

```
BackendError: configured backend 'ibm_montecarlo' is not available to this
account. Available: ['ibm_fez', 'ibm_kingston', 'ibm_marrakesh']
```

**Why run-time resolution matters.** Fleet composition changes over a long
project — a device valid in week 1 may be retired by week 16 — and a hardcoded
name produces a late failure after the whole pipeline has already run.

## 7.3 Transpilation

The abstract circuit uses `RY` and `CX`. The device supports only `cz, id, rz,
sx, x` and has a fixed coupling map. **Transpilation** rewrites the circuit into
that gate set and maps logical qubits onto physical ones.

### Two arms

| arm | method | role |
|---|---|---|
| **conventional** | Qiskit preset pass manager, optimisation level 3 | the control; always runs |
| **AI** | `qiskit-ibm-transpiler` AI routing | the experimental arm |

Both share every stage except layout/routing, so the comparison isolates the AI
contribution rather than comparing two different pipelines.

### Measured result on `ibm_marrakesh`

| arm | depth | two-qubit gates | total gates |
|---|---|---|---|
| untranspiled | 16 | 21 | 61 |
| conventional | 54 | 21 | 215 |
| **AI (local)** | **54** | **21** | **215** |

(Measured at feature-map reps 2, before the reps default was lowered.)

**Routing multiplier: 1.00.** Twenty-one two-qubit gates in, twenty-one out —
**zero SWAP overhead**.

Depth grows 16 → 54 because of basis translation: one `RY` becomes several
`rz`/`sx` gates. That adds single-qubit gates, which are roughly an order of
magnitude more reliable than two-qubit gates, so it is largely cosmetic. **Fidelity
tracks the two-qubit count**, which is unchanged.

### Two findings here

**IBM has retired cloud AI transpilation.** The service returns:

```
ValueError: AI transpilation on the cloud is currently not available.
You can use AI transpilation locally.
```

Our graceful-degradation path caught this exactly as designed — recorded the
failure, marked the arm unavailable, kept the control arm, did not abort. The
**local** AI models then worked: `AIRouting` downloads from HuggingFace and runs
offline. Local is now primary, cloud retained as fallback.

**The AI arm produced no improvement — and that is a real result, not a failure.**
Conventional and AI outputs are identical. The cause is identified: after design
D10 chose linear entanglement, the circuit already routes onto heavy-hex at
multiplier 1.00, so there are **no SWAPs for AI routing to eliminate**.

This is worth presenting carefully. Under the original all-to-all entanglement,
the AI arm would likely have shown a large apparent win — but that improvement
would have consisted of undoing routing damage introduced by our own topology
choice. Fixing the topology first converted a flattering artifact into an honest
finding:

> **AI transpilation adds nothing when the ansatz topology already matches the
> hardware topology.**

A corollary for reading other papers: a reported AI-transpilation benefit should
prompt the question of whether the baseline circuit was unnecessarily mismatched.

## 7.4 The evaluation subset

Full-test-split execution does not fit the budget, so hardware runs on a bounded
subset:

| property | value |
|---|---|
| size | **100 samples** |
| drawn from | test split **only** |
| class balance | exactly 50 / 50 |
| prototype groups spanned | **56** |
| seed | 20260816 |

### Why it is frozen before submission

The subset is written to an immutable manifest **before the first job**. Changing
it afterwards is rejected:

```
SubsetError: refusing to overwrite the frozen evaluation subset ...
The subset must be fixed before the first hardware job so that the evaluated
sample set is not a tunable degree of freedom.
```

Without that, "which samples we evaluated" becomes something that could be
adjusted after seeing results — a classic route to an accidentally inflated
finding.

Validation also asserts that no selected sample's prototype group appears in the
training or validation splits, so the group-split protocol survives into the
hardware stage.

## 7.5 The pre-declared analysis plan

Before any results existed, a plan fixing **arms, primary metric, significance
threshold, confidence level and hypotheses** was written and timestamped.

The analysis stage **verifies the plan predates the earliest job completion** and
refuses to run otherwise:

```
plan declared          2026-08-17T14:27:32Z
earliest job completed 2026-08-17T14:42:41Z
ordering verified
```

The plan cannot be re-declared — a second `save()` raises.

**Why.** Without pre-registration, "which comparison we report" is a free
parameter chosen after seeing the data. Anything added afterwards is labelled
**exploratory**.

## 7.6 Submission — PUBs and the two arms

### PUBs

IBM's Qiskit Runtime V2 primitives take **Primitive Unified Blocs**: a tuple of
(circuit, observable, parameter values).

```python
parameters = np.hstack([features, np.tile(weights, (len(features), 1))])
pub = (transpiled, observable.apply_layout(transpiled.layout), parameters)
```

The entire 100-sample subset travels as a **single PUB** via parameter
broadcasting, rather than 100 separate jobs. Note `apply_layout` — transpilation
permutes qubits, so the observable must be mapped through the layout or it would
measure the wrong physical qubit.

### The two matched arms

| arm | resilience level | technique |
|---|---|---|
| **unmitigated** | 0 | none |
| **mitigated** | 2 | zero-noise extrapolation + gate twirling |

Identical circuits, parameters, samples and shot count (4,096). Only resilience
differs, so any difference is attributable to mitigation.

**Zero-noise extrapolation (ZNE):** run the circuit at several *amplified* noise
levels, observe how the result degrades, and extrapolate back to zero noise.
**Gate twirling:** randomise gate implementations so coherent errors average into
stochastic ones, which are easier to correct.

### Safety: dry run is the default

```powershell
python -m qml_colon.hardware.campaign            # DRY RUN — spends nothing
python -m qml_colon.hardware.campaign --submit   # spends metered QPU time
```

A dry run does everything except submit: resolves the backend, freezes the
subset, transpiles, captures calibration, estimates cost, writes the plan.

## 7.7 Calibration capture

Before submission, the error rates of the **physical qubits actually used** are
snapshotted and linked to the job ID: per-qubit readout error, T1, T2, and
per-pair two-qubit gate error.

Measured mean two-qubit gate error: **0.00192** (0.19%).

At 14 two-qubit gates that implies circuit fidelity ≈ `(1 − 0.00192)^14 ≈
0.9735` — which is why the hardware arm reproduced the simulator.

If calibration cannot be retrieved, the gap is recorded explicitly so downstream
analysis can mark those results as lacking fidelity context, rather than silently
assuming all was well.

## 7.8 Results

Both jobs completed on `ibm_marrakesh`:

| arm | job ID | status |
|---|---|---|
| unmitigated | `da1hqpe3kjvs7386osog` | DONE |
| mitigated | `da1hrq4dedkc73er2hl0` | DONE |

On the identical 100 samples:

| arm | accuracy | mean abs deviation from ideal | correlation | disagreements |
|---|---|---|---|---|
| ideal (statevector) | 0.9800 | — | 1.0000 | — |
| **unmitigated** | **0.9800** | 0.0282 | 0.9992 | **0 / 100** |
| mitigated | 0.9700 | 0.0182 | 0.9991 | 1 / 100 |

**The unmitigated hardware arm reproduced ideal simulation exactly** — zero
prediction disagreements across all 100 samples.

### The mitigation result, stated carefully

Mitigation **improved the expectation values**: mean absolute deviation from
ideal fell 0.0282 → 0.0182, a **35% reduction**. ZNE did precisely what it is
designed to do.

But **accuracy fell** 0.9800 → 0.9700, because one sample near the decision
threshold crossed it.

The explanation is not that mitigation is broken. The unmitigated arm already
agreed with the simulator on every sample — **there was no error left to
recover**, so mitigation could only add variance.

This suggests a practical criterion worth stating:

> Error mitigation earns its cost — here 3.22× the QPU time — when the
> unmitigated arm is **measurably degraded**. When hardware already reproduces
> simulation, mitigation spends budget for no measurable return.

Establishing the unmitigated baseline first is therefore not only good
experimental design; it is a cost decision.

## 7.9 Cost accounting — and a 13.3× estimation failure

### What was predicted versus what happened

| arm | estimated | actual | ratio |
|---|---|---|---|
| unmitigated | 5.3 s | **111 s** | 20.9× |
| mitigated | 29.8 s | **357 s** | 12.0× |
| **total** | **35.1 s** | **468 s** | **13.33×** |

**One campaign consumed 78% of the 600-second monthly allocation against a
predicted 6%**, leaving 132 seconds.

### Why the model was wrong

| parameter | modelled | measured |
|---|---|---|
| seconds per shot | 1.20e-05 | **2.71e-04** (22× higher) |
| resilience-2 multiplier | 6.0 | **3.22** |

The 6.0 came from multiplying 3 ZNE noise factors by 2 twirling variants. The
provider evidently shares work across variants, so the real multiplier is lower —
but the per-shot cost was so badly underestimated that the total was still 13×
short.

### Why this is reported rather than quietly fixed

**A cost gate that under-predicts is worse than no gate: it grants false
confidence.** The budget guard did not fire because the *estimate* was wrong, not
the ceiling. The campaign stayed within budget by margin, not because the guard
worked.

The project roadmap listed a "cloud execution cost audit" as a deliverable, and
an audit that reports only the convenient numbers is not an audit. It is also the
single most practically useful number for anyone planning a similar experiment on
a free tier.

The model has been **recalibrated from measurement** with a 1.3× safety factor,
and now *refuses* the same campaign at an estimated 752 seconds.

### Budget controls in place

- usage recorded per job against a cumulative ceiling
- a batch that would breach the ceiling is **withheld**, and already-collected
  results are preserved
- cost estimated and logged **before** each submission

---

**Key files:** `src/qml_colon/hardware/` — `backends.py`, `subset.py`, `cost.py`,
`execution.py`, `plan.py`, `campaign.py`; `src/qml_colon/quantum/transpile.py`
**Design decisions:** D6 (backend resolution), D10 (entanglement)
**Figures:** `figures/cost_audit.png`, `figures/circuit_cost.png`

## Round 2 on hardware

The corrected circuit (readout on qubit 7, RealAmplitudes ×3, 21 CX) ran on
`ibm_kingston` in October under a plan declared before any job. Priority:
LC25000 unmitigated, NCT-CRC unmitigated, LC25000 mitigated (and, added later,
NCT-CRC mitigated). The first two ran (110 QPU-seconds each). The mitigated arm
was withheld by the budget gate, whose ceiling is now IBM's **live** remaining
allowance — and, as it turned out, whose estimate applied its safety factor twice
(see below).

| | round 1 LC25000 | round 2 LC25000 | round 2 NCT-CRC |
|---|---|---|---|
| CX gates in the light cone | 3 of 14 | 21 of 21 | 21 of 21 |
| mean \|hardware − ideal\| | 0.0282 | 0.0644 | 0.0414 |
| correlation with ideal | 0.9992 | 0.9994 | 0.9973 |
| disagreements | 0 / 100 | 2 / 100 | 1 / 100 |
| accuracy ideal → hardware | 0.98 → 0.98 | 0.91 → 0.91 | 0.79 → 0.78 |

The light cone predicts this: every live gate can carry noise to the answer, and
round 2 has seven times as many. Values got noisier; decisions did not change.
Caveat: round 1 used `ibm_marrakesh` (two-qubit error 0.0019), round 2
`ibm_kingston` (0.0012) — round 2 deviated more on the *better* device, which fits
the account, but the comparison is not controlled.

**A bug the run exposed.** QPU usage was never read back from IBM (an accessor
mismatch with the runtime library), so the local cost ledger stayed at zero — in
round 1 too. The live ceiling kept the budget gate correct; the accessor is fixed
and the usage backfilled from IBM.

### The mitigated arm, and the lesson about qubits

**The gate could never pass it.** The cost model multiplied by its 1.3 safety
factor twice for a mitigated arm (1.69× overall): 606 s estimated for an arm that
measured 357 s in round 1, more than a whole 600 s allowance. Fixed: applied
once, 467 s. It then ran in 356 s.

**Accounts.** It ran on a teammate's own IBM account for this project. Each
account has its own allowance, its own cost ledger, and is recorded on every arm
(`--account teammate`). IBM's allowance is a rolling 28-day window, not a
calendar month.

**The result looked like mitigation made things worse:** deviation from ideal
0.2122, against 0.0644 for the unmitigated arm the day before. IBM keeps the
values at each noise level, and they showed the loss was there *before* the
extrapolation: at noise factor 1 the circuit kept only 0.467 of the signal, and
extrapolation raised it to 0.496 — the right direction.

**The two arms had run on different physical qubits.** The transpiler picks
qubits from each day's calibration. A control declared before it ran — no
mitigation, on the mitigated arm's exact qubits, same day — settled it:

| LC25000, `ibm_kingston` | physical qubits | signal kept | mean \|hw − ideal\| | accuracy |
|---|---|---|---|---|
| no mitigation, 7 Oct | 55–94 | 0.850 | 0.0644 | 0.91 |
| no mitigation, 8 Oct (control) | 0–23 | **0.435** | 0.2382 | 0.94 |
| mitigation (resilience 2), 8 Oct | 0–23 | 0.496 | 0.2122 | 0.93 |

The qubits halved the signal; mitigation recovered about a tenth of the
deviation on top. The NCT-CRC run on day 1 also kept 0.851 — same qubits, different
model, same attenuation.

**What changed.** Arms can now pin their qubits (`--layout`), and the NCT-CRC
mitigated arm will be compared with a control run **on its own qubits the same
day** (`--as-control`), declared as its primary comparison before it runs.

> **Lesson:** on today's devices, *where* the circuit lands can matter more than
> whether it is mitigated. Compare hardware runs only on the same qubits.

### Qubits or day? And the NCT-CRC mitigated run

That control changed two things at once, the qubits and the day. A second check,
declared before it ran, put the circuit back on **7 October's qubits on 8
October**: it kept **0.859** of the signal, with no disagreements. So on the same
device on the same day, one chain kept 0.859 and the other 0.435. The cause is
the placement, not the day.

Two more teammates' accounts then let the NCT-CRC mitigated run happen the same
day, with its **paired control** (same qubits, no mitigation) straight after:

| NCT-CRC, `ibm_kingston` | qubits | signal kept | mean \|hw − ideal\| | disagreements | accuracy |
|---|---|---|---|---|---|
| resilience 0, day 1 (arm 2) | 55–94 | 0.851 | 0.0414 | 1 / 100 | 0.78 |
| resilience 0, day 2 (paired control) | 0–23 | 0.423 | 0.1526 | 12 / 100 | 0.91 |
| resilience 2, day 2 (arm 4) | 0–23 | 0.463 | 0.1420 | 10 / 100 | 0.89 |

On the same qubits, mitigation lowered the deviation by 7% (0.1526 → 0.1420), and
accuracy did not change detectably.

**A trap in this table.** On the poorer qubits, hardware accuracy (0.89–0.91) is
*higher* than the simulator's (0.79). Noise did not help. The hardware shrank the
values *and shifted them up* (+0.06). This model's outputs sit too low for the zero
threshold, which is why its validation-calibrated threshold is −0.0856, so an upward
shift happens to fix decisions. At the calibrated threshold, the advantage
disappears: simulator 0.89, paired control 0.86.

**Next:** `08-statistics.md`
