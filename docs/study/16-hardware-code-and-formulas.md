# 16 — Hardware: the Code, the Files, and the Formulas

This is the one document to have open when you explain the project to your mentor.
Part 1 follows a hardware run through the code, file by file, with the real code.
Part 2 collects every formula the project uses, each tied to the file that
implements it. Part 3 has the numbers to quote and the questions to expect.

Every code block below is copied verbatim from the repository, with its file and
line numbers. If the code changes, rebuild this page rather than editing the snippets:
`.venv\Scripts\python.exe scripts\build_study_16.py` from the repository root.

---

## 16.1 A hardware run in one picture

```
 trained weights + config sidecar          (artifacts/round2/<tag>/final/)
            │  load_model_for_weights()  — the circuit is rebuilt from the sidecar
            ▼
 transpile to ibm_kingston                 quantum/transpile.py
            │  optional: pin physical qubits (initial_layout)
            ▼
 one PUB = circuit + Z observable + 100 parameter rows
            │  build_pub()                hardware/execution.py
            ▼
 cost estimate  →  ledger check against THIS account's live allowance
            │  estimate(), CostLedger.check()   hardware/cost.py
            │  (a run that would breach it is withheld, not submitted)
            ▼
 EstimatorV2 on IBM  (resilience 0 = raw, resilience 2 = ZNE + twirling + TREX)
            │  run_campaign()             hardware/execution.py
            ▼
 100 expectation values ⟨Z₇⟩ + job id + QPU seconds  →  campaign_*.json, ledger, manifest
            ▼
 analysis: deviation from ideal, signal kept, disagreements, paired bootstrap
                                          analysis/round2_hardware.py
```

The driver that strings these together is `run_arm()` in
`hardware/round2_campaign.py` (16.3.9). Without `--submit`, every step runs except
the submission itself, and nothing is spent.

---

## 16.2 The files to know

| file | role | key functions |
|---|---|---|
| `src/qml_colon/credentials.py` | IBM keys from the environment or the gitignored `credentials.local.toml`; one named profile per team member's account; every key redacted from logs | `load_credentials`, `_read_local_section` |
| `src/qml_colon/hardware/backends.py` | connect to IBM Quantum; choose the device (pinned, or least busy) | `_service`, `resolve_backend` |
| `src/qml_colon/hardware/subset.py` | the frozen, class-balanced 100-image test subset that hardware runs on | `draw_subset`, `validate_subset` |
| `src/qml_colon/hardware/plan.py` | the analysis plan, written before any job and never overwritten | `AnalysisPlan.save`, `require_predates` |
| `src/qml_colon/quantum/transpile.py` | compile the circuit to the device's gates and qubits | `transpile_conventional`, `transpile_both` |
| `src/qml_colon/hardware/cost.py` | QPU-time estimate and the budget gate | `estimate`, `CostLedger.check` |
| `src/qml_colon/hardware/execution.py` | build the PUB, set mitigation options, submit, read results and usage | `build_pub`, `_estimator_options`, `run_campaign`, `_usage_seconds` |
| `src/qml_colon/quantum/provenance.py` | weights always travel with the circuit they were trained on | `load_model_for_weights` |
| `src/qml_colon/hardware/round2_campaign.py` | the round-2 driver: accounts, live ceiling, qubit pinning, paired controls | `run_arm`, `ledger_path`, `paired_layout` |
| `src/qml_colon/analysis/round2_hardware.py` | hardware against the simulator; mitigation against its control | `signal_retention`, `deviation_summary`, `mitigation_summary` |
| `src/qml_colon/analysis/hardware_analysis.py` | the paired group bootstrap used for every accuracy comparison | `paired_group_test` |
| `scripts/r2_layout_control.py` | the two exploratory controls (same qubits; qubits or day) | `retention`, `verdict` |
| `src/qml_colon/quantum/coverage.py` | the readout light cone: which inputs, weights and gates can affect ⟨Z⟩ | `analyse` |

Results land in `artifacts/round2/hardware/` (not in git): one `campaign_*.json`
per run, `control_*`/`diagnostic_*` for controls, one `cost_ledger*.json` per
account, and `hardware_analysis.json`.

---

## 16.3 The code, step by step

### 16.3.1 Credentials: which account pays

Keys never live in tracked files. A teammate's own account is a named profile, and
asking for a profile that does not exist is an error, so a run can never silently
charge the wrong account. Every key in the file is registered for redaction, not
only the one in use.

`src/qml_colon/credentials.py`, lines 139–153

```python
def _read_local_section(path: Path) -> dict:
    """The [ibm_quantum] table, with every token in it registered for redaction.

    All of them, not only the one about to be used: a log line written while one
    account is active must not be able to carry another's key.
    """
    if not path.is_file():
        return {}
    section = tomllib.loads(path.read_text(encoding="utf-8")).get("ibm_quantum", {})
    register_secret(section.get("token"))
    register_secret(section.get("instance"))
    for entry in section.get("profiles", {}).values():
        register_secret(entry.get("token"))
        register_secret(entry.get("instance"))
    return section
```
`src/qml_colon/credentials.py`, lines 187–213

```python
def load_credentials(
    required: bool = True, profile: str | None = None
) -> IBMQuantumCredentials | None:
    """Load credentials from the environment, then the local file.

    `profile` (or QML_COLON_IBM_PROFILE) selects a named account from the local
    file. An unknown profile is always an error: asking for one account by name
    and silently getting another would charge the wrong allowance.

    Raises CredentialsError naming the expected sources when `required` and
    nothing is configured. The message never echoes a partial value.
    """
    profile = profile or os.environ.get(PROFILE_ENV) or DEFAULT_PROFILE
    local = _repo_root() / LOCAL_FILE
    if profile != DEFAULT_PROFILE:
        return _from_local_file(local, profile)
    credentials = _from_environment() or _from_local_file(local)
    if credentials is not None:
        return credentials
    if not required:
        return None
    raise CredentialsError(
        "No IBM Quantum credentials found. Set QISKIT_IBM_TOKEN (and optionally "
        f"QISKIT_IBM_INSTANCE, QISKIT_IBM_CHANNEL) in the environment, or create "
        f"{LOCAL_FILE} at the repository root with an [ibm_quantum] section. "
        f"{LOCAL_FILE} is gitignored and must never be committed."
    )
```

### 16.3.2 Connecting to IBM and choosing the device

`_service` opens the IBM Quantum session for the chosen account. `resolve_backend`
either validates a pinned device name (all round-2 mitigated runs used
`ibm_kingston`) or picks the least busy device that passes the filters.

`src/qml_colon/hardware/backends.py`, lines 72–96

```python
def _service(credentials=None):
    from qiskit_ibm_runtime import QiskitRuntimeService

    credentials = credentials or load_credentials()
    kwargs = {"channel": credentials.channel, "token": credentials.token}
    if credentials.instance:
        kwargs["instance"] = credentials.instance

    try:
        return QiskitRuntimeService(**kwargs)
    except Exception as error:
        # A valid key on an account with no provisioned service instance surfaces
        # as "No matching instances found", which reads like a filter bug rather
        # than missing setup. Distinguish the two so the fix is obvious.
        if "no matching instances" in str(error).lower():
            raise NoInstanceError(
                "The API key authenticated, but this IBM Cloud account has no "
                "Qiskit Runtime service instance.\n"
                "Create one (the Open Plan is free) at "
                "https://quantum.cloud.ibm.com, then re-run this command.\n"
                "If the account has several instances, pin one by setting "
                "`instance` (its CRN) in credentials.local.toml.\n"
                f"Provider reported: {error}"
            ) from error
        raise
```
`src/qml_colon/hardware/backends.py`, lines 143–184

```python
def resolve_backend(
    service=None,
    families: tuple[str, ...] | None = DEFAULT_PROCESSOR_FAMILIES,
    min_qubits: int = DEFAULT_MIN_QUBITS,
    pinned_name: str | None = None,
) -> BackendInfo:
    """Resolve the target device: pinned-and-validated, or least busy.

    Fails before any submission, listing every device considered and the filter
    that excluded each — a late failure after the whole pipeline has run is the
    outcome design D6 exists to prevent.
    """
    service = service or _service()
    available = list_backends(service)

    if pinned_name:
        for info in available:
            if info.name == pinned_name:
                return info
        raise BackendError(
            f"configured backend {pinned_name!r} is not available to this account. "
            f"Available: {sorted(i.name for i in available)}"
        )

    eligible: list[BackendInfo] = []
    rejected: list[str] = []
    for info in available:
        ok, reason = info.matches(families, min_qubits)
        (eligible.append(info) if ok else rejected.append(f"{info.name}: {reason}"))

    if not eligible:
        raise BackendError(
            "no available device satisfies the configured filters "
            f"(families={list(families) if families else 'any'}, min_qubits={min_qubits}). "
            "Devices considered:\n  " + "\n  ".join(rejected or ["<none returned>"])
        )

    # Least busy; unknown queue depth sorts last so it is never preferred blindly.
    return min(
        eligible,
        key=lambda i: (i.pending_jobs if i.pending_jobs is not None else 1 << 30, i.name),
    )
```

### 16.3.3 The frozen evaluation subset

Hardware time is scarce, so each run scores 100 test images, 50 per class, drawn
once with a fixed seed and then frozen. LC25000 reuses round 1's subset, so the
rounds compare on the same images.

`src/qml_colon/hardware/subset.py`, lines 89–147

```python
def draw_subset(
    keys: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    size: int = DEFAULT_SIZE,
    seed: int = DEFAULT_SEED,
    split_hash: str = "",
) -> EvaluationSubset:
    """Draw a seeded, class-balanced subset (task 10.5).

    Balanced by construction rather than by luck: each class contributes half
    the samples, so a hardware accuracy figure is not distorted by a skewed draw.
    """
    keys = np.asarray(keys)
    labels = np.asarray(labels).reshape(-1)
    groups = np.asarray(groups).reshape(-1)

    if not (len(keys) == len(labels) == len(groups)):
        raise SubsetError(
            f"length mismatch: keys={len(keys)} labels={len(labels)} groups={len(groups)}"
        )
    if size > len(keys):
        raise SubsetError(
            f"requested {size} samples but the split holds only {len(keys)}"
        )

    rng = np.random.default_rng(seed)
    per_class = size // 2
    chosen: list[int] = []
    for label in (0, 1):
        rows = np.flatnonzero(labels == label)
        if len(rows) < per_class:
            raise SubsetError(
                f"class {label} has only {len(rows)} samples; cannot draw {per_class}"
            )
        chosen.extend(rng.choice(rows, size=per_class, replace=False).tolist())

    # Any odd remainder goes to whichever class has more headroom, chosen by the
    # same seeded generator so the draw stays reproducible.
    if len(chosen) < size:
        remaining = np.setdiff1d(np.arange(len(keys)), np.array(chosen))
        chosen.extend(rng.choice(remaining, size=size - len(chosen), replace=False).tolist())

    chosen = sorted(chosen)
    selected_labels = labels[chosen]
    balance = {
        "0": int((selected_labels == 0).sum()),
        "1": int((selected_labels == 1).sum()),
    }

    return EvaluationSubset(
        keys=[str(k) for k in keys[chosen]],
        labels=[int(v) for v in selected_labels],
        groups=[str(g) for g in groups[chosen]],
        seed=seed,
        size=len(chosen),
        class_balance=balance,
        split_hash=split_hash,
    )
```

### 16.3.4 The analysis plan, declared first

The plan (arms, metric, hypotheses) is saved before the first job and can never be
overwritten. The analysis refuses to run if the plan does not predate the earliest
job's completion.

`src/qml_colon/hardware/plan.py`, lines 72–84

```python
    def save(self, path: Path | None = None) -> Path:
        """Write the plan. Never overwrites: a re-declared plan is not pre-declared."""
        path = Path(path or DEFAULT_PATH)
        if path.exists():
            raise PlanError(
                f"an analysis plan already exists at {path}, declared "
                f"{AnalysisPlan.load(path).declared_at}. Re-declaring after the "
                "fact would defeat its purpose. Add exploratory analyses "
                "separately and label them as such."
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        return path
```
`src/qml_colon/hardware/plan.py`, lines 97–108

```python
def require_predates(plan: AnalysisPlan, earliest_completion: str | None) -> None:
    """Verify the plan was declared before the earliest job completed (task 11.1)."""
    if earliest_completion is None:
        return
    declared = datetime.fromisoformat(plan.declared_at)
    completed = datetime.fromisoformat(earliest_completion)
    if declared >= completed:
        raise PlanError(
            f"the analysis plan was declared at {plan.declared_at}, which does not "
            f"precede the earliest hardware job completion at {earliest_completion}. "
            "A plan written after results exist is not pre-declared."
        )
```

### 16.3.5 Transpiling, and pinning the qubits

The circuit is compiled to the device's native gates and connectivity. Without
`initial_layout` the transpiler chooses physical qubits from that day's
calibration. That choice turned out to matter more than error mitigation (16.5),
so controls pin the qubits.

`src/qml_colon/quantum/transpile.py`, lines 76–103

```python
def transpile_conventional(
    circuit,
    backend,
    optimization_level: int = DEFAULT_OPTIMIZATION_LEVEL,
    seed: int = DEFAULT_SEED,
    initial_layout: list[int] | None = None,
):
    """Control arm: qiskit's preset pass manager. Always runs (task 8.1).

    `initial_layout` pins virtual qubit i to physical qubit initial_layout[i].
    Without it the transpiler picks qubits from the day's calibration, and on
    2026-10-08 that choice alone halved the signal reaching the readout.
    """
    from qiskit import transpile

    try:
        return transpile(
            circuit,
            backend=backend,
            optimization_level=optimization_level,
            seed_transpiler=seed,
            initial_layout=initial_layout,
        )
    except Exception as error:  # noqa: BLE001 - surface provider errors verbatim
        raise TranspilationError(
            f"conventional transpilation failed against {getattr(backend, 'name', backend)}: "
            f"{type(error).__name__}: {error}"
        ) from error
```

### 16.3.6 The cost model and the budget gate

The estimate is calibrated from round 1's measured usage, with a 1.3 safety factor
applied once. Version 1 applied it twice to mitigated runs, so it could never pass
one on a 600 s account. The gate refuses any run whose estimate would take the
account past its ceiling.

`src/qml_colon/hardware/cost.py`, lines 48–64

```python
MEASURED_SECONDS_PER_SHOT = 2.71e-4
SAFETY_FACTOR = 1.3
SECONDS_PER_SHOT = MEASURED_SECONDS_PER_SHOT * SAFETY_FACTOR
PER_PUB_OVERHEAD_SECONDS = 2.0

# Measured at 3.22x rather than the 6.0x implied by counting ZNE noise factors
# times twirling variants: the provider evidently shares work across variants.
# Used as measured: the safety factor is already in SECONDS_PER_SHOT.
ZNE_NOISE_FACTORS = 3
TWIRLING_VARIANTS = 2
MEASURED_RESILIENCE_2_MULTIPLIER = 3.22

RESILIENCE_MULTIPLIER = {
    0: 1.0,
    1: 1.0,
    2: MEASURED_RESILIENCE_2_MULTIPLIER,
}
```
`src/qml_colon/hardware/cost.py`, lines 152–177

```python
def estimate(
    arm: str,
    n_samples: int,
    shots: int,
    resilience_level: int,
) -> CostEstimate:
    """Estimate QPU seconds for one arm before submitting it (task 10.12)."""
    if resilience_level not in RESILIENCE_MULTIPLIER:
        raise BudgetError(
            f"unknown resilience level {resilience_level}; "
            f"expected one of {sorted(RESILIENCE_MULTIPLIER)}"
        )

    multiplier = RESILIENCE_MULTIPLIER[resilience_level]
    evaluations = int(round(n_samples * shots * multiplier))
    seconds = evaluations * SECONDS_PER_SHOT + PER_PUB_OVERHEAD_SECONDS

    return CostEstimate(
        arm=arm,
        resilience_level=resilience_level,
        n_samples=n_samples,
        shots=shots,
        multiplier=multiplier,
        circuit_evaluations=evaluations,
        estimated_seconds=seconds,
    )
```
`src/qml_colon/hardware/cost.py`, lines 112–124

```python
    def check(self, estimate: CostEstimate) -> None:
        """Withhold a submission that would breach the ceiling (task 10.12)."""
        projected = self.consumed_seconds + estimate.estimated_seconds
        if projected > self.ceiling_seconds:
            raise BudgetError(
                f"withholding the {estimate.arm!r} submission: it would take "
                f"cumulative QPU usage to {projected:.1f}s against a "
                f"{self.ceiling_seconds:.1f}s ceiling "
                f"({self.consumed_seconds:.1f}s already used, this batch "
                f"{estimate.estimated_seconds:.1f}s). Reduce shots or the "
                "evaluation subset, or raise the ceiling deliberately. "
                "Collected results are preserved."
            )
```

### 16.3.7 Building the job and choosing the mitigation

One PUB (primitive unified bloc) carries all 100 samples: each row is the 8 input
angles followed by the 32 trained weights, so a single job evaluates the whole
subset. The observable `Z₇` is re-mapped onto whichever physical qubit the
transpiler placed virtual qubit 7 on. Resilience 2 switches on zero-noise
extrapolation, readout mitigation (TREX) and gate and measurement twirling.

`src/qml_colon/hardware/execution.py`, lines 181–192

```python
def build_pub(transpiled, observable, features: np.ndarray, weights: np.ndarray):
    """One PUB carrying the whole evaluation subset by parameter broadcasting.

    EstimatorV2 accepts an array of parameter sets, so the entire subset travels
    as a single PUB rather than one job per sample.
    """
    layout_observable = observable.apply_layout(transpiled.layout)
    parameters = np.hstack(
        [np.asarray(features, dtype=float), np.tile(np.asarray(weights, dtype=float),
                                                    (len(features), 1))]
    )
    return (transpiled, layout_observable, parameters)
```
`src/qml_colon/hardware/execution.py`, lines 195–207

```python
def _estimator_options(resilience_level: int, shots: int) -> dict:
    """Options for one arm. Level 2 is ZNE plus gate twirling."""
    options: dict = {
        "default_shots": shots,
        "resilience_level": resilience_level,
    }
    if resilience_level == 2:
        options["resilience"] = {
            "zne_mitigation": True,
            "measure_mitigation": True,
        }
        options["twirling"] = {"enable_gates": True, "enable_measure": True}
    return options
```

### 16.3.8 Submitting and recording

`run_campaign` checks the budget, submits through `EstimatorV2`, waits, and keeps
three things: the 100 expectation values, the job id, and the QPU seconds IBM
charged. With `submit=False` it does everything except the submission.

`src/qml_colon/hardware/execution.py`, lines 213–298

```python
def run_campaign(
    backend,
    transpiled,
    observable,
    features: np.ndarray,
    weights: np.ndarray,
    shots: int = DEFAULT_SHOTS,
    ledger: CostLedger | None = None,
    submit: bool = False,
    subset_hash: str = "",
    weights_hash: str = "",
    arms: tuple = ARMS,
) -> CampaignResult:
    """Plan and optionally execute both resilience arms.

    With `submit=False` (the default) this performs every step except the
    submission itself: cost estimation, budget checks, PUB construction and
    calibration capture. Nothing is spent.
    """
    backend_name = getattr(backend, "name", None) or str(backend)
    ledger = ledger or CostLedger()
    n_samples = len(features)

    result = CampaignResult(backend=backend_name, shots=shots, n_samples=n_samples)
    result.calibration = capture_calibration(backend, transpiled)

    pub = build_pub(transpiled, observable, features, weights)

    # Arms run in the order given and each is budget-checked after the previous
    # one's usage is recorded, so an order is a priority (round-2 design R11).
    for arm, level in arms:
        cost = estimate(arm, n_samples, shots, level)
        result.estimates.append(cost.as_row())

        record = JobRecord(
            arm=arm,
            resilience_level=level,
            job_id=None,
            backend=backend_name,
            shots=shots,
            n_samples=n_samples,
            subset_hash=subset_hash,
            weights_hash=weights_hash,
        )

        try:
            ledger.check(cost)
        except Exception as error:  # noqa: BLE001 - BudgetError and subclasses
            record.status = "withheld_budget"
            record.error = str(error)
            result.jobs.append(record)
            continue

        if not submit:
            record.status = "planned"
            result.jobs.append(record)
            continue

        try:
            from qiskit_ibm_runtime import EstimatorV2

            estimator = EstimatorV2(mode=backend, options=_estimator_options(level, shots))
            record.submitted_at = utc_now()
            job = estimator.run([pub])
            record.job_id = job.job_id()

            outcome = job.result()
            record.completed_at = utc_now()
            record.status = "DONE"

            values = np.asarray(outcome[0].data.evs, dtype=float).reshape(-1)
            result.expectations[arm] = [float(v) for v in values]

            usage = _usage_seconds(job)
            record.qpu_seconds = usage
            if usage is not None:
                ledger.record(record.job_id, arm, usage)
        except Exception as error:  # noqa: BLE001 - any provider failure
            record.status = "FAILED"
            record.error = f"{type(error).__name__}: {error}"
            record.completed_at = utc_now()

        result.jobs.append(record)

    result.submitted = submit
    return result
```
`src/qml_colon/hardware/execution.py`, lines 301–328

```python
def _usage_seconds(job) -> float | None:
    """QPU seconds billed for a finished job, or None if no accessor reports it.

    Round 2 found this returning None for every job: on qiskit-ibm-runtime
    0.45, `usage_estimation` is a property (calling it raises) and `metrics()`
    nests the figure as `{"usage": {"quantum_seconds": ...}}`, while the code
    only looked at the top level. `job.usage()` returns the seconds directly
    and is tried first; the nested form is the fallback.
    """
    try:
        value = job.usage()
        if isinstance(value, (int, float)):
            return float(value)
    except Exception:  # noqa: BLE001 - accessor varies by version
        pass
    try:
        payload = job.metrics()
    except Exception:  # noqa: BLE001
        payload = None
    if isinstance(payload, dict):
        for container in (payload.get("usage"), payload.get("bss"), payload):
            if not isinstance(container, dict):
                continue
            for key in ("quantum_seconds", "seconds"):
                value = container.get(key)
                if isinstance(value, (int, float)):
                    return float(value)
    return None
```

### 16.3.9 The round-2 driver: one run, end to end

`run_arm` ties it together. Its key lines:
- it loads the weights **with their config sidecar**, so the circuit is the one
  that was trained;
- it opens the session for the **chosen account**;
- it pins the device and, if asked, the qubits, and checks the placement;
- it sets the ceiling from the account's **live** allowance:
  `ceiling = consumed + max(0, remaining − 15 s)`;
- it records the account and qubits on the run, and keeps dry runs and paired
  controls under names that can never overwrite a real run.

`src/qml_colon/hardware/round2_campaign.py`, lines 241–342

```python
def run_arm(dataset: str, arm: str, submit: bool, root: Path | None = None,
            account: str | None = None, backend_name: str | None = None,
            initial_layout: list[int] | None = None, control: bool = False) -> dict:
    root = root or repo_root()
    account = account or DEFAULT_PROFILE
    if control and initial_layout is None:
        # Amended R11: a control re-runs resilience 0 on the mitigated arm's own qubits.
        initial_layout = paired_layout(root, DATASETS[dataset]["tag"])
    spec = DATASETS[dataset]
    tag = spec["tag"]
    weights_path = root / "artifacts" / "round2" / tag / "final" / "quantum_weights.npy"
    try:
        weights, model, provenance = load_model_for_weights(weights_path)
    except ProvenanceError as error:
        raise Round2HardwareError(f"{dataset}: {error}") from error
    if provenance.inferred:
        raise Round2HardwareError(f"{dataset}: round-2 weights must carry a recorded config")
    coverage = coverage_module.analyse(provenance.config)

    data = TrainingData.load(
        features_dir=root / spec["features_dir"] if spec["features_dir"] else None,
        split_path=root / spec["split_path"] if spec["split_path"] else None,
    )
    subset, subset_path = _subset(dataset, data, root)
    plan = declare_plan(root)
    mitigation_plan = declare_mitigation_plan(root) if arm == "mitigated" else None

    try:
        service = _service(load_credentials(profile=account))
    except CredentialsError as error:
        raise Round2HardwareError(str(error)) from error
    info = resolve_backend(service=service, pinned_name=backend_name)
    backend = service.backend(info.name)
    circuits, transpile_metrics = transpile_both(model.circuit, backend,
                                                 initial_layout=initial_layout)
    layout = physical_layout(circuits["conventional"])
    if initial_layout is not None and layout != list(initial_layout):
        raise Round2HardwareError(
            f"{dataset}: asked for layout {list(initial_layout)}, transpiler placed {layout}"
        )

    out_dir = hardware_dir(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_file = ledger_path(root, account)
    ledger = cost_module.CostLedger.load(ledger_file)
    remaining = live_remaining_seconds(service)
    # Spendable now = the live allowance, less a margin; the ledger's own
    # consumption is added back so check() compares the estimate with it.
    ledger.ceiling_seconds = ledger.consumed_seconds + max(0.0, remaining - SAFETY_SECONDS)

    position = {str(k): i for i, k in enumerate(data.keys)}
    features = data.features[[position[k] for k in subset.keys]]
    level = dict(ARMS)[arm]
    result = run_campaign(
        backend=backend, transpiled=circuits["conventional"], observable=model.observable,
        features=features, weights=weights, shots=SHOTS, ledger=ledger, submit=submit,
        subset_hash=subset.content_hash(), weights_hash=hash_file(weights_path),
        arms=((arm, level),),
    )
    file_name, entry_name = campaign_name(tag, arm, submit, control)
    campaign_path = save_campaign(result, out_dir / file_name)
    payload = json.loads(campaign_path.read_text(encoding="utf-8"))
    payload["account_profile"] = account
    payload["layout"] = layout
    payload["layout_pinned"] = initial_layout is not None
    payload["paired_control"] = control
    campaign_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if submit:
        ledger.save(ledger_file)

    record = {
        "dataset": dataset, "arm": arm, "mode": "SUBMIT" if submit else "DRY RUN",
        "account_profile": account, "backend": info.name,
        "backend_pinned": backend_name is not None,
        "layout": layout, "layout_pinned": initial_layout is not None,
        "paired_control": control,
        "live_remaining_before_seconds": remaining,
        "model_config": provenance.describe()["model_config"],
        "live_two_qubit_gates": len(coverage.live_two_qubit),
        "total_two_qubit_gates": coverage.n_two_qubit,
        "transpilation": transpile_metrics, "subset_hash": subset.content_hash(),
        "plan_declared_at": plan.declared_at,
        "mitigation_plan_declared_at": mitigation_plan.declared_at if mitigation_plan else None,
        "jobs": [j.as_row() for j in result.jobs],
    }
    manifest = Manifest(default_manifest_path(root), root=root)
    manifest.record_entry(entry_name, record)
    if submit:
        upstream = ["r2_hardware_analysis_plan"]
        if mitigation_plan:
            upstream.append("r2_hardware_mitigation_plan")
        manifest.record_artifact(entry_name, campaign_path, stage=STAGE,
                                 stage_version=STAGE_VERSION, upstream=upstream,
                                 extra={"account_profile": account})
        manifest.record_artifact(ledger_artifact(account), ledger_file, stage=STAGE,
                                 stage_version=STAGE_VERSION,
                                 extra={"account_profile": account})
    manifest.save()
    if not submit:
        # A dry run must leave nothing that looks like a result.
        campaign_path.unlink(missing_ok=True)
    return record
```
`src/qml_colon/hardware/round2_campaign.py`, lines 137–141

```python
def ledger_path(root: Path, account: str | None) -> Path:
    """One ledger per account: allowances are per account and never pooled."""
    if account in (None, DEFAULT_PROFILE):
        return hardware_dir(root) / "cost_ledger.json"
    return hardware_dir(root) / f"cost_ledger_{account}.json"
```
`src/qml_colon/hardware/round2_campaign.py`, lines 184–193

```python
def paired_layout(root: Path, tag: str) -> list[int]:
    """The physical qubits the dataset's mitigated arm ran on: what its control must use."""
    path = hardware_dir(root) / f"campaign_{tag}_mitigated.json"
    layout = json.loads(path.read_text(encoding="utf-8")).get("layout") if path.is_file() else None
    if not layout:
        raise Round2HardwareError(
            f"no recorded layout for the {tag} mitigated arm at {path}; run the arm first, "
            "or give --layout"
        )
    return list(layout)
```

### 16.3.10 Weights carry their circuit

Every weights file has a `.config.json` sidecar naming its circuit (readout qubit,
reps, encoding). Evaluators build the circuit from it, never from defaults, so
round-1 weights can never be scored on the round-2 circuit by accident.

`src/qml_colon/quantum/provenance.py`, lines 124–145

```python
def load_model_for_weights(
    weights_path: Path,
) -> tuple[np.ndarray, QuantumModel, WeightsProvenance]:
    """Weights, the circuit they belong to, and how that circuit was determined.

    Refuses when the weight count does not match the circuit's trainable
    parameters, since that means the weights cannot belong to it.
    """
    weights_path = Path(weights_path)
    if not weights_path.is_file():
        raise ProvenanceError(f"no weights at {weights_path}")
    provenance = read_provenance(weights_path)
    model = build_model(provenance.config)
    weights = np.load(weights_path)
    if len(weights) != model.num_weights:
        raise ProvenanceError(
            f"{weights_path.name} holds {len(weights)} weights but its "
            f"{'inferred' if provenance.inferred else 'recorded'} configuration "
            f"has {model.num_weights} trainable parameters; these weights were "
            "trained on a different circuit"
        )
    return weights, model, provenance
```

### 16.3.11 Comparing hardware with the simulator

For each run, the analysis recomputes the ideal (noise-free) values for the same
100 images and compares. Signal retention is the scale of hardware on ideal; the
fitted offset catches a shift; flips up and down count decisions that crossed the
threshold. Mitigation is compared with an unmitigated run on the same images.

`src/qml_colon/analysis/round2_hardware.py`, lines 59–64

```python
def signal_retention(ideal: np.ndarray, hardware: np.ndarray) -> float:
    """Least-squares scale of hardware on ideal through the origin: 1 keeps it all.

    Noise pulls expectation values toward zero; this is how much survives.
    """
    return float((hardware @ ideal) / (ideal @ ideal))
```
`src/qml_colon/analysis/round2_hardware.py`, lines 67–88

```python
def deviation_summary(ideal: np.ndarray, hardware: np.ndarray, threshold: float) -> dict:
    """How hardware departs from ideal: scale, offset, spread, and decisions that flip.

    The fit `hardware = slope * ideal + offset` separates shrinkage toward zero
    (noise) from a shift (e.g. decay toward |0>, which pushes <Z> up). A shift can
    move values across the threshold in one direction only -- `flips_up` against
    `flips_down` shows which.
    """
    deviation = np.abs(hardware - ideal)
    slope, offset = np.polyfit(ideal, hardware, 1)
    above_ideal, above_hw = ideal > threshold, hardware > threshold
    return {
        "signal_retention": signal_retention(ideal, hardware),
        "fit_slope": float(slope),
        "fit_offset": float(offset),
        "mean_abs_deviation": float(deviation.mean()),
        "max_abs_deviation": float(deviation.max()),
        "correlation_with_ideal": float(np.corrcoef(ideal, hardware)[0, 1]),
        "disagreements": int((above_hw != above_ideal).sum()),
        "flips_up": int((above_hw & ~above_ideal).sum()),
        "flips_down": int((above_ideal & ~above_hw).sum()),
    }
```
`src/qml_colon/analysis/round2_hardware.py`, lines 97–113

```python
def mitigation_summary(ideal: np.ndarray, unmitigated: np.ndarray, mitigated: np.ndarray,
                       labels: np.ndarray, groups: np.ndarray, threshold: float,
                       significance: float = 0.05) -> dict:
    """Resilience 2 against resilience 0 on the same samples (the addendum's comparison)."""
    before = float(np.abs(unmitigated - ideal).mean())
    after = float(np.abs(mitigated - ideal).mean())
    diff, low, high, p, n_groups = paired_group_test(
        labels, unmitigated, mitigated, groups, threshold, n_boot=N_BOOT, seed=SEED
    )
    return {
        "mean_abs_deviation_unmitigated": before,
        "mean_abs_deviation_mitigated": after,
        "absolute_reduction": before - after,
        "relative_reduction": (before - after) / before if before else None,
        "accuracy_difference": diff, "ci": [low, high], "p_value": p, "n_groups": n_groups,
        "conclusive": bool(p < significance and not (low <= 0.0 <= high)),
    }
```
`src/qml_colon/analysis/hardware_analysis.py`, lines 79–129

```python
def paired_group_test(
    labels: np.ndarray,
    values_a: np.ndarray,
    values_b: np.ndarray,
    groups: np.ndarray,
    decision_threshold: float,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = 0,
    confidence: float = 0.95,
) -> tuple[float, float, float, float, int]:
    """Paired bootstrap over prototype groups (design D7).

    Both arms are resampled through the *same* group draw, so the paired
    structure is preserved: the comparison asks whether B beats A on the same
    tissue, not whether two independent samples differ.

    Returns (difference, ci_low, ci_high, p_value, n_groups).
    """
    labels = np.asarray(labels).reshape(-1)
    values_a = np.asarray(values_a).reshape(-1)
    values_b = np.asarray(values_b).reshape(-1)
    groups = np.asarray(groups).reshape(-1)

    correct_a = ((values_a > decision_threshold).astype(np.int8) == labels).astype(float)
    correct_b = ((values_b > decision_threshold).astype(np.int8) == labels).astype(float)
    observed = float(correct_b.mean() - correct_a.mean())

    unique = np.unique(groups)
    rows_by_group = {g: np.flatnonzero(groups == g) for g in unique}
    rng = np.random.default_rng(seed)

    differences = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        drawn = rng.choice(unique, size=len(unique), replace=True)
        rows = np.concatenate([rows_by_group[g] for g in drawn])
        differences[i] = correct_b[rows].mean() - correct_a[rows].mean()

    alpha = (1.0 - confidence) / 2.0
    low = float(np.quantile(differences, alpha))
    high = float(np.quantile(differences, 1.0 - alpha))

    # Two-sided bootstrap p-value: how often the resampled difference sits on
    # the opposite side of zero from the observed one.
    tail = (
        float((differences <= 0).mean())
        if observed >= 0
        else float((differences >= 0).mean())
    )
    p_value = min(1.0, 2.0 * tail)

    return observed, low, high, p_value, len(unique)
```

### 16.3.12 The two controls, with rules fixed before they ran

`scripts/r2_layout_control.py`, lines 77–79

```python
def retention(values: np.ndarray, ideal: np.ndarray) -> float:
    """Least-squares scale of hardware on ideal, through the origin."""
    return float((values @ ideal) / (ideal @ ideal))
```
`scripts/r2_layout_control.py`, lines 82–88

```python
def verdict(r: float, question: str = "mitigation-or-qubits") -> str:
    high, low, _ = QUESTIONS[question]
    if r >= UPPER:
        return high
    if r <= LOWER:
        return low
    return "inconclusive"
```

### 16.3.13 The light-cone analysis (why round 2 reads qubit 7)

It perturbs each input, each weight and each CX gate under random draws and
records which ones move ⟨Z⟩. Structural zeros hold for every setting, so a
dependence missed by every draw has probability zero. It reads no data, and
training refuses a readout that cannot see every input.

`src/qml_colon/quantum/coverage.py`, lines 100–150

```python
def analyse(
    config: ModelConfig,
    draws: int = DEFAULT_DRAWS,
    n_samples: int = DEFAULT_SAMPLES,
    seed: int = 0,
    include_gates: bool = True,
) -> Coverage:
    """Exact, data-independent coverage of ``config``'s readout."""
    model = build_model(config)
    rng = np.random.default_rng(seed)
    n_features = len(model.input_params)
    n_weights = model.num_weights

    seen: set[int] = set()
    live_w: set[int] = set()
    live_g: set[int] = set()
    for _ in range(draws):
        x = rng.uniform(0.0, np.pi, (n_samples, n_features))
        w = rng.uniform(-np.pi, np.pi, n_weights)
        base = _expectations(model, x, w)
        for i in range(n_features):
            if i in seen:
                continue
            xp = x.copy()
            xp[:, i] = rng.uniform(0.0, np.pi, n_samples)
            if np.abs(_expectations(model, xp, w) - base).max() > TOLERANCE:
                seen.add(i)
        for j in range(n_weights):
            if j in live_w:
                continue
            wp = w.copy()
            wp[j] += rng.uniform(0.5, 2.5)
            if np.abs(_expectations(model, x, wp) - base).max() > TOLERANCE:
                live_w.add(j)
        if include_gates:
            # A handful of rows suffices: a live gate moves the output generically.
            live_g |= _live_two_qubit(model, x[:4], w, base[:4])

    two_qubit = [
        tuple(model.circuit.find_bit(q).index for q in inst.qubits)
        for inst in model.circuit.data
        if inst.operation.name in TWO_QUBIT_GATES
    ]
    return Coverage(
        n_features=n_features,
        features_seen=tuple(sorted(seen)),
        n_weights=n_weights,
        live_weights=tuple(sorted(live_w)),
        n_two_qubit=len(two_qubit),
        live_two_qubit=tuple((n, two_qubit[n]) for n in sorted(live_g)),
    )
```

---

## 16.4 The formulas

Symbols: $x \in [0,\pi]^8$ is one image's 8 features; $\theta \in \mathbb{R}^{32}$
the trained weights; $f(x;\theta) \in [-1,1]$ the model's output; $t$ the decision
threshold; $S$ the shot count; $N$ the number of images.

### A. Features (`features/reduce.py`)

PCA to 8 components and min–max scaling to $[0,\pi]$, both **fitted on training
rows only**:

$$z = W_8^{\top}(h - \mu_{\text{train}}), \qquad
x_j = \pi \,\frac{z_j - \min_{\text{train}} z_j}{\max_{\text{train}} z_j - \min_{\text{train}} z_j},
\quad x_j \text{ clipped to } [0,\pi]$$

where $h$ is the 512-d ResNet18 feature vector. Why $[0,\pi]$: one encoded qubit
gives $\langle Z\rangle = \cos x_j$, which is one-to-one on $[0,\pi]$. Past $\pi$,
two different features would give the same angle.

### B. The circuit (`quantum/model.py`)

$$R_Y(\alpha) = \begin{pmatrix}\cos\frac{\alpha}{2} & -\sin\frac{\alpha}{2}\\[2pt]
\sin\frac{\alpha}{2} & \cos\frac{\alpha}{2}\end{pmatrix}, \qquad
|\psi(x)\rangle = \bigotimes_{j=0}^{7} R_Y(x_j)\,|0\rangle$$

RealAmplitudes with $r$ repetitions on $n$ qubits (linear entanglement) is
$r$ times [a layer of $R_Y(\theta)$, then the CX ladder
$\mathrm{CX}_{0,1}\mathrm{CX}_{1,2}\cdots\mathrm{CX}_{6,7}$], then one more
$R_Y(\theta)$ layer:

$$\#\theta = n(r+1) = 8\cdot 4 = 32, \qquad \#\mathrm{CX} = (n-1)\,r = 7\cdot 3 = 21$$

(round 1: $r=2$, so 24 weights and 14 CX). The output and the decision:

$$f(x;\theta) = \langle\psi(x)|\,U(\theta)^{\dagger}\,Z_7\,U(\theta)\,|\psi(x)\rangle,
\qquad \hat y = \mathbb{1}\left[f(x;\theta) > t\right]$$

$t = 0$ was declared in advance; the calibrated threshold (section I) is reported
alongside.

### C. Training (`training/loop.py`)

Labels map to the observable's range, $y = 2\,\text{label} - 1 \in \{-1,+1\}$, and the
loss is mean squared error (optionally class-weighted):

$$L(\theta) = \frac{1}{B}\sum_{i=1}^{B} w_{c_i}\,\big(f(x_i;\theta) - y_i\big)^2,
\qquad w_c = \frac{N/(2N_c)}{\operatorname{mean}_c\,[N/(2N_c)]}$$

Why the weights exist: with $\pm1$ targets, the best *constant* prediction under
unweighted MSE is

$$c^{*} = \arg\min_c\; p(c-1)^2 + (1-p)(c+1)^2 = 2p - 1$$

where $p$ is the share of class $+1$. On NCT-CRC, $p = 0.625$ gives $c^{*} = +0.25$,
not 0. Gradients are exact **parameter-shift** derivatives (the qiskit default):

$$\frac{\partial f}{\partial \theta_k} = \tfrac12\Big[f(\theta_k + \tfrac{\pi}{2}) - f(\theta_k - \tfrac{\pi}{2})\Big]$$

Optimiser: Adam, learning rate 0.2, 20 epochs. The epoch kept is the best on
validation ROC-AUC in round 2 (round 1 used validation accuracy).

### D. The readout light cone (`quantum/coverage.py`)

Work backwards from the measurement (the Heisenberg picture):
$O = U^{\dagger} Z_7\, U$. A CX moves Pauli operators like this:

$$\mathrm{CX}\,(Z_t)\,\mathrm{CX} = Z_c Z_t, \qquad \mathrm{CX}\,(X_c)\,\mathrm{CX} = X_c X_t,
\qquad \mathrm{CX}\,(Z_c)\,\mathrm{CX} = Z_c, \qquad \mathrm{CX}\,(X_t)\,\mathrm{CX} = X_t$$

So $Z$ spreads from target to control, and $X$ from control to target.
- **$Z_7$**: qubit 7 is the *last target* of the ladder. Undoing the ladder from its
  last gate, $Z_7 \to Z_6 Z_7 \to Z_5 Z_6 Z_7 \to \cdots \to Z_0 Z_1 \cdots Z_7$, so it reaches every qubit
  within one layer.
- **$Z_0$**: qubit 0 is only ever a control. It spreads only through the $X$ part
  the rotations create, by one qubit per layer, so two layers reach qubits 0–2.

| readout | inputs it can see | live weights | live CX |
|---|---|---|---|
| round 1, $Z_0$, $r=2$ | 3 of 8 (PCA 1–3) | 6 of 24 | 3 of 14 |
| round 2, $Z_7$, $r=3$ | 8 of 8 | 25 of 32 | 21 of 21 |

(The 7 dead weights in round 2 are final rotations on qubits 0–6, after the last
CX, too late to reach qubit 7.)

### E. Measurement and shot noise (`analysis/shot_noise.py`)

Each shot returns $\pm1$, so with $S$ shots the estimate of $f$ has standard error

$$\sigma = \sqrt{\frac{1 - f^{2}}{S}} \;\le\; \frac{1}{\sqrt S} = \frac{1}{\sqrt{4096}} = 0.0156$$

The code uses the worst case $1/\sqrt S$. The decision margin of one sample is
$m = |f - t|$; a sample is "at risk" if $m < 2\sigma$. In round 1 the median margin
was 0.4521, about 29 times $\sigma$.

### F. Hardware cost and budget (`hardware/cost.py`, `hardware/round2_campaign.py`)

$$\widehat{T} = N \cdot S \cdot m_\rho \cdot c \cdot k + T_0, \qquad
c = 2.71\times10^{-4}\ \text{s/shot},\; k = 1.3,\; T_0 = 2\ \text{s},\;
m_0 = 1,\; m_2 = 3.22$$

| run | estimate $\widehat T$ | measured |
|---|---|---|
| resilience 0: $100\cdot4096\cdot1\cdot c\cdot k + 2$ | 146.3 s | 110 s |
| resilience 2: $100\cdot4096\cdot3.22\cdot c\cdot k + 2$ | 466.7 s | 356–357 s |

Gate and ceiling, per account:

$$\text{submit only if}\quad T_{\text{used}} + \widehat T \le C, \qquad
C = T_{\text{used}} + \max\!\big(0,\; R_{\text{live}} - 15\ \text{s}\big)$$

where $R_{\text{live}}$ is what IBM reports as remaining. The Open Plan gives each
account 600 s per **rolling 28 days**.

### G. Error mitigation (IBM resilience level 2)

**Zero-noise extrapolation.** Run the circuit at amplified noise levels
$\lambda \in \{1, 3, 5\}$ (repeating gates as $G\,G^{\dagger}G$ leaves the operation
unchanged but triples its noise), fit a decaying curve to $f(\lambda)$, and read it
at $\lambda = 0$. A linear fit through $\lambda = 1, 3$ gives the intuition:

$$f(0) \approx \frac{3 f(1) - f(3)}{2}$$

IBM tried exponential then linear models and chose exponential for every sample.
Measured on LC25000, as signal kept: 0.467 at $\lambda=1$, 0.408 at 3, 0.365 at 5,
extrapolated to 0.496. **Twirling** randomises Pauli frames around gates, so
coherent errors average into random ones that extrapolation can handle. **TREX**
corrects readout errors.

### H. Hardware against the simulator (`analysis/round2_hardware.py`)

With $g_i$ the ideal value and $h_i$ the hardware value for image $i$:

$$\text{signal kept } s = \frac{\sum_i h_i g_i}{\sum_i g_i^{2}}, \qquad
h_i \approx a\,g_i + b \;\;(\text{fitted slope } a,\ \text{offset } b)$$

$$D = \frac1N\sum_i |h_i - g_i|, \qquad
\text{disagreements} = \sum_i \mathbb{1}\big[(h_i > t) \ne (g_i > t)\big]$$

- **Flips up**: $g_i \le t < h_i$. **Flips down**: $h_i \le t < g_i$. An offset
  $b$ moves flips one way only.
- **Mitigation, on the same images:** reduction $= D_{\text{res}0} - D_{\text{res}2}$,
  relative $= \text{reduction}/D_{\text{res}0}$.

### I. Statistics (`analysis/metrics.py`, `analysis/nct_evaluate.py`, `analysis/hardware_analysis.py`)

$$\text{balanced accuracy} = \tfrac12\left(\frac{TP}{TP+FN} + \frac{TN}{TN+FP}\right),
\qquad \text{ROC-AUC} = P\big(f(x^{+}) > f(x^{-})\big)$$

(AUC 0.5 is chance; it needs no threshold.)

**Group bootstrap** (all intervals): LC25000's 10,000 images come from 506
source tiles, so images are not independent. Each of $B = 2000$ replicates draws
the $G$ groups with replacement and pools their images. The 95% interval is the
2.5% and 97.5% quantiles; on NCT-CRC each image is its own group.

**Paired test** between two runs on the same images. With
$\Delta = \text{acc}_B - \text{acc}_A$ and $\Delta^{*}$ its bootstrap replicates
(same groups for both runs):

$$p = \min\!\Big(1,\; 2\,P^{*}\big(\Delta^{*} \le 0\big)\Big)\ \ \text{if}\ \Delta \ge 0
\quad(\text{else } \Delta^{*} \ge 0)$$

A result is called conclusive only if $p < 0.05$ **and** the interval excludes 0.

**Below chance:** $P(\text{AUC} < 0.5)$ is the share of bootstrap replicates with
AUC below 0.5. Round 1's class-weighted arm scored 1.000, meaning its ranking was
inverted.

**Calibrated threshold:** the $t$ that maximises balanced accuracy **on
validation**, searched over midpoints of 512 score quantiles. NCT-CRC:
$t^{*} = -0.0856$.

**Covariate shift:** $\delta_j = (\bar z^{\text{test}}_j - \bar z^{\text{train}}_j)/\operatorname{sd}^{\text{train}}_j$
per PCA component. The largest shift the round-1 circuit could see was 0.53 SD.

### J. Selection, fixed before results (`round2.py`)

$$\text{chosen} = \arg\min_{\{c\,:\,\text{AUC}_{\text{val}}(c)\,\ge\,\max - 0.005\}}
\big(\#\mathrm{CX},\ \#\theta,\ \text{encoding reps}\big)$$

That is, the highest validation AUC, with anything within 0.005 counted as a tie,
and ties going to the cheapest circuit. Both datasets independently chose
RY ×1, RealAmplitudes ×3, readout $Z_7$.

---

## 16.5 The numbers to quote

**Round 1** (`ibm_marrakesh`, 17 Aug, LC25000, readout $Z_0$): resilience 0 matched
the simulator on all 100 images (0 disagreements, deviation 0.0282, correlation
0.9992), using 111 QPU-seconds. Resilience 2 lowered the deviation by 35%
(0.0182), with no accuracy change (0.98 → 0.97, inconclusive), using 357 s.

**Round 2** (`ibm_kingston`, readout $Z_7$, 100 images, 4,096 shots), in the order
the runs happened:

| run | qubits | account | QPU s | signal kept | deviation | disagreements | accuracy |
|---|---|---|---|---|---|---|---|
| LC25000, res 0, 7 Oct | 55–94 | primary | 110 | 0.850 | 0.0644 | 2 | 0.91 |
| NCT-CRC, res 0, 7 Oct | 55–94 | primary | 110 | 0.851 | 0.0414 | 1 | 0.78 |
| LC25000, res 2, 8 Oct | 0–23 | teammate | 356 | 0.496 | 0.2122 | 2 | 0.93 |
| LC25000, res 0, same-qubit control | 0–23 | teammate | 110 | 0.435 | 0.2382 | 3 | 0.94 |
| LC25000, res 0, qubits-or-day check | 55–94 | primary | 110 | 0.859 | 0.0604 | 0 | 0.91 |
| NCT-CRC, res 2, 8 Oct | 0–23 | teammate 2 | 356 | 0.463 | 0.1420 | 10 | 0.89 |
| NCT-CRC, res 0, paired control | 0–23 | teammate 3 | 110 | 0.423 | 0.1526 | 12 | 0.91 |

Simulator accuracy on these subsets: LC25000 0.91, NCT-CRC 0.79.

**Three sentences:**
- The same circuit, on one device on one day, kept 0.859 of its signal on one chain
  of qubits and 0.435 on another. Placement mattered more than mitigation.
- On the same qubits, mitigation lowered the deviation by 11% (LC25000) and 7%
  (NCT-CRC), with no detectable change in accuracy.
- Hardware accuracy above the simulator's (0.89–0.91 against 0.79) is an artefact.
  On poorer qubits the outputs shift up by about 0.06, which happens to correct a
  miscalibrated zero threshold. At the calibrated threshold it disappears
  (simulator 0.89, paired control 0.86).

---

## 16.6 Commands

```powershell
# which accounts are configured (names only)
.venv\Scripts\python.exe -c "from qml_colon.credentials import available_profiles; print(available_profiles())"

# dry run (spends nothing), then the real run, on a chosen account and device
.venv\Scripts\python.exe -m qml_colon.hardware.round2_campaign --dataset nct-crc --arm mitigated --account teammate2 --backend ibm_kingston
.venv\Scripts\python.exe -m qml_colon.hardware.round2_campaign --dataset nct-crc --arm mitigated --account teammate2 --backend ibm_kingston --submit

# its paired control: no mitigation, the same physical qubits, the same day
.venv\Scripts\python.exe -m qml_colon.hardware.round2_campaign --dataset nct-crc --arm unmitigated --as-control --account teammate3 --backend ibm_kingston --submit

# analysis and figures, from recorded results only
.venv\Scripts\python.exe -m qml_colon.analysis.round2_hardware
.venv\Scripts\python.exe -m qml_colon.analysis.figures
```

---

## 16.7 Questions your mentor may ask, and where the answer is

| question | answer in |
|---|---|
| How does one image become one hardware number? | 16.1; formulas A, B; `build_pub` |
| Why 100 images and 4,096 shots? | cost (F) and shot noise (E): $\sigma = 0.0156$ against a median margin of 0.45 |
| How do you stop overspending? | `estimate`, `CostLedger.check`, live ceiling (F) |
| Why read qubit 7 and not qubit 0? | light cone (D), `coverage.analyse`, figure `light_cone.png` |
| What does error mitigation actually do here? | G; it cut the deviation by 7–11% on the same qubits |
| Why does hardware sometimes beat the simulator? | H (offset and flips up); 16.5, third sentence |
| How do you know it was the qubits and not the day? | the qubits-or-day check: 0.859 against 0.435 on the same day |
| Are the intervals trustworthy with augmented images? | group bootstrap (I) |
| Did you tune on the test set? | selection rule (J); the test split was evaluated once (`round2.evaluate`) |
| Several IBM accounts? | each is a team member's own; one ledger per account (`ledger_path`) |

---

**Previous:** `15-external-validation.md` · **Start:** `00-START-HERE.md`
