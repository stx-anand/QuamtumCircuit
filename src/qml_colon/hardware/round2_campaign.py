"""Round-2 hardware campaign: the full-coverage readout on real hardware.

Design R11 (openspec/changes/fix-readout-light-cone), amended 2026-10-08.
Priority:

  1. LC25000 round-2 model, resilience 0, the frozen round-1 subset
  2. NCT-CRC round-2 model, resilience 0, a new frozen class-balanced subset
  3. LC25000 round-2 model, resilience 2
  4. NCT-CRC round-2 model, resilience 2 (added by the amendment)

Arms 3 and 4 are governed by a mitigation addendum to the analysis plan,
written once before the first mitigated job.

Each IBM account has its own allowance and its own cost ledger. ``--account``
names the credentials profile (a team member's own account); the ledger, the
campaign record and the manifest all record which account ran each arm.

Two differences from the round-1 campaign, both deliberate:

* **The ceiling is live.** The round-1 ledger is cumulative across months, so it
  still counts August's 468 s against a 600 s ceiling. Here the ceiling for a
  submission is whatever IBM reports as remaining in the current period, read
  immediately before the run.
* **The weights carry their circuit.** The round-2 readout is on qubit 7 with
  reps chosen by validation screening; the circuit is built from the weights'
  sidecar, never from defaults.

Dry run by default. ``--submit`` spends metered QPU time.

    python -m qml_colon.hardware.round2_campaign --priority            # dry run
    python -m qml_colon.hardware.round2_campaign --priority --submit   # spends QPU
    python -m qml_colon.hardware.round2_campaign --dataset lc25000 --arm mitigated \
        --account teammate --backend ibm_kingston --submit
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from qml_colon.credentials import DEFAULT_PROFILE, CredentialsError, load_credentials
from qml_colon.hardware import cost as cost_module
from qml_colon.hardware.backends import BackendError, _service, resolve_backend
from qml_colon.hardware.execution import ARMS, run_campaign, save_campaign
from qml_colon.hardware.plan import AnalysisPlan, PlanError
from qml_colon.hardware.subset import EvaluationSubset, SubsetError, draw_subset, validate_subset
from qml_colon.manifest.store import Manifest, default_manifest_path, hash_file, repo_root
from qml_colon.quantum import coverage as coverage_module
from qml_colon.quantum.provenance import ProvenanceError, load_model_for_weights
from qml_colon.quantum.transpile import transpile_both
from qml_colon.training.data import TrainingData

STAGE = "hardware.round2_campaign"
STAGE_VERSION = "2"

SHOTS = 4096
SUBSET_SIZE = 100
SEED = 20260816
#: Keep this much of the live allowance unspent, against estimation error.
SAFETY_SECONDS = 15.0

DATASETS = {
    "lc25000": {"tag": "lc", "features_dir": None, "split_path": None,
                # Round 1's frozen subset: same samples, so rounds compare directly.
                "subset": "artifacts/analysis/evaluation_subset.json"},
    "nct-crc": {"tag": "nct", "features_dir": "artifacts/nct",
                "split_path": "artifacts/nct/split.json",
                "subset": "artifacts/round2/nct/hardware/evaluation_subset.json"},
}
PRIORITY = (
    ("lc25000", "unmitigated"),
    ("nct-crc", "unmitigated"),
    ("lc25000", "mitigated"),
    ("nct-crc", "mitigated"),
)
MITIGATION_PLAN = "analysis_plan_mitigation.json"

def make_plan() -> AnalysisPlan:
    """Built when written, so its declared_at is the writing time."""
    return AnalysisPlan(
    arms=["ideal", "unmitigated", "mitigated"],
    primary_comparison=(
        "round-2 hardware versus round-2 ideal on the frozen subset, set against "
        "round 1's hardware-versus-ideal agreement"
    ),
    hypotheses=[
        "Round 1's readout had 3 of 14 CX gates inside its light cone; round 2's has "
        "all of them. Round-2 hardware agrees with ideal less closely than round 1 did.",
        "Hardware accuracy on the round-2 model is below its ideal accuracy.",
    ],
)


def make_mitigation_plan() -> AnalysisPlan:
    """The addendum governing arms 3 and 4, built when written."""
    return AnalysisPlan(
        arms=["unmitigated", "mitigated"],
        primary_comparison=(
            "round-2 resilience 2 versus resilience 0 on the same frozen subset: mean "
            "|hardware - ideal| and paired accuracy"
        ),
        hypotheses=[
            "Resilience 2 reduces mean |hardware - ideal| relative to resilience 0 "
            "(round 1: 0.0282 -> 0.0182, a 35% reduction).",
            "Because all of round 2's gates are in the readout's light cone, the absolute "
            "reduction is larger than round 1's 0.0100.",
            "Resilience 2 does not change accuracy detectably relative to resilience 0 "
            "(round 1: inconclusive).",
        ],
        notes=[
            "Intervals resample prototype groups (LC25000) or images (NCT-CRC), as for "
            "the unmitigated arms.",
            "The mitigated arms run on later dates than their unmitigated pairs "
            "(2026-10-07) and may run on a different account; the device is pinned to "
            "the one the unmitigated arms used. Calibration drift between dates is a "
            "confound and is reported, not corrected.",
            "A difference indistinguishable from zero is reported as inconclusive.",
            "NCT-CRC resilience 2 was added on 2026-10-08, before any round-2 "
            "mitigated job ran.",
        ],
    )


class Round2HardwareError(RuntimeError):
    """Raised when the round-2 campaign cannot be set up."""


def live_remaining_seconds(service=None) -> float:
    usage = (service or _service()).usage()
    return float(usage["usage_remaining_seconds"])


def ledger_path(root: Path, account: str | None) -> Path:
    """One ledger per account: allowances are per account and never pooled."""
    if account in (None, DEFAULT_PROFILE):
        return hardware_dir(root) / "cost_ledger.json"
    return hardware_dir(root) / f"cost_ledger_{account}.json"


def ledger_artifact(account: str | None) -> str:
    if account in (None, DEFAULT_PROFILE):
        return "r2_hardware_cost_ledger"
    return f"r2_hardware_cost_ledger_{account}"


def hardware_dir(root: Path) -> Path:
    return root / "artifacts" / "round2" / "hardware"


def declare_plan(root: Path) -> AnalysisPlan:
    """Written once, before the first round-2 job (as round 1 required)."""
    path = hardware_dir(root) / "analysis_plan.json"
    if path.is_file():
        return AnalysisPlan.load(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    make_plan().save(path)
    manifest = Manifest(default_manifest_path(root), root=root)
    manifest.record_artifact("r2_hardware_analysis_plan", path, stage=STAGE,
                             stage_version=STAGE_VERSION)
    manifest.save()
    return AnalysisPlan.load(path)


def campaign_name(tag: str, arm: str, submit: bool, control: bool = False) -> tuple[str, str]:
    """(file name, manifest entry) for an arm's record.

    A dry run gets its own of both, so it can never delete or overwrite the record
    of a real submission -- including one that was withheld by the budget gate.
    A paired control (an arm re-run on another arm's exact qubits) is never named
    campaign_*, so it can never replace the arm it is paired with.
    """
    stem, entry = f"campaign_{tag}_{arm}", f"r2_{tag}_hardware_{arm}"
    if control:
        stem, entry = f"control_{tag}_{arm}", f"{entry}_control"
    if submit:
        return f"{stem}.json", entry
    return f"{stem}.dryrun.json", f"{entry}_dryrun"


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


def physical_layout(circuit) -> list[int] | None:
    """Virtual qubit i -> physical qubit, as the transpiler placed it."""
    layout = getattr(circuit, "layout", None)
    return list(layout.initial_index_layout(filter_ancillas=True)) if layout else None


def declare_mitigation_plan(root: Path) -> AnalysisPlan:
    """Written once, before the first round-2 mitigated job."""
    path = hardware_dir(root) / MITIGATION_PLAN
    if path.is_file():
        return AnalysisPlan.load(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    make_mitigation_plan().save(path)
    manifest = Manifest(default_manifest_path(root), root=root)
    manifest.record_artifact("r2_hardware_mitigation_plan", path, stage=STAGE,
                             stage_version=STAGE_VERSION,
                             upstream=["r2_hardware_analysis_plan"])
    manifest.save()
    return AnalysisPlan.load(path)


def _subset(dataset: str, data: TrainingData, root: Path) -> tuple[EvaluationSubset, Path]:
    spec = DATASETS[dataset]
    path = root / spec["subset"]
    if path.is_file():
        subset = EvaluationSubset.load(path)
    else:
        # Keys and labels only; no feature of the test split is read here.
        test_keys = sorted(data.split.images["test"])
        position = {str(k): i for i, k in enumerate(data.keys)}
        order = [position[k] for k in test_keys]
        subset = draw_subset(
            np.array(test_keys, dtype=object), data.labels[order], data.groups[order],
            size=SUBSET_SIZE, seed=SEED, split_hash=data.split.content_hash(),
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        subset.save(path)
        manifest = Manifest(default_manifest_path(root), root=root)
        manifest.record_artifact(f"r2_{spec['tag']}_hardware_subset", path, stage=STAGE,
                                 stage_version=STAGE_VERSION, seed=SEED)
        manifest.save()
    validate_subset(subset, data.split)
    return subset, path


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--priority", action="store_true", help="run R11's order")
    parser.add_argument("--dataset", choices=sorted(DATASETS))
    parser.add_argument("--arm", choices=[a for a, _ in ARMS])
    parser.add_argument("--account", default=None,
                        help="credentials profile: whose account (and allowance) runs this")
    parser.add_argument("--backend", default=None, help="pin a device instead of least busy")
    parser.add_argument("--layout", default=None,
                        help="pin physical qubits, comma-separated, virtual qubit order")
    parser.add_argument("--as-control", action="store_true",
                        help="record as the paired control; qubits default to the "
                             "dataset's mitigated arm's")
    parser.add_argument("--declare-mitigation-plan", action="store_true",
                        help="write the mitigation addendum now, and do nothing else")
    parser.add_argument("--submit", action="store_true", help="spends metered QPU time")
    args = parser.parse_args(argv)
    if args.declare_mitigation_plan:
        plan = declare_mitigation_plan(repo_root())
        print(f"mitigation addendum declared at {plan.declared_at}")
        return 0
    layout = [int(q) for q in args.layout.split(",")] if args.layout else None
    order = PRIORITY if args.priority else ((args.dataset, args.arm),)
    if not args.priority and not (args.dataset and args.arm):
        parser.error("give --priority, or both --dataset and --arm")
    try:
        for dataset, arm in order:
            row = run_arm(dataset, arm, args.submit, account=args.account,
                          backend_name=args.backend, initial_layout=layout,
                          control=args.as_control)
            jobs = ", ".join(f"{j['arm']}={j['status']}" for j in row["jobs"])
            print(f"{dataset:<8} {arm:<12} [{row['mode']}] {row['account_profile']} "
                  f"{row['backend']} qubits {row['layout']}"
                  f"{' (paired control)' if row['paired_control'] else ''}  "
                  f"live 2q {row['live_two_qubit_gates']}/{row['total_two_qubit_gates']}  "
                  f"remaining {row['live_remaining_before_seconds']:.0f}s  {jobs}")
            print(json.dumps(row["jobs"], indent=1)[:600])
    except (Round2HardwareError, SubsetError, PlanError, BackendError) as error:
        print(f"\nFAILED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
