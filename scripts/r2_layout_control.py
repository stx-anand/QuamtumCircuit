"""Exploratory diagnostic: was the mitigated arm's lost signal the qubits or the mitigation?

The round-2 LC25000 resilience-2 job (db3oquamb58s738851b0, 2026-10-08) kept
0.467 of the ideal signal at noise factor 1, against 0.850 for the resilience-0
job of 2026-10-07. Zero-noise extrapolation behaved (0.467 -> 0.496); the loss
was already there before it. The two jobs ran on different physical qubits,
because the transpiler re-chooses them from each day's calibration.

This runs resilience 0 -- no twirling, no readout mitigation, no ZNE -- on the
mitigated job's exact layout, on the same day and account. Declared, with its
decision rule, in docs/logs.md section 28 before submission:

  retention >= 0.75  the base-level loss belongs to the mitigation settings
  retention <= 0.55  it belongs to the qubits or the day; mitigation is cleared
  otherwise          mixed; reported as inconclusive

Exploratory: not part of design R11 or the mitigation addendum. Its record is
named diagnostic_*, so the round-2 analysis (which reads campaign_*) never
mistakes it for an arm.

    python scripts/r2_layout_control.py            # dry run
    python scripts/r2_layout_control.py --submit   # spends ~110 s of the teammate account

The same script answers a second question (declared in docs/logs.md section 29):
was 2026-10-08's loss the qubits, or the whole device that day? It re-runs
resilience 0 on the qubits of 2026-10-07 on the day of the first control:

  retention >= 0.75  those qubits were still good: the placement explains it
  retention <= 0.55  they were poor too: the device that day explains it

    python scripts/r2_layout_control.py --question qubits-or-day \
        --layout 55,59,75,74,73,79,93,94 --account default --record day_control --submit
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from qml_colon.credentials import load_credentials
from qml_colon.hardware import cost as cost_module
from qml_colon.hardware.backends import _service
from qml_colon.hardware.execution import run_campaign, save_campaign
from qml_colon.hardware.round2_campaign import (
    DATASETS,
    SAFETY_SECONDS,
    SHOTS,
    hardware_dir,
    ledger_artifact,
    ledger_path,
    live_remaining_seconds,
)
from qml_colon.hardware.subset import EvaluationSubset, validate_subset
from qml_colon.manifest.store import Manifest, default_manifest_path, hash_file, repo_root
from qml_colon.quantum.model import build_qnn
from qml_colon.quantum.provenance import load_model_for_weights
from qml_colon.training.data import TrainingData

STAGE = "hardware.r2_layout_control"
STAGE_VERSION = "1"
ACCOUNT = "teammate"
BACKEND = "ibm_kingston"
MITIGATED_JOB = "db3oquamb58s738851b0"
#: virtual qubit i -> physical qubit, read from the mitigated job's submitted circuit
LAYOUT = [0, 1, 2, 3, 16, 23, 22, 21]
UPPER, LOWER = 0.75, 0.55
#: question -> (reading if retention >= UPPER, reading if <= LOWER, where declared)
QUESTIONS = {
    "mitigation-or-qubits": ("mitigation settings", "qubits or day", "docs/logs.md section 28.5"),
    "qubits-or-day": ("qubits", "day", "docs/logs.md section 29"),
}


def retention(values: np.ndarray, ideal: np.ndarray) -> float:
    """Least-squares scale of hardware on ideal, through the origin."""
    return float((values @ ideal) / (ideal @ ideal))


def verdict(r: float, question: str = "mitigation-or-qubits") -> str:
    high, low, _ = QUESTIONS[question]
    if r >= UPPER:
        return high
    if r <= LOWER:
        return low
    return "inconclusive"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--submit", action="store_true", help="spends metered QPU time")
    parser.add_argument("--question", choices=sorted(QUESTIONS), default="mitigation-or-qubits")
    parser.add_argument("--layout", default=",".join(map(str, LAYOUT)),
                        help="physical qubits, virtual qubit order")
    parser.add_argument("--account", default=ACCOUNT)
    parser.add_argument("--record", default="layout_control",
                        help="names diagnostic_lc_<record>.json and r2_lc_hardware_<record>")
    args = parser.parse_args(argv)
    layout = [int(q) for q in args.layout.split(",")]
    account = args.account

    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    root = repo_root()
    weights_path = root / "artifacts" / "round2" / "lc" / "final" / "quantum_weights.npy"
    weights, model, provenance = load_model_for_weights(weights_path)
    data = TrainingData.load()
    subset = EvaluationSubset.load(root / DATASETS["lc25000"]["subset"])
    validate_subset(subset, data.split)
    position = {str(k): i for i, k in enumerate(data.keys)}
    features = data.features[[position[k] for k in subset.keys]]

    service = _service(load_credentials(profile=account))
    backend = service.backend(BACKEND)
    manager = generate_preset_pass_manager(optimization_level=3, backend=backend,
                                           initial_layout=layout)
    transpiled = manager.run(model.circuit)
    placed = transpiled.layout.initial_index_layout(filter_ancillas=True)
    two_qubit = sum(n for g, n in transpiled.count_ops().items() if g in ("cz", "ecr", "cx"))
    if placed != layout or two_qubit != 21:
        print(f"FAILED: layout {placed}, {two_qubit} two-qubit gates; expected {layout}, 21")
        return 1

    out_dir = hardware_dir(root)
    ledger_file = ledger_path(root, account)
    ledger = cost_module.CostLedger.load(ledger_file)
    remaining = live_remaining_seconds(service)
    ledger.ceiling_seconds = ledger.consumed_seconds + max(0.0, remaining - SAFETY_SECONDS)

    result = run_campaign(
        backend=backend, transpiled=transpiled, observable=model.observable,
        features=features, weights=weights, shots=SHOTS, ledger=ledger, submit=args.submit,
        subset_hash=subset.content_hash(), weights_hash=hash_file(weights_path),
        arms=(("unmitigated", 0),),
    )
    name = f"diagnostic_lc_{args.record}" + ("" if args.submit else ".dryrun") + ".json"
    path = save_campaign(result, out_dir / name)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.update({
        "exploratory": True, "account_profile": account, "layout": layout,
        "question": args.question, "compared_with_job": MITIGATED_JOB,
        "declared_in": QUESTIONS[args.question][2],
        "decision_rule": {f"{QUESTIONS[args.question][0]}_if_at_least": UPPER,
                          f"{QUESTIONS[args.question][1]}_if_at_most": LOWER},
    })
    job = result.jobs[0].as_row()
    print(f"[{'SUBMIT' if args.submit else 'DRY RUN'}] {account} {BACKEND} layout {placed}  "
          f"live remaining {remaining:.0f}s  -> {job['status']}  "
          f"estimate {result.estimates[0]['estimated_seconds']:.0f}s")

    values = payload.get("expectations", {}).get("unmitigated")
    if values:
        qnn = build_qnn(model, input_gradients=False, default_precision=0.0)
        ideal = np.asarray(qnn.forward(features, weights)).reshape(-1)
        r = retention(np.asarray(values, dtype=float), ideal)
        payload["retention"] = r
        payload["verdict"] = verdict(r, args.question)
        print(f"retention {r:.3f} (2026-10-07 on 55-94: 0.850; 2026-10-08 on 0-23: 0.435) "
              f"-> {payload['verdict']}")
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if not args.submit:
        path.unlink(missing_ok=True)
        return 0
    ledger.save(ledger_file)
    manifest = Manifest(default_manifest_path(root), root=root)
    manifest.record_artifact(f"r2_lc_hardware_{args.record}", path, stage=STAGE,
                             stage_version=STAGE_VERSION, upstream=["r2_lc_hardware_mitigated"],
                             extra={"exploratory": True, "account_profile": account,
                                    "question": args.question})
    manifest.record_artifact(ledger_artifact(account), ledger_file, stage=STAGE,
                             stage_version=STAGE_VERSION, extra={"account_profile": account})
    manifest.save()
    return 0 if job["status"] == "DONE" else 1


if __name__ == "__main__":
    sys.exit(main())
