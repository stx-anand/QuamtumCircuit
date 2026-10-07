"""Round 2: the readout fix, re-run on both datasets under the pre-registered protocol.

Round 1 measured ``Z`` on qubit 0, whose light cone covers qubits 0-2, so the
classifier used PCA components 0-2 only. Round 2 moves the readout to qubit 7
and re-runs both datasets. Every rule that decides what gets reported is fixed
in ``openspec/changes/fix-readout-light-cone/design.md`` (R1-R12), and recorded
to ``artifacts/round2/selection_rules.json`` before the first screening run.

    python -m qml_colon.round2 rules                     # declare the rules (once)
    python -m qml_colon.round2 run --dataset lc25000     # screen, select, final, evaluate
    python -m qml_colon.round2 run --dataset nct-crc
    python -m qml_colon.round2 control-b                 # round-1 mechanism control (R8)
    python -m qml_colon.round2 status

Every unit of work is skipped when its recorded output exists, so an
interrupted run resumes where it stopped. The two datasets run as separate
processes; the manifest merges concurrent saves.
"""

from __future__ import annotations

import argparse
import ctypes
import itertools
import json
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from qml_colon.manifest.store import Manifest, default_manifest_path, hash_file, repo_root, utc_now
from qml_colon.quantum import coverage as coverage_module
from qml_colon.quantum.model import ModelConfig, build_model

STAGE = "round2"
STAGE_VERSION = "1"

SEED = 20260816
SCREEN_EPOCHS = 3
FINAL_EPOCHS = 20
SELECTION_METRIC = "roc_auc"
TIE_BAND = 0.005
READOUT_QUBIT = 7
IMBALANCE_MARGIN = 0.05
DESIGN = Path("openspec/changes/fix-readout-light-cone/design.md")

DISCLOSURE = (
    "This test split was read in round 1, and once more on 2026-10-07 by an "
    "end-to-end smoke test of this runner (1 epoch of 64 samples per model, "
    "throwaway models, result seen but informing no choice). The round-2 "
    "configuration was selected on validation data and data-independent circuit "
    "analysis only, by a rule fixed before either read "
    "(openspec/changes/fix-readout-light-cone, design R2-R6)."
)


class Round2Error(RuntimeError):
    """Raised when the round-2 protocol would be violated."""


# --- datasets and candidates ---------------------------------------------------


@dataclass(frozen=True)
class Dataset:
    name: str
    tag: str
    features_dir: str
    split_path: str
    baselines: str


DATASETS = {
    "lc25000": Dataset(
        "lc25000", "lc", "artifacts/features", "artifacts/data/split.json",
        "artifacts/analysis/baselines.json",
    ),
    "nct-crc": Dataset(
        "nct-crc", "nct", "artifacts/nct", "artifacts/nct/split.json",
        "artifacts/nct/baselines.json",
    ),
}


@dataclass(frozen=True)
class Candidate:
    feature_map_reps: int
    ansatz_reps: int
    observable_qubit: int

    @property
    def tag(self) -> str:
        return f"fm{self.feature_map_reps}a{self.ansatz_reps}q{self.observable_qubit}"

    def config(self) -> ModelConfig:
        return ModelConfig(
            feature_map_reps=self.feature_map_reps,
            ansatz_reps=self.ansatz_reps,
            observable_qubit=self.observable_qubit,
        )


# R2. Stage A: the coverage dose-response at round 1's reps. Stage B: selection.
STAGE_A = tuple(Candidate(1, 2, q) for q in range(8))
STAGE_B = tuple(
    Candidate(fm, ar, READOUT_QUBIT) for fm, ar in itertools.product((1, 2), (1, 2, 3))
)


def all_candidates() -> list[Candidate]:
    seen, ordered = set(), []
    for c in (*STAGE_A, *STAGE_B):
        if c not in seen:
            seen.add(c)
            ordered.append(c)
    return ordered


# --- the rules record (R2-R4, declared before any result) ---------------------


def rules_payload(root: Path) -> dict:
    design = root / DESIGN
    return {
        "design": str(DESIGN),
        "design_sha256": hash_file(design) if design.is_file() else None,
        "seed": SEED,
        "screen_epochs": SCREEN_EPOCHS,
        "final_epochs": FINAL_EPOCHS,
        "selection_metric": SELECTION_METRIC,
        "screening_score": "best epoch's validation ROC-AUC",
        "stage_a": [c.tag for c in STAGE_A],
        "stage_a_purpose": "coverage dose-response; not used for selection",
        "stage_b": [c.tag for c in STAGE_B],
        "tie_band": TIE_BAND,
        "tie_breaks": ["fewest two-qubit gates", "fewest weights", "lower feature_map_reps"],
        "objective_rule": (
            f"class_weighted when |majority fraction - 0.5| > {IMBALANCE_MARGIN} "
            "in the training split"
        ),
        "test_reads_allowed_before_final_evaluation": 0,
    }


def declare_rules(root: Path | None = None, manifest_path: Path | None = None) -> dict:
    """Write the rules once; refuse if the code's rules have drifted since."""
    root = root or repo_root()
    path = root / "artifacts" / "round2" / "selection_rules.json"
    payload = rules_payload(root)
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        # The design's hash is evidence of which document was in force when the
        # rules were declared; editing prose later must not block a resume, so
        # it is recorded but not compared. The rules themselves are compared.
        volatile = {"declared_at", "design_sha256"}
        declared = {k: v for k, v in existing.items() if k not in volatile}
        current = {k: v for k, v in payload.items() if k not in volatile}
        if declared != current:
            changed = sorted(k for k in current if declared.get(k) != current[k])
            raise Round2Error(
                f"the round-2 rules differ from those declared at "
                f"{existing.get('declared_at')}: {changed}. Rules are fixed before "
                "results; a change must be recorded as a deviation, not overwritten."
            )
        return existing
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"declared_at": utc_now(), **payload}
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    manifest = Manifest(manifest_path or default_manifest_path(root), root=root)
    manifest.record_artifact("r2_selection_rules", path, stage=STAGE,
                             stage_version=STAGE_VERSION, seed=SEED)
    manifest.save()
    return record


def require_rules(root: Path) -> dict:
    path = root / "artifacts" / "round2" / "selection_rules.json"
    if not path.is_file():
        raise Round2Error("no declared rules; run `python -m qml_colon.round2 rules` first")
    return declare_rules(root)  # verifies no drift


# --- R3: the selection rule, as a pure function -----------------------------------


def select_configuration(rows: list[dict], tie_band: float = TIE_BAND) -> dict:
    """Highest score; ties within `tie_band` broken by cost, then reps.

    Each row needs: tag, score, two_qubit, weights, feature_map_reps.
    """
    if not rows:
        raise Round2Error("no screening results to select from")
    best = max(r["score"] for r in rows)
    tied = [r for r in rows if r["score"] >= best - tie_band]
    chosen = min(
        tied,
        key=lambda r: (r["two_qubit"], r["weights"], r["feature_map_reps"], r["tag"]),
    )
    return {
        "chosen": chosen["tag"],
        "best_score": best,
        "tied": sorted(r["tag"] for r in tied),
        "rule": f"max screening score; ties within {tie_band} -> fewest two-qubit "
        "gates, fewest weights, lower feature_map_reps",
    }


# --- helpers -------------------------------------------------------------------------


@contextmanager
def keep_awake():
    """Process-scoped: Windows will not sleep while this runs. Released on exit."""
    es_continuous, es_system_required = 0x80000000, 0x00000001
    kernel = getattr(getattr(ctypes, "windll", None), "kernel32", None)
    if kernel is not None:
        kernel.SetThreadExecutionState(es_continuous | es_system_required)
    try:
        yield
    finally:
        if kernel is not None:
            kernel.SetThreadExecutionState(es_continuous)


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def class_weighted_for(dataset: Dataset, root: Path) -> bool:
    """R4, computed from the training split rather than hard-coded."""
    from qml_colon.training.data import TrainingData

    data = TrainingData.load(features_dir=root / dataset.features_dir,
                             split_path=root / dataset.split_path)
    _, y, _ = data.access("train")
    p = float(np.mean(y))
    return abs(max(p, 1 - p) - 0.5) > IMBALANCE_MARGIN


def run_dir(root: Path, dataset: Dataset) -> Path:
    return root / "artifacts" / "round2" / dataset.tag


def candidate_cost(c: Candidate) -> dict:
    model = build_model(c.config())
    return {"two_qubit": model.metrics["two_qubit_gates"], "weights": model.num_weights}


def train_unit(root, dataset, candidate, out_dir, prefix, epochs, allow_incomplete) -> dict:
    """One training unit; skipped when its promoted weights and sidecar exist."""
    from qml_colon.quantum.provenance import sidecar_path
    from qml_colon.training import pipeline

    weights = out_dir / "quantum_weights.npy"
    if weights.is_file() and sidecar_path(weights).is_file():
        log(f"  {prefix}: already complete, skipping")
        manifest = Manifest(default_manifest_path(root), root=root)
        summary = manifest.get_entry(f"{prefix}training_run") or {}
        return {"skipped": True, "test_reads": summary.get("test_reads_during_training")}
    log(f"  {prefix}: training {epochs} epochs")
    summary = pipeline.run(
        epochs=epochs,
        seed=SEED,
        model_config=candidate.config(),
        output_dir=out_dir,
        features_dir=root / dataset.features_dir,
        split_path=root / dataset.split_path,
        artifact_prefix=prefix,
        class_weighted=class_weighted_for(dataset, root),
        selection_metric=SELECTION_METRIC,
        allow_incomplete_coverage=allow_incomplete,
        resume=True,
    )
    return {"skipped": False, "test_reads": summary.get("test_reads_during_training")}


def screening_row(out_dir: Path, candidate: Candidate) -> dict:
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    aucs = [e.get("validation_roc_auc", 0.0) for e in metrics["epochs"]]
    cov = coverage_module.analyse(candidate.config(), include_gates=False)
    return {
        "tag": candidate.tag,
        **asdict(candidate),
        "score": max(aucs),
        "validation_auc_by_epoch": aucs,
        "features_seen": list(cov.features_seen),
        **candidate_cost(candidate),
    }


# --- stages ---------------------------------------------------------------------------


def screen(dataset: Dataset, root: Path) -> dict:
    require_rules(root)
    base = run_dir(root, dataset) / "screen"
    rows, test_reads = [], 0
    for candidate in all_candidates():
        prefix = f"r2_{dataset.tag}_screen_{candidate.tag}_"
        result = train_unit(
            root, dataset, candidate, base / candidate.tag, prefix, SCREEN_EPOCHS,
            allow_incomplete=candidate in STAGE_A,  # stage A probes incomplete readouts on purpose
        )
        test_reads += int(result["test_reads"] or 0)
        row = screening_row(base / candidate.tag, candidate)
        row["stage"] = [s for s, group in (("A", STAGE_A), ("B", STAGE_B)) if candidate in group]
        rows.append(row)
        log(f"  {candidate.tag}: features {len(row['features_seen'])}/8, "
            f"screening AUC {row['score']:.4f}")
    if test_reads:
        raise Round2Error(f"{test_reads} test-split reads during screening; protocol violated")
    record = {"dataset": dataset.name, "completed_at": utc_now(),
              "test_reads": test_reads, "rows": rows}
    path = run_dir(root, dataset) / "screening.json"
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    manifest = Manifest(default_manifest_path(root), root=root)
    manifest.record_artifact(f"r2_{dataset.tag}_screening", path, stage=STAGE,
                             stage_version=STAGE_VERSION, seed=SEED,
                             upstream=["r2_selection_rules"])
    manifest.save()
    return record


def select(dataset: Dataset, root: Path) -> dict:
    path = run_dir(root, dataset) / "selection.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    screening = json.loads((run_dir(root, dataset) / "screening.json").read_text(encoding="utf-8"))
    stage_b = [r for r in screening["rows"] if "B" in r["stage"]]
    decision = select_configuration(stage_b)
    record = {"dataset": dataset.name, "selected_at": utc_now(),
              "scores": {r["tag"]: r["score"] for r in stage_b}, **decision}
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    manifest = Manifest(default_manifest_path(root), root=root)
    manifest.record_artifact(f"r2_{dataset.tag}_selection", path, stage=STAGE,
                             stage_version=STAGE_VERSION, seed=SEED,
                             upstream=[f"r2_{dataset.tag}_screening"])
    manifest.save()
    log(f"  selected {decision['chosen']} (tied: {decision['tied']})")
    return record


def final(dataset: Dataset, root: Path) -> dict:
    selection = select(dataset, root)
    candidate = next(c for c in STAGE_B if c.tag == selection["chosen"])
    result = train_unit(root, dataset, candidate, run_dir(root, dataset) / "final",
                        f"r2_{dataset.tag}_final_", FINAL_EPOCHS, allow_incomplete=False)
    if result["test_reads"]:
        raise Round2Error("the final run read the test split during training")
    return result


def evaluate(dataset: Dataset, root: Path) -> dict:
    from qml_colon.analysis import nct_evaluate

    out = run_dir(root, dataset) / "test_evaluation.json"
    if out.is_file():
        log("  test evaluation already recorded; not repeated (one evaluation per model)")
        return json.loads(out.read_text(encoding="utf-8"))
    return nct_evaluate.run(
        features_dir=root / dataset.features_dir,
        split_path=root / dataset.split_path,
        weights_path=run_dir(root, dataset) / "final" / "quantum_weights.npy",
        output_path=out,
        arm="final",
        prefix=f"r2_{dataset.tag}_",
        baselines_path=root / dataset.baselines,
        disclosure=DISCLOSURE,
    )


def run_dataset(name: str, stop_after: str | None = None) -> None:
    root = repo_root()
    dataset = DATASETS[name]
    with keep_awake():
        for stage_name, stage in (("screen", screen), ("select", select),
                                  ("final", final), ("evaluate", evaluate)):
            log(f"{dataset.name}: {stage_name}")
            stage(dataset, root)
            if stage_name == stop_after:
                log(f"{dataset.name}: stopping after {stage_name} as requested")
                return
    log(f"{dataset.name}: round 2 complete")


# --- R8: round-1 mechanism control -----------------------------------------------------


def trig_basis(x: np.ndarray, components=(0, 1, 2)) -> np.ndarray:
    """Products over the components of {1, sin, cos}: round 1's function class."""
    columns = []
    for choice in itertools.product((0, 1, 2), repeat=len(components)):
        f = np.ones(len(x))
        for i, g in zip(components, choice, strict=True):
            if g == 1:
                f = f * np.sin(x[:, i])
            elif g == 2:
                f = f * np.cos(x[:, i])
        columns.append(f)
    return np.column_stack(columns)


def control_b(n_boot: int = 2000) -> dict:
    """Pre-registered in design R8; exploratory. Classical models only."""
    from sklearn.linear_model import LogisticRegression

    from qml_colon.analysis.nct_evaluate import auc_below_chance
    from qml_colon.analysis.transfer_analysis import auc
    from qml_colon.training.data import TrainingData

    root = repo_root()
    out = root / "artifacts" / "round2" / "control_b.json"
    if out.is_file():
        log("control B already recorded; not repeated")
        return json.loads(out.read_text(encoding="utf-8"))
    ds = DATASETS["nct-crc"]
    data = TrainingData.load(features_dir=root / ds.features_dir,
                             split_path=root / ds.split_path)
    tx, ty, _ = data.access("train")
    vx, vy, _ = data.access("validation")
    sx, sy, sg = data.unsealed("test")

    arms = {}
    for name, f in (("linear_components_0_2", lambda a: a[:, :3]),
                    ("trig27_components_0_2", trig_basis)):
        model = LogisticRegression(max_iter=5000).fit(f(tx), ty)
        sv = model.predict_proba(f(vx))[:, 1]
        st = model.predict_proba(f(sx))[:, 1]
        rng = np.random.default_rng(SEED)
        draws = []
        for _ in range(n_boot):
            rows = rng.choice(len(sy), len(sy))
            if len(np.unique(sy[rows])) == 2:
                draws.append(auc(st[rows], sy[rows]))
        arms[name] = {
            "validation_auc": round(auc(sv, vy), 6),
            "test_auc": round(auc(st, sy), 6),
            "test_auc_ci": [round(float(np.percentile(draws, q)), 6) for q in (2.5, 97.5)],
            "test_auc_prob_below_chance": round(auc_below_chance(st, sy, sg, n_boot, SEED), 6),
        }
    record = {
        "label": "EXPLORATORY (post hoc; test split read in round 1)",
        "pre_registered_in": f"{DESIGN} R8",
        "interpretation_table": [
            ["linear near/below chance", "trig near/below chance",
             "components 0-2 do not transfer: information and shift, not quantum"],
            ["linear holds", "trig collapses or inverts",
             "the periodic function family is itself brittle under shift"],
            ["linear holds", "trig holds",
             "information was there; round 1's constrained solution failed"],
        ],
        "arms": arms,
        "recorded_at": utc_now(),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    manifest = Manifest(default_manifest_path(root), root=root)
    manifest.record_artifact("r2_control_b", out, stage=STAGE, stage_version=STAGE_VERSION,
                             seed=SEED, upstream=["r2_selection_rules"])
    manifest.save()
    return record


# --- status and CLI --------------------------------------------------------------------


def status() -> None:
    root = repo_root()
    for dataset in DATASETS.values():
        base = run_dir(root, dataset)
        done = sum((base / "screen" / c.tag / "quantum_weights.npy").is_file()
                   for c in all_candidates())
        print(f"{dataset.name:<8} screening {done}/{len(all_candidates())}  "
              f"selection {'yes' if (base / 'selection.json').is_file() else 'no'}  "
              f"final {'yes' if (base / 'final' / 'quantum_weights.npy').is_file() else 'no'}  "
              f"evaluated {'yes' if (base / 'test_evaluation.json').is_file() else 'no'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("rules")
    run_p = sub.add_parser("run")
    run_p.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    run_p.add_argument("--stop-after", choices=["screen", "select", "final", "evaluate"])
    sub.add_parser("control-b")
    sub.add_parser("status")
    args = parser.parse_args(argv)
    try:
        if args.command == "rules":
            record = declare_rules()
            print(json.dumps(record, indent=2))
        elif args.command == "run":
            run_dataset(args.dataset, args.stop_after)
        elif args.command == "control-b":
            print(json.dumps(control_b(), indent=2))
        else:
            status()
    except (Round2Error, coverage_module.CoverageError) as error:
        print(f"\nREFUSED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
