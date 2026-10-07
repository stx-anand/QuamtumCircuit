"""Cross-dataset transfer: why the circuit holds on LC25000 and fails on NCT-CRC.

Produces, as one recorded artifact, every number the manuscript's
external-validation discussion rests on:

* validation and test ROC-AUC for the quantum circuit on **both** datasets
* the same for the classical control arms
* covariate shift between the split each model was fitted on and the split it
  is scored on, per PCA component, in units of training standard deviation

These were first measured interactively, which made them untraceable: the
manuscript asserted them and no artifact backed them. The reproducibility check
caught that, which is the reason this module exists rather than a notebook.

    python -m qml_colon.analysis.transfer_analysis
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from qml_colon.manifest.store import Manifest, default_manifest_path, repo_root
from qml_colon.quantum import coverage as coverage_module
from qml_colon.quantum.model import QuantumModel, build_qnn
from qml_colon.quantum.provenance import ProvenanceError, load_model_for_weights
from qml_colon.training.data import TrainingData

STAGE = "analysis.transfer_analysis"
STAGE_VERSION = "1"

DEFAULT_SEED = 20260816


class TransferError(RuntimeError):
    """Raised when a dataset arm cannot be analysed."""


def feature_shift(train: np.ndarray, other: np.ndarray) -> list[float]:
    """Per-component mean displacement, in training standard deviations.

    Standardising by the training spread is what makes the two datasets
    comparable: an absolute displacement means nothing without knowing how wide
    the component is to begin with.
    """
    sd = train.std(axis=0)
    sd = np.where(sd == 0, np.nan, sd)
    return [float(v) for v in (other.mean(axis=0) - train.mean(axis=0)) / sd]


def auc_interval(
    scores: np.ndarray,
    labels: np.ndarray,
    n_boot: int = 2000,
    seed: int = DEFAULT_SEED,
    groups: np.ndarray | None = None,
) -> tuple[float, float, float, float]:
    """Point AUC and a percentile bootstrap interval, plus P(AUC < 0.5).

    The interval is what distinguishes "learned nothing" from "learned the
    wrong sign". An under-fitted model lands at 0.5 with an interval straddling
    it; a systematically inverted one sits below 0.5 with an interval that
    excludes it, which is a different claim entirely.
    """
    from sklearn.metrics import roc_auc_score

    labels = np.asarray(labels).reshape(-1)
    scores = np.asarray(scores).reshape(-1)
    point = float(roc_auc_score(labels, scores))

    rng = np.random.default_rng(seed)
    draws = []
    # D7: resample the independent unit. Where every image is its own group
    # (NCT-CRC) that is the image, and the original image-level path is kept
    # exactly so earlier intervals reproduce. Where groups have several members
    # (LC25000 prototypes), whole groups are resampled together.
    unique = None if groups is None else np.unique(np.asarray(groups).reshape(-1))
    grouped = unique is not None and len(unique) < len(labels)
    if grouped:
        groups = np.asarray(groups).reshape(-1)
        rows_by_group = {g: np.flatnonzero(groups == g) for g in unique}
    for _ in range(n_boot):
        if grouped:
            rows = np.concatenate([rows_by_group[g] for g in rng.choice(unique, len(unique))])
        else:
            rows = rng.choice(len(labels), len(labels), replace=True)
        if len(np.unique(labels[rows])) < 2:
            continue
        draws.append(roc_auc_score(labels[rows], scores[rows]))
    low, high = (float(v) for v in np.percentile(draws, [2.5, 97.5]))
    below = float(np.mean([d < 0.5 for d in draws]))
    return point, low, high, below


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(np.asarray(labels).reshape(-1), np.asarray(scores).reshape(-1)))


def quantum_scores(
    features: np.ndarray, weights: np.ndarray, model: QuantumModel
) -> np.ndarray:
    qnn = build_qnn(model, input_gradients=False, default_precision=0.0)
    return np.asarray(qnn.forward(features, weights)).reshape(-1)


def analyse_arm(
    name: str,
    features_dir: Path | None,
    split_path: Path | None,
    weights_path: Path,
    seed: int = DEFAULT_SEED,
) -> dict:
    """One dataset: quantum and classical transfer, plus the shift that explains it."""
    if not weights_path.is_file():
        raise TransferError(f"{name}: no trained weights at {weights_path}")

    data = TrainingData.load(features_dir=features_dir, split_path=split_path)
    train_x, train_y, _ = data.access("train")
    val_x, val_y, _ = data.access("validation")
    # Evaluation stage: the test split opens deliberately.
    test_x, test_y, test_groups = data.unsealed("test")

    try:
        weights, model, provenance = load_model_for_weights(weights_path)
    except ProvenanceError as error:
        raise TransferError(f"{name}: {error}") from error
    coverage = coverage_module.analyse(provenance.config, include_gates=False)
    qv = quantum_scores(val_x, weights, model)
    qt = quantum_scores(test_x, weights, model)

    shift_val = feature_shift(train_x, val_x)
    shift_test = feature_shift(train_x, test_x)

    from qml_colon.analysis.baselines import build_baselines

    classical = {}
    for arm, model in build_baselines(seed).items():
        model.fit(train_x, train_y)
        if hasattr(model, "predict_proba"):
            sv, st = model.predict_proba(val_x)[:, 1], model.predict_proba(test_x)[:, 1]
        else:
            sv, st = model.decision_function(val_x), model.decision_function(test_x)
        a, b = auc(sv, val_y), auc(st, test_y)
        classical[arm] = {
            "validation_auc": round(a, 6),
            "test_auc": round(b, 6),
            "drop": round(a - b, 6),
        }

    # Information-matched capacity on components 0-2: what round 1's readout
    # could see. Validation only -- no further test read. Linear, and the 27
    # products of {1, sin, cos} that are exactly round 1's function class.
    from sklearn.linear_model import LogisticRegression

    from qml_colon.round2 import trig_basis

    lin = LogisticRegression(max_iter=5000).fit(train_x[:, :3], train_y)
    trig = LogisticRegression(max_iter=5000).fit(trig_basis(train_x), train_y)
    capacity = {
        "linear_validation_auc": round(auc(lin.predict_proba(val_x[:, :3])[:, 1], val_y), 6),
        "trig27_validation_auc": round(auc(trig.predict_proba(trig_basis(val_x))[:, 1], val_y), 6),
    }

    qa = auc(qv, val_y)
    qb, qb_low, qb_high, qb_below = auc_interval(qt, test_y, seed=seed, groups=test_groups)
    return {
        "dataset": name,
        "weights_path": str(weights_path),
        "provenance": provenance.describe(),
        "readout_coverage": {
            "features_seen": list(coverage.features_seen),
            "live_weights": len(coverage.live_weights),
            "total_weights": coverage.n_weights,
        },
        "n": {
            "train": int(len(train_y)),
            "validation": int(len(val_y)),
            "test": int(len(test_y)),
        },
        "class_prior_tum": {
            "train": round(float(np.mean(train_y)), 6),
            "validation": round(float(np.mean(val_y)), 6),
            "test": round(float(np.mean(test_y)), 6),
        },
        "quantum": {
            "validation_auc": round(qa, 6),
            "test_auc": round(qb, 6),
            "test_auc_ci": [round(qb_low, 6), round(qb_high, 6)],
            # 1.0 means every bootstrap replicate ranked below chance: the
            # model is inverted on this cohort, not merely uninformative.
            "test_auc_prob_below_chance": round(qb_below, 6),
            "drop": round(qa - qb, 6),
            "validation_score_mean": round(float(qv.mean()), 6),
            "test_score_mean": round(float(qt.mean()), 6),
        },
        "classical": classical,
        "capacity_components_0_2": capacity,
        "feature_shift_sd": {
            "train_to_validation": [round(v, 6) for v in shift_val],
            "train_to_test": [round(v, 6) for v in shift_test],
            "max_abs_train_to_validation": round(
                float(np.nanmax(np.abs(shift_val))), 6
            ),
            "max_abs_train_to_test": round(float(np.nanmax(np.abs(shift_test))), 6),
            # The shift that can matter to the quantum model is the shift on the
            # features its readout can see. Round 1's circuit saw components
            # 0-2, so the 0.62 SD shift on component 5 never reached it.
            "max_abs_train_to_test_seen_by_quantum": round(
                float(np.nanmax(np.abs(np.asarray(shift_test)[list(coverage.features_seen)]))),
                6,
            ),
        },
    }


def run(
    output_path: Path | None = None,
    manifest_path: Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict:
    root = repo_root()
    output_path = Path(
        output_path or root / "artifacts" / "analysis" / "transfer_analysis.json"
    )

    arms = []
    print("[1/2] LC25000 (internal, group-disjoint)")
    arms.append(
        analyse_arm(
            "LC25000",
            features_dir=None,
            split_path=None,
            weights_path=root / "artifacts" / "training" / "quantum_weights.npy",
            seed=seed,
        )
    )
    print("[2/2] NCT-CRC (external, patient-disjoint)")
    nct = root / "artifacts" / "nct"
    arms.append(
        analyse_arm(
            "NCT-CRC",
            features_dir=nct,
            split_path=nct / "split.json",
            weights_path=nct / "training" / "quantum_weights.npy",
            seed=seed,
        )
    )
    # The declared secondary arm (D13), when it has been run. Its classical
    # columns are identical to the row above -- same features, same split --
    # but its quantum row is a different model.
    weighted = nct / "training_weighted" / "quantum_weights.npy"
    if weighted.is_file():
        print("[2b/2] NCT-CRC, class-weighted secondary arm")
        arms.append(
            analyse_arm(
                "NCT-CRC (weighted)",
                features_dir=nct,
                split_path=nct / "split.json",
                weights_path=weighted,
                seed=seed,
            )
        )

    # Round 2 (openspec change fix-readout-light-cone): each dataset's selected
    # full-coverage model, when its final run exists. Each weights file carries
    # its own configuration, so these are scored with the round-2 circuit.
    round2 = root / "artifacts" / "round2"
    for label, tag, features_dir, split in (
        ("LC25000 (round 2)", "lc", None, None),
        ("NCT-CRC (round 2)", "nct", nct, nct / "split.json"),
    ):
        weights = round2 / tag / "final" / "quantum_weights.npy"
        if weights.is_file():
            print(f"[round 2] {label}")
            arms.append(
                analyse_arm(label, features_dir=features_dir, split_path=split,
                            weights_path=weights, seed=seed)
            )

    print()
    header = (
        f"{'dataset':<12} {'arm':<22} {'val AUC':>9} "
        f"{'test AUC':>9} {'drop':>8} {'shift SD':>9}"
    )
    print(header)
    print("-" * len(header))
    for arm in arms:
        shift = arm["feature_shift_sd"]["max_abs_train_to_test"]
        q = arm["quantum"]
        print(
            f"{arm['dataset']:<12} {'quantum':<22} {q['validation_auc']:>9.4f} "
            f"{q['test_auc']:>9.4f} {q['drop']:>8.4f} {shift:>9.3f}"
        )
        for name, c in arm["classical"].items():
            print(
                f"{'':<12} {name:<22} {c['validation_auc']:>9.4f} "
                f"{c['test_auc']:>9.4f} {c['drop']:>8.4f} {shift:>9.3f}"
            )

    summary = {"seed": seed, "arms": arms}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    manifest = Manifest(manifest_path or default_manifest_path(root), root=root)
    manifest.record_entry(
        "transfer_analysis",
        {
            arm["dataset"]: {
                "quantum_validation_auc": arm["quantum"]["validation_auc"],
                "quantum_test_auc": arm["quantum"]["test_auc"],
                "quantum_drop": arm["quantum"]["drop"],
                "max_feature_shift_sd": arm["feature_shift_sd"][
                    "max_abs_train_to_test"
                ],
            }
            for arm in arms
        },
    )
    manifest.record_artifact(
        "transfer_analysis",
        output_path,
        stage=STAGE,
        stage_version=STAGE_VERSION,
        seed=seed,
        upstream=[
            n
            for n in ("quantum_weights", "nct_quantum_weights",
                      "r2_lc_final_quantum_weights", "r2_nct_final_quantum_weights")
            if n in manifest.artifacts
        ],
    )
    manifest.save()
    print(f"\nwritten to {output_path}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    try:
        run(output_path=args.output_path, seed=args.seed)
    except TransferError as error:
        print(f"\nFAILED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
