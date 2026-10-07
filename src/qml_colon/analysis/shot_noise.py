"""Shot-noise bridge between the exact simulator and hardware (design D5).

Training is exact and noiseless; hardware is sampled and noisy. Jumping straight
from one to the other conflates three effects -- shot noise, device noise, and
mitigation -- into a single unexplained accuracy drop. This stage isolates the
first, on a simulator, before any QPU seconds are spent.

It also answers the question that decides whether the hardware campaign is worth
running at all: **is the decision margin larger than the shot noise?** A model
whose expectation values cluster near the threshold will have its predictions
randomised by sampling alone, and that is far cheaper to discover here than on
a device with a 600 second monthly budget.

Evaluated on the validation split. The test split stays sealed until the
evaluation stage.

    python -m qml_colon.analysis.shot_noise
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from qml_colon.manifest.store import Manifest, default_manifest_path, repo_root
from qml_colon.quantum.model import build_qnn
from qml_colon.quantum.provenance import load_model_for_weights
from qml_colon.training.data import TrainingData

STAGE = "analysis.shot_noise"
STAGE_VERSION = "1"

# Shot counts spanning the range a bounded QPU budget can afford. 4096 is the
# planned hardware value and the one EstimatorQNN's own default corresponds to.
DEFAULT_SHOT_COUNTS = (256, 1024, 4096, 16384)
PLANNED_HARDWARE_SHOTS = 4096

DEFAULT_REPEATS = 8
DEFAULT_SAMPLE_LIMIT = 400

# A sample is "at risk" when its exact expectation sits within this many
# standard deviations of the decision threshold: sampling alone can flip it.
AT_RISK_SIGMA = 2.0


def precision_for_shots(shots: int) -> float:
    """Standard error of an expectation value estimated from `shots` samples."""
    return 1.0 / math.sqrt(shots)


@dataclass
class ShotResult:
    shots: int
    precision: float
    mean_accuracy: float
    std_accuracy: float
    min_accuracy: float
    max_accuracy: float
    accuracy_drop_vs_exact: float
    flipped_fraction_mean: float

    def as_row(self) -> dict:
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in asdict(self).items()}


@dataclass
class MarginReport:
    n_samples: int
    exact_accuracy: float
    margin_mean: float
    margin_median: float
    margin_p10: float
    threshold: float
    at_risk_by_shots: dict[int, float] = field(default_factory=dict)

    def as_row(self) -> dict:
        return {
            "n_samples": self.n_samples,
            "exact_accuracy": round(self.exact_accuracy, 6),
            "margin_mean": round(self.margin_mean, 6),
            "margin_median": round(self.margin_median, 6),
            "margin_p10": round(self.margin_p10, 6),
            "threshold": self.threshold,
            "at_risk_fraction_by_shots": {
                str(k): round(v, 6) for k, v in sorted(self.at_risk_by_shots.items())
            },
        }


def load_weights(path: Path | None = None) -> np.ndarray:
    path = Path(path or repo_root() / "artifacts" / "training" / "quantum_weights.npy")
    if not path.is_file():
        raise FileNotFoundError(
            f"no trained weights at {path}; run qml_colon.training.pipeline first"
        )
    return np.load(path)


def accuracy_of(expectations: np.ndarray, labels: np.ndarray, threshold: float) -> float:
    predicted = (np.asarray(expectations).reshape(-1) > threshold).astype(np.int8)
    return float((predicted == np.asarray(labels).reshape(-1)).mean())


def analyse_margin(
    exact: np.ndarray,
    labels: np.ndarray,
    threshold: float,
    shot_counts=DEFAULT_SHOT_COUNTS,
) -> MarginReport:
    """How much of the decision margin survives sampling noise (task 9.3)?"""
    exact = np.asarray(exact).reshape(-1)
    margins = np.abs(exact - threshold)

    at_risk = {}
    for shots in shot_counts:
        sigma = precision_for_shots(shots)
        at_risk[shots] = float((margins < AT_RISK_SIGMA * sigma).mean())

    return MarginReport(
        n_samples=len(exact),
        exact_accuracy=accuracy_of(exact, labels, threshold),
        margin_mean=float(margins.mean()),
        margin_median=float(np.median(margins)),
        margin_p10=float(np.quantile(margins, 0.10)),
        threshold=threshold,
        at_risk_by_shots=at_risk,
    )


def run(
    weights_path: Path | None = None,
    shot_counts=DEFAULT_SHOT_COUNTS,
    repeats: int = DEFAULT_REPEATS,
    sample_limit: int = DEFAULT_SAMPLE_LIMIT,
    seed: int = 20260816,
    output_path: Path | None = None,
    manifest_path: Path | None = None,
) -> dict:
    root = repo_root()
    path = Path(weights_path or root / "artifacts" / "training" / "quantum_weights.npy")
    if not path.is_file():
        raise FileNotFoundError(
            f"no trained weights at {path}; run qml_colon.training.pipeline first"
        )
    # The circuit these weights belong to, not today's default (weights-provenance).
    # A count mismatch raises ProvenanceError, a ValueError would have hidden which
    # configuration was used.
    weights, model, provenance = load_model_for_weights(path)
    config = provenance.config

    data = TrainingData.load()
    features, labels, _ = data.access("validation")
    rng = np.random.default_rng(seed)
    if sample_limit and sample_limit < len(features):
        rows = rng.choice(len(features), size=sample_limit, replace=False)
        features, labels = features[rows], labels[rows]

    print(f"model   : {model.metrics['two_qubit_gates']} two-qubit gates, "
          f"depth {model.metrics['depth']}, {model.num_weights} weights")
    print(f"samples : {len(features)} from the validation split "
          f"(test remains sealed)\n")

    # --- exact reference (task 9.2 baseline) ---------------------------------
    exact_qnn = build_qnn(model, input_gradients=False, default_precision=0.0)
    exact = exact_qnn.forward(features, weights).reshape(-1)
    exact_accuracy = accuracy_of(exact, labels, config.threshold)
    exact_predictions = (exact > config.threshold).astype(np.int8)
    print(f"exact statevector accuracy: {exact_accuracy:.4f}")

    margin = analyse_margin(exact, labels, config.threshold, shot_counts)
    print(f"decision margin |<Z> - threshold|: mean {margin.margin_mean:.4f}  "
          f"median {margin.margin_median:.4f}  p10 {margin.margin_p10:.4f}\n")

    # --- shot-noise sweep (task 9.1) -----------------------------------------
    print(f"{'shots':>7} {'sigma':>8} {'accuracy':>18} {'drop':>8} {'flipped':>9} {'at risk':>9}")
    results: list[ShotResult] = []
    for shots in shot_counts:
        precision = precision_for_shots(shots)
        noisy_qnn = build_qnn(model, input_gradients=False, default_precision=precision)

        accuracies, flipped = [], []
        for _ in range(repeats):
            noisy = noisy_qnn.forward(features, weights).reshape(-1)
            accuracies.append(accuracy_of(noisy, labels, config.threshold))
            noisy_predictions = (noisy > config.threshold).astype(np.int8)
            flipped.append(float((noisy_predictions != exact_predictions).mean()))

        result = ShotResult(
            shots=shots,
            precision=precision,
            mean_accuracy=float(np.mean(accuracies)),
            std_accuracy=float(np.std(accuracies)),
            min_accuracy=float(np.min(accuracies)),
            max_accuracy=float(np.max(accuracies)),
            accuracy_drop_vs_exact=exact_accuracy - float(np.mean(accuracies)),
            flipped_fraction_mean=float(np.mean(flipped)),
        )
        results.append(result)
        print(
            f"{shots:>7} {precision:>8.5f} "
            f"{result.mean_accuracy:>10.4f} +/-{result.std_accuracy:<5.4f} "
            f"{result.accuracy_drop_vs_exact:>+8.4f} {result.flipped_fraction_mean:>9.4f} "
            f"{margin.at_risk_by_shots[shots]:>9.4f}"
        )

    # --- verdict (task 9.3) ---------------------------------------------------
    planned = next(
        (r for r in results if r.shots == PLANNED_HARDWARE_SHOTS), results[-1]
    )
    at_risk = margin.at_risk_by_shots[planned.shots]
    margin_survives = planned.accuracy_drop_vs_exact < 0.05 and at_risk < 0.25

    print()
    if margin_survives:
        verdict = (
            f"PASS: at {planned.shots} shots the decision margin survives sampling. "
            f"Accuracy drops {planned.accuracy_drop_vs_exact:+.4f} and "
            f"{at_risk:.1%} of samples sit within {AT_RISK_SIGMA} sigma of the "
            "threshold. Hardware execution is worth attempting."
        )
    else:
        verdict = (
            f"FAIL: at {planned.shots} shots sampling alone costs "
            f"{planned.accuracy_drop_vs_exact:+.4f} accuracy and {at_risk:.1%} of "
            f"samples sit within {AT_RISK_SIGMA} sigma of the threshold. Increase "
            "shots or revisit the observable before spending QPU time (task 9.3)."
        )
    print(verdict)

    payload = {
        "planned_hardware_shots": PLANNED_HARDWARE_SHOTS,
        "repeats": repeats,
        "seed": seed,
        "split": "validation",
        "exact_accuracy": exact_accuracy,
        "margin": margin.as_row(),
        "shot_results": [r.as_row() for r in results],
        "margin_survives_sampling": margin_survives,
        "verdict": verdict,
        "model": model.describe(),
    }

    output_path = Path(output_path or root / "artifacts" / "analysis" / "shot_noise.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Redirectable so a test writing to tmp_path cannot record an artifact
    # into the production manifest pointing at a directory that will vanish.
    manifest = Manifest(manifest_path or default_manifest_path(root), root=root)
    manifest.record_entry("shot_noise_bridge", payload)
    manifest.record_artifact(
        "shot_noise",
        output_path,
        stage=STAGE,
        stage_version=STAGE_VERSION,
        seed=seed,
        upstream=["quantum_weights"] if "quantum_weights" in manifest.artifacts else [],
    )
    manifest.save()
    print(f"\nwritten to {output_path}")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, nargs="*", default=list(DEFAULT_SHOT_COUNTS))
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLE_LIMIT)
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    payload = run(
        shot_counts=tuple(args.shots),
        repeats=args.repeats,
        sample_limit=args.samples,
        seed=args.seed,
        output_path=args.output,
    )
    # Non-zero when the margin does not survive: this is a gate before group 10.
    return 0 if payload["margin_survives_sampling"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
