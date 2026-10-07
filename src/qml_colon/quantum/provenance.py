"""Model configuration travels with the weights it produced.

A weights file is a vector of rotation angles. On its own it says nothing about
which circuit those angles belong to — and two circuits with the same parameter
count accept the same vector without complaint. Before this module, every
evaluator rebuilt the circuit from ``ModelConfig()`` defaults, so changing any
default (the observable qubit, say) would have re-scored every stored model
under a different circuit with no error raised.

So: the training stage writes a ``<weights>.config.json`` sidecar, and every
stage that evaluates stored weights builds its circuit through
:func:`load_model_for_weights`. Weights recorded before sidecars existed were all
produced under the round-1 configuration, which is used for them and reported as
*inferred* rather than recorded.

``ROUND1_CONFIG`` is written out as literals, not as ``ModelConfig()``, for the
same reason this module exists: if a default ever moves, the inference for old
weights must not move with it.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from qml_colon.quantum.model import ModelConfig, QuantumModel, build_model

SIDECAR_SUFFIX = ".config.json"
SIDECAR_VERSION = 1

# The configuration every weights file without a sidecar was trained under:
# RY angle encoding (D11) with one rep, RealAmplitudes(reps=2), linear
# entanglement (D10), Z on qubit 0 (D4), threshold 0. Literal on purpose.
ROUND1_CONFIG = ModelConfig(
    n_features=8,
    feature_map_reps=1,
    ansatz_reps=2,
    observable_qubit=0,
    threshold=0.0,
    entanglement="linear",
    feature_map="angle",
)


class ProvenanceError(ValueError):
    """Raised when stored weights cannot be matched to a circuit.

    A ValueError, because callers written before this module caught a weight
    mismatch as one.
    """


@dataclass(frozen=True)
class WeightsProvenance:
    """What a stage needs to evaluate stored weights faithfully."""

    weights_path: Path
    config: ModelConfig
    #: False when the configuration was read from a sidecar; True when it was
    #: inferred because the weights predate sidecars.
    inferred: bool

    def describe(self) -> dict:
        return {
            "weights_path": str(self.weights_path),
            "model_config": config_to_dict(self.config),
            "config_source": "inferred (round 1)" if self.inferred else "recorded",
        }


def config_to_dict(config: ModelConfig) -> dict:
    """Every field of the configuration, exactly — not the prose ``describe()``."""
    return asdict(config)


def config_from_dict(payload: dict) -> ModelConfig:
    known = {f.name for f in fields(ModelConfig)}
    unknown = set(payload) - known
    if unknown:
        raise ProvenanceError(
            f"model configuration has fields this code does not know: {sorted(unknown)}"
        )
    return ModelConfig(**payload)


def sidecar_path(weights_path: Path) -> Path:
    weights_path = Path(weights_path)
    return weights_path.with_name(weights_path.stem + SIDECAR_SUFFIX)


def write_sidecar(weights_path: Path, config: ModelConfig, extra: dict | None = None) -> Path:
    """Record the configuration next to the weights it produced."""
    path = sidecar_path(weights_path)
    payload = {
        "sidecar_version": SIDECAR_VERSION,
        "weights_file": Path(weights_path).name,
        "model_config": config_to_dict(config),
    }
    if extra:
        payload["extra"] = extra
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def read_provenance(weights_path: Path) -> WeightsProvenance:
    """The configuration for a weights file: recorded if possible, else inferred."""
    weights_path = Path(weights_path)
    path = sidecar_path(weights_path)
    if not path.is_file():
        return WeightsProvenance(weights_path, ROUND1_CONFIG, inferred=True)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("weights_file") not in (None, weights_path.name):
        raise ProvenanceError(
            f"{path.name} describes {payload['weights_file']!r}, not {weights_path.name!r}"
        )
    return WeightsProvenance(
        weights_path, config_from_dict(payload["model_config"]), inferred=False
    )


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
