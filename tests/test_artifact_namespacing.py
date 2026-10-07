"""Two datasets share one manifest, so every recorded name must be namespaced.

This exists because of a real defect: `training/pipeline.py` was parameterised
with an `artifact_prefix` but `training/loop.py` was not, so starting the
NCT-CRC run **overwrote the LC25000 `training_config` entry** in the shared
manifest. The values were recoverable from `training_run.train_config`, but the
provenance record silently described the wrong run.

These tests assert the prefix reaches every recording site, by reading the
source rather than by running a 65-minute training job.
"""

from __future__ import annotations

import inspect
import re

import pytest

from qml_colon.analysis import baselines, nct_evaluate, nct_gate
from qml_colon.training import loop, pipeline

# Every manifest-recording call in these modules, as written in source.
RECORD_CALL = re.compile(
    r"""record_(?:entry|artifact)\(\s*(f?)(["'])([^"']+)\2""", re.VERBOSE
)

# Every module that records into the shared manifest.
PREFIXED_MODULES = (loop, pipeline, baselines)
# Of those, the ones whose entry point is `run()` (loop's is `train()`).
RUN_MODULES = (pipeline, baselines)


def recording_calls(module):
    """(is_fstring, literal_name) for each record_* call in the module source."""
    source = inspect.getsource(module)
    return [(bool(m.group(1)), m.group(3)) for m in RECORD_CALL.finditer(source)]


# --- the prefix must reach every recording site ------------------------------


@pytest.mark.parametrize("module", PREFIXED_MODULES, ids=lambda m: m.__name__)
def test_every_recorded_name_is_an_fstring_with_the_prefix(module):
    """A bare string literal here is a name shared between both datasets."""
    calls = recording_calls(module)
    assert calls, f"no record_* calls found in {module.__name__}"
    for is_fstring, name in calls:
        assert is_fstring, (
            f"{module.__name__} records {name!r} as a plain literal; two "
            "datasets write the same manifest, so this name collides"
        )
        assert name.startswith("{artifact_prefix}"), (
            f"{module.__name__} records {name!r} without the prefix"
        )


@pytest.mark.parametrize("module", RUN_MODULES, ids=lambda m: m.__name__)
def test_run_accepts_an_artifact_prefix(module):
    assert "artifact_prefix" in inspect.signature(module.run).parameters


def test_train_accepts_an_artifact_prefix():
    """The defect was precisely that this function did not."""
    assert "artifact_prefix" in inspect.signature(loop.train).parameters


# --- defaults must leave LC25000 unchanged -----------------------------------


@pytest.mark.parametrize("module", RUN_MODULES, ids=lambda m: m.__name__)
def test_the_prefix_defaults_to_empty(module):
    """So every existing LC25000 call site records exactly the names it did."""
    assert inspect.signature(module.run).parameters["artifact_prefix"].default == ""


def test_train_prefix_defaults_to_empty():
    assert inspect.signature(loop.train).parameters["artifact_prefix"].default == ""


def test_pipeline_forwards_the_prefix_to_train():
    """Threading it into the signature but not the call was the original bug."""
    source = inspect.getsource(pipeline)
    assert "artifact_prefix=artifact_prefix" in source


# --- the NCT modules use a non-empty prefix ----------------------------------


def test_nct_modules_agree_on_one_prefix():
    assert nct_gate.ARTIFACT_PREFIX == "nct_"
    assert nct_evaluate.ARTIFACT_PREFIX == nct_gate.ARTIFACT_PREFIX


def test_nct_gate_passes_its_prefix_to_the_baselines():
    source = inspect.getsource(nct_gate)
    assert "artifact_prefix=ARTIFACT_PREFIX" in source


def test_nct_evaluate_records_under_the_prefix():
    for _, name in recording_calls(nct_evaluate):
        assert name.startswith("{ARTIFACT_PREFIX}")


# --- the recorded manifest, if present, keeps the two runs apart -------------


def test_recorded_manifest_does_not_conflate_the_two_runs():
    """Regression: the LC25000 entry must describe the LC25000 run."""
    import json
    from pathlib import Path

    path = Path("artifacts/manifest/manifest.json")
    if not path.is_file():
        pytest.skip("no recorded manifest")
    entries = json.loads(path.read_text(encoding="utf-8")).get("entries", {})
    run = entries.get("training_run")
    config = entries.get("training_config")
    if not (run and config):
        pytest.skip("training entries not recorded yet")

    assert config == run["train_config"], (
        "training_config does not match the LC25000 training_run it should "
        "describe -- an NCT run has overwritten it"
    )
