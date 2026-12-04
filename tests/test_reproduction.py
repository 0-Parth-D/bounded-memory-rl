"""Clean-checkout evidence inputs and leakage checks, without training."""

import gzip
import json
from pathlib import Path
from unittest import mock

import pytest

from bounded_memory.reproduction import (
    check_previous_seeds,
    original_seed_manifests,
    pilot_record,
)

ROOT = Path(__file__).resolve().parents[1]


def test_reconstructed_original_final_manifest_matches_preserved_seed_summary():
    manifest = next(original_seed_manifests())
    saved = json.loads((ROOT / "results/reproduction-001/seed-manifest-summary.json").read_text())
    assert list(manifest["validation"]) == saved["validation"]
    assert list(manifest["test"]) == saved["test"]
    assert [row["agent_seed"] for row in manifest["training"]] == saved["agent_seeds"]


def test_preserved_pilot_inputs_work_without_ignored_runs():
    evidence = ROOT / "results/learning-extension-001"
    for phase in ("pilot", "shaping-pilot"):
        assert pilot_record(evidence, phase, "status.json")["status"] == "completed"
        seeds = pilot_record(evidence, phase, "seeds.json")
        assert len(seeds["training"]) == 3
        assert set(pilot_record(evidence, phase, "selected.json")) == {"fixed", "context"}


def test_explicit_pilot_directory_is_used_and_missing_inputs_fail(tmp_path):
    (tmp_path / "status.json").write_text('{"status": "running"}')
    assert pilot_record("unused", "pilot", "status.json", live=tmp_path)["status"] == "running"
    with pytest.raises(FileNotFoundError):
        pilot_record("unused", "pilot", "seeds.json", live=tmp_path)


def test_overlap_with_archived_pilot_is_rejected_even_without_raw_runs(tmp_path):
    manifest = {
        "training": [{"agent_seed": 1, "episode_seeds": [2]}],
        "validation": [3],
        "test": [4],
    }
    with gzip.open(tmp_path / "pilot-seeds.json.gz", "wt") as handle:
        json.dump(manifest, handle)
    with mock.patch("bounded_memory.reproduction.original_seed_manifests", return_value=iter(())):
        with pytest.raises(ValueError, match="first learning pilot"):
            check_previous_seeds(manifest, tmp_path, first_pilot=True)
