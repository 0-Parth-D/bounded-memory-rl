"""Portable inputs for repeating the frozen marginal-credit extension.

Historical seed sets can be reconstructed without ignored run directories.
The recipes below preserve the original study's seed-allocation settings;
learning settings do not enter seed allocation.
"""

import gzip
import json
from pathlib import Path

from bounded_memory.config import EnvironmentConfig
from bounded_memory.experiments import (
    ExperimentConfig,
    ExplorationSchedule,
    LearningConfig,
    make_seed_manifest,
    manifest_seed_values,
)


def read_json(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        return json.load(handle)


def pilot_record(evidence, phase, name, *, live=None):
    """Read a freshly rerun pilot when supplied, otherwise its preserved evidence."""
    if phase not in ("pilot", "shaping-pilot"):
        raise ValueError("Unknown pilot phase")
    if live is not None:
        return read_json(Path(live) / name)
    suffix = ".gz" if name == "seeds.json" else ""
    return read_json(Path(evidence) / f"{phase}-{name}{suffix}")


def original_seed_manifests():
    """Rebuild final, tuning/boundary, and budget-check manifests in that order."""
    recipes = [(642, 10, 30000, 2000), (20261130, 3, 30000, 1)]
    recipes += [(777, 3, budget, 1) for budget in (30000, 100000, 200000)]
    for master, runs, episodes, test in recipes:
        config = ExperimentConfig(
            environment=EnvironmentConfig(),
            learning=LearningConfig(0.1, ExplorationSchedule(1, 0.05, 1)),
            master_seed=master,
            training_runs=runs,
            training_episodes=episodes,
            validation_episodes=500,
            test_episodes=test,
            evaluation_interval=episodes,
            purpose="pilot",
            parameter_selection="Historical seed allocation only; no training or selection.",
        )
        yield make_seed_manifest(config).to_dict()


def check_previous_seeds(fresh, evidence, *, first_pilot=False, shaping_pilot=None):
    """Reject overlap with historical studies even in a checkout without raw runs."""
    fresh = manifest_seed_values(fresh)
    for manifest in original_seed_manifests():
        if fresh & manifest_seed_values(manifest):
            raise ValueError("Seeds overlap the original study")
    if first_pilot and fresh & manifest_seed_values(pilot_record(evidence, "pilot", "seeds.json")):
        raise ValueError("Seeds overlap the first learning pilot")
    if shaping_pilot is not None and fresh & manifest_seed_values(shaping_pilot):
        raise ValueError("Seeds overlap the shaping pilot")
