"""Validated experiment settings and explicit, disjoint episode seed manifests."""

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Tuple, Union

from bounded_memory.config import EnvironmentConfig


def _integer(name: str, value: int, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _unit(name: str, value: float, minimum_open: bool = False) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= 1
        or (minimum_open and value == 0)
    ):
        raise ValueError(f"Invalid {name}")


@dataclass(frozen=True)
class ExplorationSchedule:
    initial: float
    minimum: float
    decay: float

    def __post_init__(self) -> None:
        _unit("initial epsilon", self.initial)
        _unit("minimum epsilon", self.minimum)
        _unit("epsilon decay", self.decay, minimum_open=True)
        if self.minimum > self.initial:
            raise ValueError("Minimum epsilon cannot exceed initial epsilon")

    def value(self, episode_index: int) -> float:
        """Zero-based episode index; does not depend on evaluation calls."""
        _integer("episode_index", episode_index, minimum=0)
        return max(self.minimum, self.initial * self.decay**episode_index)


@dataclass(frozen=True)
class LearningConfig:
    alpha: float
    exploration: ExplorationSchedule
    gamma: float = 1.0

    def __post_init__(self) -> None:
        _unit("alpha", self.alpha, minimum_open=True)
        if not isinstance(self.exploration, ExplorationSchedule):
            raise ValueError("exploration must be an ExplorationSchedule")
        _unit("gamma", self.gamma)
        if self.gamma != 1:
            raise ValueError("This experiment uses the agreed undiscounted objective, gamma=1")


@dataclass(frozen=True)
class ExperimentConfig:
    environment: EnvironmentConfig
    learning: LearningConfig
    master_seed: int
    training_runs: int
    training_episodes: int
    validation_episodes: int
    test_episodes: int
    evaluation_interval: int
    purpose: str
    parameter_selection: str
    format_version: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.environment, EnvironmentConfig) or not isinstance(
            self.learning, LearningConfig
        ):
            raise ValueError("Expected environment and learning configuration records")
        _integer("master_seed", self.master_seed, minimum=0)
        for name in (
            "training_runs",
            "training_episodes",
            "validation_episodes",
            "test_episodes",
            "evaluation_interval",
        ):
            _integer(name, getattr(self, name))
        if self.format_version != 1:
            raise ValueError("Unsupported experiment configuration format")
        if self.purpose not in ("smoke", "pilot", "final"):
            raise ValueError("purpose must be smoke, pilot, or final")
        if not isinstance(self.parameter_selection, str) or not self.parameter_selection.strip():
            raise ValueError("Describe how parameters were chosen")
        if self.purpose == "final" and self.training_runs < 10:
            raise ValueError("Final experiments require at least ten training runs")
        if self.environment.memory_slots != 2 or self.environment.count_cap != 2:
            raise ValueError(
                "The current observation/action contract requires two slots and count cap two"
            )

    @property
    def evaluation_episodes(self) -> Tuple[int, ...]:
        """Training-episode counts: initial, interval, and final validation."""
        return tuple(
            sorted(
                {
                    0,
                    self.training_episodes,
                    *range(
                        self.evaluation_interval,
                        self.training_episodes + 1,
                        self.evaluation_interval,
                    ),
                }
            )
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ExperimentConfig":
        data = json.loads(Path(path).read_text())
        environment = dict(data.pop("environment"))
        if "fixed_query_probabilities" in environment:
            environment["fixed_query_probabilities"] = tuple(
                environment["fixed_query_probabilities"]
            )
        learning = dict(data.pop("learning"))
        exploration = ExplorationSchedule(**learning.pop("exploration"))
        return cls(
            environment=EnvironmentConfig(**environment),
            learning=LearningConfig(exploration=exploration, **learning),
            **data,
        )


@dataclass(frozen=True)
class TrainingSeeds:
    agent_seed: int
    episode_seeds: Tuple[int, ...]


@dataclass(frozen=True)
class SeedManifest:
    master_seed: int
    training: Tuple[TrainingSeeds, ...]
    validation: Tuple[int, ...]
    test: Tuple[int, ...]
    format_version: int = 1

    def validate(self, config: ExperimentConfig) -> None:
        if self.format_version != 1 or self.master_seed != config.master_seed:
            raise ValueError("Manifest version/master seed does not match configuration")
        if (
            len(self.training) != config.training_runs
            or len(self.validation) != config.validation_episodes
            or len(self.test) != config.test_episodes
        ):
            raise ValueError("Manifest split sizes do not match configuration")
        all_seeds = list(self.validation) + list(self.test)
        for run in self.training:
            if len(run.episode_seeds) != config.training_episodes:
                raise ValueError("Manifest training budget does not match configuration")
            all_seeds.extend((run.agent_seed, *run.episode_seeds))
        for seed in all_seeds:
            _integer("manifest seed", seed, minimum=0)
        if len(set(all_seeds)) != len(all_seeds):
            raise ValueError("Manifest seeds must be unique across runs and splits")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def load(cls, path: Union[str, Path], *, config: ExperimentConfig) -> "SeedManifest":
        data = json.loads(Path(path).read_text())
        runs = tuple(
            TrainingSeeds(agent_seed=row["agent_seed"], episode_seeds=tuple(row["episode_seeds"]))
            for row in data.pop("training")
        )
        result = cls(
            training=runs,
            validation=tuple(data.pop("validation")),
            test=tuple(data.pop("test")),
            **data,
        )
        result.validate(config)
        return result


def make_seed_manifest(config: ExperimentConfig) -> SeedManifest:
    """Allocate unique 63-bit seeds, without touching any process/agent RNG."""
    rng = random.Random(config.master_seed)
    used = set()

    def draw() -> int:
        while True:
            seed = rng.getrandbits(63)
            if seed not in used:
                used.add(seed)
                return seed

    training = tuple(
        TrainingSeeds(draw(), tuple(draw() for _ in range(config.training_episodes)))
        for _ in range(config.training_runs)
    )
    manifest = SeedManifest(
        config.master_seed,
        training,
        tuple(draw() for _ in range(config.validation_episodes)),
        tuple(draw() for _ in range(config.test_episodes)),
    )
    manifest.validate(config)
    return manifest


def manifest_seed_values(manifest: dict) -> set:
    """Collect agent and episode seeds from a serialized seed manifest."""
    values = set(manifest["validation"]) | set(manifest["test"])
    for run in manifest["training"]:
        values.add(run["agent_seed"])
        values.update(run["episode_seeds"])
    return values
