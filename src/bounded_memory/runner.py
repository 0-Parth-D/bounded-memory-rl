"""Executable experiment orchestration with injectable environment/reward code."""

import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Callable, Optional, Sequence, Union

from bounded_memory.config import EnvironmentConfig
from bounded_memory.contracts import Environment, RewardTransform, identity_rewards
from bounded_memory.experiments import ExperimentConfig, SeedManifest
from bounded_memory.q_learning import QLearningAgent
from bounded_memory.run_logging import RunLogger
from bounded_memory.smoke import make_smoke_environment
from bounded_memory.training import evaluate, train

ConfiguredFactory = Callable[[EnvironmentConfig], Environment]


def _write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _identity(function) -> str:
    return f"{getattr(function, '__module__', type(function).__module__)}:{getattr(function, '__qualname__', type(function).__qualname__)}"


def _checkpoint(
    logger: RunLogger, agent: QLearningAgent, method: str, run_index: int, completed: int
) -> Path:
    path = (
        logger.directory
        / "checkpoints"
        / method
        / f"run-{run_index:03d}"
        / f"episode-{completed:06d}.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    agent.save(path)
    _write(
        path.with_suffix(".meta.json"),
        {
            "format_version": 1,
            "method": method,
            "run_index": run_index,
            "training_episode": completed,
            "model_sha256": _digest(path),
            "config_sha256": _digest(logger.directory / "config.json"),
            "seeds_sha256": _digest(logger.directory / "seeds.json"),
            "data_kind": logger.data_kind,
        },
    )
    return path


def run_experiment(
    config: ExperimentConfig,
    directory: Union[str, Path],
    *,
    environment_factory: ConfiguredFactory,
    project_root: Union[str, Path],
    methods: Sequence[str] = ("terminal",),
    hindsight_transform: Optional[RewardTransform] = None,
    manifest: Optional[SeedManifest] = None,
    include_test: bool = False,
    data_kind: str = "project",
) -> Path:
    """Fresh learner per method/run; validation at zero, intervals, and final.

    Test evaluation is opt-in and runs only at the final budget. No resumption
    or baseline fitting is performed. Returns the newly created run directory.
    """
    methods = tuple(methods)
    if (
        not methods
        or len(set(methods)) != len(methods)
        or any(m not in ("terminal", "hindsight") for m in methods)
    ):
        raise ValueError("Select unique methods from terminal/hindsight")
    if "hindsight" in methods and not callable(hindsight_transform):
        raise ValueError("Hindsight runs require an explicit reward-transform callback")
    if not callable(environment_factory) or data_kind not in ("project", "software_test"):
        raise ValueError("Supply an environment factory and a valid data kind")
    if data_kind == "software_test" and config.purpose != "smoke":
        raise ValueError("Fake-environment checks require purpose=smoke")
    if environment_factory is make_smoke_environment and data_kind != "software_test":
        raise ValueError("The built-in fake environment must be labeled software_test")
    logger = RunLogger.create(
        directory, config, project_root=project_root, manifest=manifest, data_kind=data_kind
    )
    factory = lambda: environment_factory(config.environment)
    points = set(config.evaluation_episodes)
    expected = (
        len(methods)
        * config.training_runs
        * (
            config.training_episodes
            + len(points) * config.validation_episodes
            + (config.test_episodes if include_test else 0)
        )
    )
    logged = 0
    completed_runs = 0
    started = perf_counter()
    try:
        _write(
            logger.directory / "execution.json",
            {
                "format_version": 1,
                "methods": methods,
                "include_test": include_test,
                "data_kind": data_kind,
                "environment_factory": _identity(environment_factory),
                "hindsight_transform": _identity(hindsight_transform)
                if "hindsight" in methods
                else None,
            },
        )
        logger.write_status("running", expected_metric_records=expected)
        for method in methods:
            transform = identity_rewards if method == "terminal" else hindsight_transform
            for run_index, seeds in enumerate(logger.manifest.training):
                agent = QLearningAgent(
                    alpha=config.learning.alpha,
                    gamma=config.learning.gamma,
                    epsilon=config.learning.exploration.initial,
                    seed=seeds.agent_seed,
                )

                def record(metric, split, completed):
                    nonlocal logged
                    logger.log_metrics(
                        metric,
                        method=method,
                        split=split,
                        run_index=run_index,
                        training_episode=completed,
                        epsilon=agent.epsilon,
                        table_size=agent.table_size,
                        elapsed_seconds=perf_counter() - started,
                    )
                    logged += 1

                def validation(completed):
                    _checkpoint(logger, agent, method, run_index, completed)
                    for metric in evaluate(
                        agent,
                        factory,
                        logger.manifest.validation,
                        max_steps=config.environment.stream_length,
                    ):
                        record(metric, "validation", completed)

                validation(0)
                for index, seed in enumerate(seeds.episode_seeds):
                    agent.epsilon = config.learning.exploration.value(index)
                    record(
                        train(
                            agent,
                            factory,
                            (seed,),
                            reward_transform=transform,
                            max_steps=config.environment.stream_length,
                        )[0],
                        "training",
                        index + 1,
                    )
                    if index + 1 in points:
                        validation(index + 1)
                if include_test:
                    for metric in evaluate(
                        agent,
                        factory,
                        logger.manifest.test,
                        max_steps=config.environment.stream_length,
                    ):
                        record(metric, "test", config.training_episodes)
                completed_runs += 1
        if logged != expected:
            raise RuntimeError("Experiment did not produce every expected metric record")
        logger.write_status(
            "completed",
            expected_metric_records=expected,
            metric_records=logged,
            completed_method_runs=completed_runs,
            elapsed_seconds=perf_counter() - started,
        )
    except BaseException as error:
        logger.write_status(
            "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            error_type=type(error).__name__,
            error=str(error),
            metric_records=logged,
            expected_metric_records=expected,
            completed_method_runs=completed_runs,
        )
        raise
    return logger.directory


def evaluate_checkpoint(
    model_path: Union[str, Path],
    directory: Union[str, Path],
    *,
    environment_factory: ConfiguredFactory,
    project_root: Union[str, Path],
    split: str = "validation",
    data_kind: str = "project",
) -> Path:
    """Evaluate an intact run checkpoint on its saved validation/test manifest.

    Keep the entire original run directory: models rely on adjacent metadata
    and the run's configuration/seed snapshots. Output is a new directory.
    """
    if split not in ("validation", "test"):
        raise ValueError("Saved models can be evaluated on validation or test only")
    model = Path(model_path).resolve()
    checkpoint = json.loads(model.with_suffix(".meta.json").read_text())
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint metadata version")
    root = model.parents[3]
    for path, field in (
        (model, "model_sha256"),
        (root / "config.json", "config_sha256"),
        (root / "seeds.json", "seeds_sha256"),
    ):
        if _digest(path) != checkpoint[field]:
            raise ValueError("Checkpoint/configuration/manifest integrity check failed")
    execution = json.loads((root / "execution.json").read_text())
    if (
        data_kind != checkpoint["data_kind"]
        or _identity(environment_factory) != execution["environment_factory"]
    ):
        raise ValueError("Evaluation must use the original data kind and environment factory")
    config = ExperimentConfig.load(root / "config.json")
    manifest = SeedManifest.load(root / "seeds.json", config=config)
    if split == "test" and checkpoint["training_episode"] != config.training_episodes:
        raise ValueError("Test evaluation requires a final-budget checkpoint")
    agent = QLearningAgent.load(model)
    if (agent.alpha, agent.gamma) != (config.learning.alpha, config.learning.gamma):
        raise ValueError("Model learning settings do not match run configuration")
    logger = RunLogger.create(
        directory, config, project_root=project_root, manifest=manifest, data_kind=data_kind
    )
    started = perf_counter()
    count = 0
    try:
        _write(
            logger.directory / "evaluation.json",
            {
                "source_model": str(model),
                "source_model_sha256": _digest(model),
                "split": split,
                "checkpoint": checkpoint,
                "data_kind": data_kind,
                "environment_factory": _identity(environment_factory),
            },
        )
        logger.write_status("running")
        for metric in evaluate(
            agent,
            lambda: environment_factory(config.environment),
            getattr(manifest, split),
            max_steps=config.environment.stream_length,
        ):
            logger.log_metrics(
                metric,
                method=checkpoint["method"],
                split=split,
                run_index=checkpoint["run_index"],
                training_episode=checkpoint["training_episode"],
                epsilon=agent.epsilon,
                table_size=agent.table_size,
                elapsed_seconds=perf_counter() - started,
            )
            count += 1
        logger.write_status(
            "completed", metric_records=count, elapsed_seconds=perf_counter() - started
        )
    except BaseException as error:
        logger.write_status(
            "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            error_type=type(error).__name__,
            error=str(error),
            metric_records=count,
        )
        raise
    return logger.directory
