"""Inspect inputs, prepare runs, execute experiments, or evaluate saved models."""

import argparse
import importlib
import json
from dataclasses import asdict
from pathlib import Path

from bounded_memory.config import EnvironmentConfig
from bounded_memory.experiments import ExperimentConfig
from bounded_memory.run_logging import RunLogger
from bounded_memory.runner import evaluate_checkpoint, run_experiment
from bounded_memory.smoke import make_smoke_environment
from bounded_memory.stream import generate_episode


def _callable(reference):
    module, separator, name = reference.partition(":")
    if not separator or not module or not name:
        raise ValueError("Callable references must use module:function syntax")
    function = getattr(importlib.import_module(module), name)
    if not callable(function):
        raise ValueError(f"{reference} is not callable")
    return function


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--setting",
        choices=("fixed", "context"),
        help="episode/config inspection setting (default: fixed)",
    )
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--show-config", action="store_true")
    output.add_argument(
        "--generate-episode",
        type=int,
        metavar="SEED",
        help="print simulator episode data, including hidden ground truth",
    )
    output.add_argument(
        "--prepare-run",
        metavar="DIRECTORY",
        help="save configuration, disjoint seeds, and provenance; does not train",
    )
    output.add_argument(
        "--run-experiment", metavar="DIRECTORY", help="execute into a new run directory"
    )
    output.add_argument(
        "--evaluate-model", metavar="MODEL", help="evaluate a checkpoint from a saved run"
    )
    parser.add_argument(
        "--experiment-config",
        metavar="FILE",
        help="JSON configuration required to prepare or execute a run",
    )
    adapter = parser.add_mutually_exclusive_group()
    adapter.add_argument(
        "--smoke", action="store_true", help="use fake data for software checks only"
    )
    adapter.add_argument(
        "--environment-factory",
        metavar="MODULE:FUNCTION",
        help="callable taking EnvironmentConfig and returning an environment",
    )
    parser.add_argument("--methods", nargs="+", choices=("terminal", "hindsight"))
    parser.add_argument("--reward-transform", metavar="MODULE:FUNCTION", help="hindsight callback")
    parser.add_argument(
        "--seed-manifest", metavar="FILE", help="reuse a saved manifest for experiment execution"
    )
    parser.add_argument(
        "--include-test", action="store_true", help="also evaluate final policies on test episodes"
    )
    parser.add_argument(
        "--evaluation-output", metavar="DIRECTORY", help="new saved-model evaluation directory"
    )
    parser.add_argument(
        "--split", choices=("validation", "test"), help="saved-model evaluation split"
    )
    args = parser.parse_args()
    execution = bool(args.run_experiment or args.evaluate_model)
    needs_config = bool(args.prepare_run or args.run_experiment)
    if needs_config != bool(args.experiment_config):
        parser.error("--experiment-config is required only with --prepare-run or --run-experiment")
    if (needs_config or args.evaluate_model) and args.setting is not None:
        parser.error("Run settings come from the experiment configuration, not --setting")
    if execution != bool(args.smoke or args.environment_factory):
        parser.error("Execution requires exactly one of --smoke or --environment-factory")
    if bool(args.evaluate_model) != bool(args.evaluation_output):
        parser.error("--evaluate-model and --evaluation-output must be supplied together")
    if args.split and not args.evaluate_model:
        parser.error("--split is only for --evaluate-model")
    if (
        args.methods or args.reward_transform or args.seed_manifest or args.include_test
    ) and not args.run_experiment:
        parser.error(
            "Methods, reward transform, seed manifest, and --include-test are only for --run-experiment"
        )
    if args.reward_transform and "hindsight" not in (args.methods or ("terminal",)):
        parser.error("--reward-transform requires --methods hindsight (or terminal hindsight)")
    try:
        project_root = Path(__file__).resolve().parents[2]
        if args.run_experiment or args.evaluate_model:
            factory = make_smoke_environment if args.smoke else _callable(args.environment_factory)
            data_kind = "software_test" if args.smoke else "project"
            if args.run_experiment:
                from bounded_memory.experiments import SeedManifest

                config = ExperimentConfig.load(args.experiment_config)
                manifest = (
                    SeedManifest.load(args.seed_manifest, config=config)
                    if args.seed_manifest
                    else None
                )
                callback = _callable(args.reward_transform) if args.reward_transform else None
                directory = run_experiment(
                    config,
                    args.run_experiment,
                    environment_factory=factory,
                    project_root=project_root,
                    methods=args.methods or ("terminal",),
                    hindsight_transform=callback,
                    manifest=manifest,
                    include_test=args.include_test,
                    data_kind=data_kind,
                )
            else:
                directory = evaluate_checkpoint(
                    args.evaluate_model,
                    args.evaluation_output,
                    environment_factory=factory,
                    project_root=project_root,
                    split=args.split or "validation",
                    data_kind=data_kind,
                )
            print(f"Completed {data_kind} execution: {directory}")
            if args.smoke:
                print("Fake-environment software check only; not project experiment results.")
        elif args.prepare_run:
            config = ExperimentConfig.load(args.experiment_config)
            logger = RunLogger.create(args.prepare_run, config, project_root=project_root)
            print(
                f"Prepared run directory: {logger.directory}; no training or evaluation performed."
            )
        elif args.generate_episode is not None:
            if args.generate_episode < 0:
                parser.error("episode seed must be nonnegative")
            episode = generate_episode(
                EnvironmentConfig(setting=args.setting or "fixed"), seed=args.generate_episode
            )
            print(json.dumps(episode.to_dict(), indent=2))
        elif args.show_config:
            print(json.dumps(asdict(EnvironmentConfig(setting=args.setting or "fixed")), indent=2))
        else:
            parser.print_help()
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        ImportError,
        AttributeError,
        RuntimeError,
    ) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
