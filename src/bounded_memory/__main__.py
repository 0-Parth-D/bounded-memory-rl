"""Inspect configuration or generate a synthetic episode; no live training CLI yet."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from bounded_memory.config import EnvironmentConfig
from bounded_memory.experiments import ExperimentConfig
from bounded_memory.run_logging import RunLogger
from bounded_memory.stream import generate_episode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", choices=("fixed", "context"),
                        help="episode/config inspection setting (default: fixed)")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--show-config", action="store_true")
    output.add_argument("--generate-episode", type=int, metavar="SEED",
                        help="print simulator episode data, including hidden ground truth")
    output.add_argument("--prepare-run", metavar="DIRECTORY",
                        help="save configuration, disjoint seeds, and provenance; does not train")
    parser.add_argument("--experiment-config", metavar="FILE",
                        help="JSON configuration required with --prepare-run")
    args = parser.parse_args()
    if bool(args.prepare_run) != bool(args.experiment_config):
        parser.error("--prepare-run and --experiment-config must be supplied together")
    if args.prepare_run:
        if args.setting is not None:
            parser.error("For --prepare-run, set the environment setting inside --experiment-config")
        try:
            config = ExperimentConfig.load(args.experiment_config)
            logger = RunLogger.create(args.prepare_run, config,
                                      project_root=Path(__file__).resolve().parents[2])
        except (ValueError, TypeError, KeyError, OSError) as error:
            parser.error(str(error))
        print(f"Prepared run directory: {logger.directory}; no training or evaluation performed.")
    elif args.generate_episode is not None:
        if args.generate_episode < 0:
            parser.error("episode seed must be nonnegative")
        episode = generate_episode(EnvironmentConfig(setting=args.setting or "fixed"), seed=args.generate_episode)
        print(json.dumps(episode.to_dict(), indent=2))
    elif args.show_config:
        print(json.dumps(asdict(EnvironmentConfig(setting=args.setting or "fixed")), indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
