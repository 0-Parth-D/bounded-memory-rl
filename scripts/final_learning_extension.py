"""Fresh ten-seed confirmation of frozen validation-selected reward methods."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np

from bounded_memory.baselines import (
    FIFO,
    EstimatedQueryPriority,
    RandomReplacement,
    SeenCount,
    UpdateAwareRecency,
)
from bounded_memory.config import EnvironmentConfig
from bounded_memory.credit import redistribute_credit_with_loss
from bounded_memory.environment import make_environment
from bounded_memory.experiments import (
    ExperimentConfig,
    ExplorationSchedule,
    LearningConfig,
    SeedManifest,
    make_seed_manifest,
    manifest_seed_values,
)
from bounded_memory.marginal_credit import (
    redistribute_marginal_credit,
    redistribute_mixed_marginal_credit,
)
from bounded_memory.rollout import evaluate_policy
from bounded_memory.run_logging import provenance
from bounded_memory.runner import run_experiment
from bounded_memory.storage import write_json as dump
from bounded_memory.stream import generate_episode


def configuration(setting, choice):
    return ExperimentConfig(
        environment=EnvironmentConfig(setting=setting),
        learning=LearningConfig(
            alpha=choice["alpha"], exploration=ExplorationSchedule(1, 0.05, 0.05 ** (1 / 27000))
        ),
        master_seed=20261204,
        training_runs=10,
        training_episodes=30000,
        validation_episodes=1000,
        test_episodes=4000,
        evaluation_interval=5000,
        purpose="final",
        parameter_selection="Frozen from shaping-pilot fresh-validation selection; "
        + choice["family"]
        + "; no final test scores used for selection.",
    )


def worker(output, setting, method):
    root = Path(output)
    selected = json.loads((root / "selected-final.json").read_text())[setting]
    config = configuration(setting, selected["terminal"])
    manifest = SeedManifest.load(root / "seeds.json", config=config)
    if method == "baselines":
        rows = []
        for index, seeds in enumerate(manifest.training):
            priority = EstimatedQueryPriority().fit(
                generate_episode(config.environment, seed=seed).quiz_keys
                for seed in seeds.episode_seeds
            )
            policies = {
                "priority": priority,
                "random": RandomReplacement(np.random.default_rng(seeds.agent_seed)),
                "fifo": FIFO(),
                "recency": UpdateAwareRecency(),
            }
            if setting == "context":
                policies["seen_count"] = SeenCount()
            for name, policy in policies.items():
                for row in evaluate_policy(
                    lambda: make_environment(config.environment), policy, manifest.test
                ):
                    rows.append(
                        {**asdict(row), "method": name, "setting": setting, "run_index": index}
                    )
        directory = root / setting
        directory.mkdir(exist_ok=True)
        with (directory / "baselines.jsonl").open("w") as file:
            for row in rows:
                file.write(json.dumps(row) + "\n")
    else:
        choice = selected[method]
        config = configuration(setting, choice)
        callback = {
            "loss_debit": redistribute_credit_with_loss,
            "marginal": redistribute_marginal_credit,
            "mixed_marginal": redistribute_mixed_marginal_credit,
        }.get(choice["family"])
        directory = root / setting / method
        directory.parent.mkdir(exist_ok=True)
        run_experiment(
            config,
            directory,
            environment_factory=make_environment,
            project_root=Path(__file__).resolve().parents[1],
            methods=("terminal" if method == "terminal" else "hindsight",),
            hindsight_transform=callback,
            manifest=manifest,
            include_test=True,
        )
        dump(directory / "extension-method.json", choice)
    return {"setting": setting, "method": method, "status": "completed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pilot", type=Path, default=Path("runs/learning-extension-001/shaping-pilot")
    )
    parser.add_argument("--output", type=Path, default=Path("runs/learning-extension-001/final"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or not 1 <= args.workers <= 4:
        parser.error("Use a new output directory and one to four workers")
    if json.loads((args.pilot / "status.json").read_text())["status"] != "completed":
        parser.error("The full shaping pilot must finish before final selection")
    pilot = json.loads((args.pilot / "selected.json").read_text())
    selected, passed = {}, False
    for setting, families in pilot.items():
        best = max(
            (families["marginal"], families["mixed_marginal"]),
            key=lambda row: row["validation_accuracy"][0],
        )
        selected[setting] = {
            "terminal": families["td_fixed"],
            "loss_debit": families["loss_debit"],
            "marginal_selected": best,
        }
        passed |= (
            best["validation_accuracy"][0] - families["loss_debit"]["validation_accuracy"][0]
            >= 0.005
        )
    if not passed:
        parser.error("The preregistered validation improvement gate did not pass")
    config = configuration("fixed", selected["fixed"]["terminal"])
    manifest = make_seed_manifest(config)
    fresh = manifest_seed_values(manifest.to_dict())
    previous = [
        args.pilot / "seeds.json",
        Path("runs/learning-extension-001/pilot/seeds.json"),
        Path("runs/reproduction-001/final-fixed/terminal/seeds.json"),
    ]
    previous += list(Path("runs/reproduction-001/tune-fixed/terminal/trials").glob("*/seeds.json"))[
        :1
    ]
    previous += list(Path("runs/reproduction-001/budget-fixed").glob("terminal-*/seeds.json"))
    for path in previous:
        if fresh & manifest_seed_values(json.loads(path.read_text())):
            raise ValueError("Final confirmation seeds overlap a previous phase")
    args.output.mkdir(parents=True)
    dump(args.output / "selected-final.json", selected)
    dump(args.output / "seeds.json", manifest.to_dict())
    dump(args.output / "provenance.json", provenance(Path(__file__).resolve().parents[1]))
    dump(
        args.output / "protocol.json",
        {
            "training_runs": 10,
            "training_episodes": 30000,
            "test_episodes": 4000,
            "master_seed": 20261204,
            "selection_frozen_before_test": True,
            "selection_budget_note": "Marginal candidate chooses between two named weights with three alphas each; references choose among three alphas. Matched per-alpha pilot results are retained.",
            "primary_comparisons": [
                "marginal_selected - loss_debit",
                "marginal_selected - terminal",
                "marginal_selected - strongest baseline",
            ],
            "post_hoc_extension": True,
            "no_further_tuning_after_test": True,
        },
    )
    completed = []
    dump(args.output / "status.json", {"status": "running", "completed": completed, "total": 8})
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            jobs = [
                (setting, method)
                for method in ("marginal_selected", "loss_debit", "terminal", "baselines")
                for setting in ("fixed", "context")
            ]
            futures = [executor.submit(worker, str(args.output.resolve()), *job) for job in jobs]
            for future in as_completed(futures):
                result = future.result()
                completed.append(result)
                dump(
                    args.output / "status.json",
                    {"status": "running", "completed": completed, "total": 8},
                )
                print(json.dumps(result), flush=True)
        dump(
            args.output / "status.json", {"status": "completed", "completed": completed, "total": 8}
        )
    except BaseException as error:
        dump(
            args.output / "status.json",
            {"status": "failed", "completed": completed, "error": str(error)},
        )
        raise


if __name__ == "__main__":
    main()
