"""Fresh-validation pilot: return target x step-size control, plus reward controls.

No test episodes are evaluated. Original experiment outputs are never changed.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from bounded_memory.config import EnvironmentConfig
from bounded_memory.credit import redistribute_credit, redistribute_credit_with_loss
from bounded_memory.environment import make_environment
from bounded_memory.episodic_control import EpisodicControlAgent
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
from bounded_memory.run_logging import provenance
from bounded_memory.statistics import t_interval
from bounded_memory.storage import write_json as dump
from bounded_memory.training import evaluate, train

FAMILIES = {
    "td_fixed": ("td", 0.0, "terminal"),
    "td_decay": ("td", 0.6, "terminal"),
    "mc_fixed": ("mc", 0.0, "terminal"),
    "mc_decay": ("mc", 0.6, "terminal"),
    "write_credit": ("td", 0.0, "hindsight"),
    "loss_debit": ("td", 0.0, "hindsight_loss"),
}
ALPHAS = (0.1, 0.5)
POINTS = (0, 1000, 5000, 10000, 20000, 30000)


def base_config(setting):
    return ExperimentConfig(
        environment=EnvironmentConfig(setting=setting),
        learning=LearningConfig(
            alpha=0.5, exploration=ExplorationSchedule(1.0, 0.05, 0.05 ** (1 / 27000))
        ),
        master_seed=20261201,
        training_runs=3,
        training_episodes=30000,
        validation_episodes=1000,
        test_episodes=1,
        evaluation_interval=5000,
        purpose="pilot",
        parameter_selection="Predeclared fresh-validation pilot; see protocol.json for the candidate grid. No test evaluation.",
    )


def worker(output, setting, family, alpha):
    root = Path(output)
    directory = root / setting / (family + "-a" + str(alpha))
    directory.mkdir(parents=True, exist_ok=False)
    protocol = json.loads((root / "protocol.json").read_text())
    config = replace(
        base_config(setting),
        master_seed=protocol["master_seed"],
        learning=replace(base_config(setting).learning, alpha=alpha),
    )
    manifest = SeedManifest.load(root / "seeds.json", config=config)
    target, power, reward = protocol["families"][family]
    transforms = {
        "hindsight": redistribute_credit,
        "hindsight_loss": redistribute_credit_with_loss,
        "marginal": redistribute_marginal_credit,
        "mixed_marginal": redistribute_mixed_marginal_credit,
    }
    dump(
        directory / "config.json",
        {"experiment": config.to_dict(), "target": target, "step_decay": power, "reward": reward},
    )
    factory = lambda: make_environment(config.environment)
    records, scores = [], []
    started = time.perf_counter()
    for run_index, seeds in enumerate(manifest.training):
        agent = EpisodicControlAgent(
            target=target, step_decay=power, alpha=alpha, epsilon=1, seed=seeds.agent_seed
        )

        def validation(completed):
            rows = evaluate(agent, factory, manifest.validation)
            record = {
                "run_index": run_index,
                "training_episode": completed,
                "accuracy": float(np.mean([row.accuracy for row in rows])),
                "missing_rate": float(np.mean([row.missing_rate for row in rows])),
                "stale_rate": float(np.mean([row.stale_rate for row in rows])),
                "table_size": agent.table_size,
            }
            records.append(record)
            with (directory / "validation.jsonl").open("a") as file:
                file.write(json.dumps(record) + "\n")
            return record["accuracy"]

        validation(0)
        for episode_index, seed in enumerate(seeds.episode_seeds):
            agent.epsilon = config.learning.exploration.value(episode_index)
            kwargs = {} if reward == "terminal" else {"reward_transform": transforms[reward]}
            train(agent, factory, (seed,), **kwargs)
            if episode_index + 1 in POINTS:
                score = validation(episode_index + 1)
        scores.append(score)
        agent.save(directory / ("agent-" + str(run_index) + ".json"))
    result = {
        "setting": setting,
        "family": family,
        "alpha": alpha,
        "target": target,
        "step_decay": power,
        "reward": reward,
        "validation_accuracy": t_interval(scores),
        "per_run": scores,
        "seconds": time.perf_counter() - started,
        "test_evaluated": False,
    }
    dump(directory / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/learning-extension-001/pilot"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--shaping", action="store_true", help="separate, fresh-seed marginal-credit pilot"
    )
    args = parser.parse_args()
    if args.output.exists() or not 1 <= args.workers <= 4:
        parser.error("Use a new output directory and one to four workers")
    args.output.mkdir(parents=True)
    families = (
        {
            "td_fixed": ("td", 0.0, "terminal"),
            "loss_debit": ("td", 0.0, "hindsight_loss"),
            "marginal": ("td", 0.0, "marginal"),
            "mixed_marginal": ("td", 0.0, "mixed_marginal"),
        }
        if args.shaping
        else FAMILIES
    )
    alphas = (0.05, 0.1, 0.5) if args.shaping else ALPHAS
    config = (
        replace(base_config("fixed"), master_seed=20261203)
        if args.shaping
        else base_config("fixed")
    )
    manifest = make_seed_manifest(config)
    old_paths = [Path("runs/reproduction-001/final-fixed/terminal/seeds.json")]
    old_paths += list(
        Path("runs/reproduction-001/tune-fixed/terminal/trials").glob("*/seeds.json")
    )[:1]
    old_paths += list(Path("runs/reproduction-001/budget-fixed").glob("terminal-*/seeds.json"))
    if args.shaping:
        old_paths.append(Path("runs/learning-extension-001/pilot/seeds.json"))
    fresh = manifest_seed_values(manifest.to_dict())
    for path in old_paths:
        if path.exists() and fresh & manifest_seed_values(json.loads(path.read_text())):
            raise ValueError("Fresh pilot seeds overlap earlier study data")
    dump(args.output / "seeds.json", manifest.to_dict())
    dump(args.output / "provenance.json", provenance(Path(__file__).resolve().parents[1]))
    dump(
        args.output / "protocol.json",
        {
            "families": families,
            "alphas": alphas,
            "points": POINTS,
            "training_runs": 3,
            "training_episodes": 30000,
            "validation_episodes": 1000,
            "exploration": asdict(config.learning.exploration),
            "master_seed": config.master_seed,
            "selection": "Highest mean final validation accuracy; ties retain the earlier alpha.",
            "followup_gate": (
                "Marginal or mixed marginal improves over tuned loss_debit by >= 0.005 in at least one setting."
                if args.shaping
                else "New target/step-size family improves validation over tuned td_fixed by >= 0.01 in at least one setting."
            ),
            "test_evaluated": False,
            "original_outputs_modified": False,
        },
    )
    results = []
    jobs = [
        (setting, family, alpha)
        for setting in ("fixed", "context")
        for family in families
        for alpha in alphas
    ]
    dump(args.output / "status.json", {"status": "running", "completed": 0, "total": len(jobs)})
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(worker, str(args.output.resolve()), *job) for job in jobs]
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                print(json.dumps(result), flush=True)
                dump(
                    args.output / "status.json",
                    {"status": "running", "completed": len(results), "total": len(jobs)},
                )
        selections = {}
        for setting in ("fixed", "context"):
            selections[setting] = {}
            for family in families:
                rows = sorted(
                    (
                        row
                        for row in results
                        if row["setting"] == setting and row["family"] == family
                    ),
                    key=lambda row: row["alpha"],
                )
                selections[setting][family] = max(
                    rows, key=lambda row: row["validation_accuracy"][0]
                )
        dump(args.output / "results.json", results)
        dump(args.output / "selected.json", selections)
        dump(
            args.output / "status.json",
            {
                "status": "completed",
                "completed": len(results),
                "total": len(jobs),
                "test_evaluated": False,
            },
        )
    except BaseException as error:
        dump(
            args.output / "status.json",
            {"status": "failed", "completed": len(results), "error": str(error)},
        )
        raise


if __name__ == "__main__":
    main()
