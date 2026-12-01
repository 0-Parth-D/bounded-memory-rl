"""End-to-end study: tuning on validation seeds, final 10-seed runs, baselines, report.

Learning runs use `runner.run_experiment`. Every method
(terminal, hindsight, hindsight_loss) gets its own run directory with the same
master seed, so all methods share an identical seed manifest: the same training
episodes per run index and the same validation/test episodes. Baselines are
evaluated on those same validation/test episodes.

Commands (see README):
    python -m bounded_memory.study tune   --setting fixed
    python -m bounded_memory.study final  --setting fixed
    python -m bounded_memory.study report
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from bounded_memory.baselines import (
    FIFO,
    EstimatedQueryPriority,
    RandomReplacement,
    SeenCount,
    UpdateAwareRecency,
)
from bounded_memory.config import EnvironmentConfig
from bounded_memory.credit import redistribute_credit, redistribute_credit_with_loss
from bounded_memory.environment import make_environment
from bounded_memory.experiments import (
    ExperimentConfig,
    ExplorationSchedule,
    LearningConfig,
    SeedManifest,
)
from bounded_memory.rollout import evaluate_policy
from bounded_memory.runner import run_experiment
from bounded_memory.statistics import t_interval as t_interval
from bounded_memory.stream import generate_episode

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = ("fixed", "context")
# method name -> (runner method label, reward transform)
METHODS = {
    "terminal": ("terminal", None),
    "hindsight": ("hindsight", redistribute_credit),
    "hindsight_loss": ("hindsight", redistribute_credit_with_loss),
}
# Budgets shared by tuning and final runs.
TRAINING_EPISODES = 30000
VALIDATION_EPISODES = 500
TEST_EPISODES = 2000
FINAL_RUNS = 10
FINAL_INTERVAL = 2000
FINAL_MASTER_SEED = 642
# Tuning: every combination is tried for every method and setting.
TUNING_RUNS = 3
TUNING_MASTER_SEED = 20261130
ALPHAS = (0.05, 0.1, 0.2, 0.5)
DECAY_FRACTIONS = (0.25, 0.5, 0.9)  # fraction of budget at which epsilon reaches its minimum
EPSILON_INITIAL, EPSILON_MINIMUM = 1.0, 0.05


def decay_for(fraction: float, budget: int) -> float:
    return (EPSILON_MINIMUM / EPSILON_INITIAL) ** (1.0 / (fraction * budget))


def make_config(
    setting: str,
    alpha: float,
    fraction: float,
    *,
    purpose: str,
    runs: int,
    master_seed: int,
    interval: int,
    test_episodes: int,
    note: str,
    training_episodes: Optional[int] = None,
) -> ExperimentConfig:
    budget = TRAINING_EPISODES if training_episodes is None else training_episodes
    return ExperimentConfig(
        environment=EnvironmentConfig(setting=setting),
        learning=LearningConfig(
            alpha=alpha,
            exploration=ExplorationSchedule(
                EPSILON_INITIAL, EPSILON_MINIMUM, decay_for(fraction, budget)
            ),
        ),
        master_seed=master_seed,
        training_runs=runs,
        training_episodes=budget,
        validation_episodes=VALIDATION_EPISODES,
        test_episodes=test_episodes,
        evaluation_interval=interval,
        purpose=purpose,
        parameter_selection=note,
    )


def _learn(config: ExperimentConfig, method: str, directory: Path, include_test: bool) -> Path:
    label, transform = METHODS[method]
    return run_experiment(
        config,
        directory,
        environment_factory=make_environment,
        project_root=ROOT,
        methods=(label,),
        hindsight_transform=transform,
        include_test=include_test,
    )


def _read_jsonl(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


# --------------------------------------------------------------------------- tuning
def tune(setting: str, output: Path, *, write_selected: bool = True) -> dict:
    """Grid search on validation episodes only; logs every trial. Returns selections."""
    output.mkdir(parents=True, exist_ok=False)
    trials_path = output / "trials.jsonl"
    selections = {}
    for method in METHODS:
        best = None
        for alpha in ALPHAS:
            for fraction in DECAY_FRACTIONS:
                trial_id = f"{method}-a{alpha}-f{fraction}"
                config = make_config(
                    setting,
                    alpha,
                    fraction,
                    purpose="pilot",
                    runs=TUNING_RUNS,
                    master_seed=TUNING_MASTER_SEED,
                    interval=TRAINING_EPISODES,
                    test_episodes=1,
                    note="Tuning trial; validation episodes only.",
                )
                started = time.time()
                directory = _learn(config, method, output / "trials" / trial_id, include_test=False)
                rows = [
                    r
                    for r in _read_jsonl(directory / "metrics.jsonl")
                    if r["split"] == "validation" and r["training_episode"] == TRAINING_EPISODES
                ]
                per_run = [
                    np.mean([r["accuracy"] for r in rows if r["run_index"] == i])
                    for i in range(TUNING_RUNS)
                ]
                record = {
                    "trial_id": trial_id,
                    "setting": setting,
                    "method": method,
                    "alpha": alpha,
                    "epsilon_decay_fraction": fraction,
                    "epsilon_decay": config.learning.exploration.decay,
                    "runs": TUNING_RUNS,
                    "training_episodes": TRAINING_EPISODES,
                    "validation_episodes": VALIDATION_EPISODES,
                    "mean_final_validation_accuracy": float(np.mean(per_run)),
                    "per_run_validation_accuracy": [float(x) for x in per_run],
                    "seconds": round(time.time() - started, 2),
                }
                with trials_path.open("a") as handle:
                    handle.write(json.dumps(record) + "\n")
                print(json.dumps(record), flush=True)
                if (
                    best is None
                    or record["mean_final_validation_accuracy"]
                    > best["mean_final_validation_accuracy"]
                ):
                    best = record
        selections[method] = best
    summary = {
        "setting": setting,
        "selection_rule": "highest mean final validation accuracy over "
        f"{TUNING_RUNS} runs; ties keep the first in grid order",
        "grid": {
            "alpha": ALPHAS,
            "epsilon_decay_fraction": DECAY_FRACTIONS,
            "epsilon_initial": EPSILON_INITIAL,
            "epsilon_minimum": EPSILON_MINIMUM,
        },
        "trials_per_method": len(ALPHAS) * len(DECAY_FRACTIONS),
        "total_trials": len(ALPHAS) * len(DECAY_FRACTIONS) * len(METHODS),
        "tuning_master_seed": TUNING_MASTER_SEED,
        "selected": selections,
    }
    _write_json(output / "selected.json", summary)
    if write_selected:
        _write_json(ROOT / "configs" / "selected" / f"{setting}.json", summary)
    return summary


# --------------------------------------------------------------------------- supplementary checks
def _final_validation(directory: Path, budget: int) -> List[float]:
    rows = [
        r
        for r in _read_jsonl(directory / "metrics.jsonl")
        if r["split"] == "validation" and r["training_episode"] == budget
    ]
    runs = sorted({r["run_index"] for r in rows})
    return [float(np.mean([r["accuracy"] for r in rows if r["run_index"] == i])) for i in runs]


def boundary(setting: str, output: Path) -> None:
    """Terminal's selected alpha (0.5) was the grid maximum: try 0.8 and 1.0 on the
    same tuning seeds/budget. Validation only; logged, not used for selection."""
    output.mkdir(parents=True, exist_ok=False)
    for alpha in (0.8, 1.0):
        for fraction in DECAY_FRACTIONS:
            config = make_config(
                setting,
                alpha,
                fraction,
                purpose="pilot",
                runs=TUNING_RUNS,
                master_seed=TUNING_MASTER_SEED,
                interval=TRAINING_EPISODES,
                test_episodes=1,
                note="Grid-boundary check; validation only.",
            )
            directory = _learn(
                config, "terminal", output / f"terminal-a{alpha}-f{fraction}", include_test=False
            )
            record = {
                "setting": setting,
                "method": "terminal",
                "alpha": alpha,
                "epsilon_decay_fraction": fraction,
                "mean_final_validation_accuracy": float(
                    np.mean(_final_validation(directory, TRAINING_EPISODES))
                ),
            }
            print(json.dumps(record), flush=True)
            with (output / "boundary_check.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")


BUDGETS = (30000, 100000, 200000)
BUDGET_RUNS = 3
BUDGET_MASTER_SEED = 777


def budget(setting: str, output: Path) -> None:
    """Is learning budget-limited? Selected settings, longer training, validation only.
    Epsilon reaches its minimum at the same fraction of each budget."""
    selected = json.loads((ROOT / "configs" / "selected" / f"{setting}.json").read_text())[
        "selected"
    ]
    output.mkdir(parents=True, exist_ok=False)
    for method in ("terminal", "hindsight_loss"):
        choice = selected[method]
        for episodes in BUDGETS:
            config = make_config(
                setting,
                choice["alpha"],
                choice["epsilon_decay_fraction"],
                purpose="pilot",
                runs=BUDGET_RUNS,
                master_seed=BUDGET_MASTER_SEED,
                interval=episodes,
                test_episodes=1,
                note="Budget check; validation only.",
                training_episodes=episodes,
            )
            directory = _learn(config, method, output / f"{method}-{episodes}", include_test=False)
            per_run = _final_validation(directory, episodes)
            record = {
                "setting": setting,
                "method": method,
                "training_episodes": episodes,
                "validation_accuracy": t_interval(per_run),
                "per_run": per_run,
            }
            print(json.dumps(record), flush=True)
            with (output / "budget_check.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")


# --------------------------------------------------------------------------- final
def _baselines(setting: str, manifest: SeedManifest, output: Path) -> None:
    """Baselines on the same validation/test episodes as the learners; one row per episode."""
    config = EnvironmentConfig(setting=setting)
    factory = lambda: make_environment(config)
    rows = []
    for run_index, run in enumerate(manifest.training):
        # Priority is fitted on this run's training-episode quizzes only.
        priority = EstimatedQueryPriority().fit(
            generate_episode(config, seed=seed).quiz_keys for seed in run.episode_seeds
        )
        policies = {
            "random": RandomReplacement(np.random.default_rng(run.agent_seed)),
            "fifo": FIFO(),
            "recency": UpdateAwareRecency(),
            "priority": priority,
        }
        if setting == "context":
            policies["seen_count"] = SeenCount()
        for name, policy in policies.items():
            for split in ("validation", "test"):
                for metric in evaluate_policy(factory, policy, getattr(manifest, split)):
                    rows.append(
                        {
                            "method": name,
                            "setting": setting,
                            "split": split,
                            "run_index": run_index,
                            "training_seed": run.agent_seed,
                            "seed": metric.seed,
                            "accuracy": metric.accuracy,
                            "missing_rate": metric.missing_rate,
                            "stale_rate": metric.stale_rate,
                        }
                    )
        print(f"baselines {setting} run {run_index} done", flush=True)
    meta = {
        "priority_fit": f"each run fits on its own {TRAINING_EPISODES} training-episode quizzes",
        "random_seed": "agent_seed of the matching training run",
        "decisions": "docs/baseline_decisions.md",
    }
    _write_json(output / "baselines_meta.json", meta)
    with (output / "baselines.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def final(setting: str, output: Path) -> None:
    selected = json.loads((ROOT / "configs" / "selected" / f"{setting}.json").read_text())[
        "selected"
    ]
    output.mkdir(parents=True, exist_ok=False)
    manifest = None
    for method, choice in selected.items():
        config = make_config(
            setting,
            choice["alpha"],
            choice["epsilon_decay_fraction"],
            purpose="final",
            runs=FINAL_RUNS,
            master_seed=FINAL_MASTER_SEED,
            interval=FINAL_INTERVAL,
            test_episodes=TEST_EPISODES,
            note=f"Selected by validation grid search ({choice['trial_id']}); see configs/selected/{setting}.json",
        )
        directory = _learn(config, method, output / method, include_test=True)
        current = SeedManifest.load(directory / "seeds.json", config=config)
        if manifest is not None and current.to_dict() != manifest.to_dict():
            raise RuntimeError("Methods must share one seed manifest")
        manifest = current
        print(f"final {setting} {method} done", flush=True)
    _baselines(setting, manifest, output)


# --------------------------------------------------------------------------- report
def _q_coverage(checkpoint: Path, setting: str, seeds: Sequence[int]) -> float:
    """Fraction of greedy test-episode decision states that have a Q-table entry."""
    from bounded_memory.q_learning import QLearningAgent
    from bounded_memory.training import collect_episode

    agent = QLearningAgent.load(checkpoint)
    table = {tuple(e["observation"]) for e in json.loads(checkpoint.read_text())["q_table"]}
    config = EnvironmentConfig(setting=setting)
    seen = total = 0
    for seed in seeds:
        trace = collect_episode(make_environment(config), agent, seed=seed, explore=False)
        for row in trace.transitions:
            total += 1
            seen += row.observation in table
    return seen / total


def report(runs: Path, output: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "data_kind": "project",
        "interval": "95% Student-t across training seeds",
        "auc": "trapezoid area under the validation curve divided by the training budget",
        "settings": {},
    }
    colors = {"terminal": "#1f77b4", "hindsight": "#d62728", "hindsight_loss": "#2ca02c"}
    baseline_styles = {
        "priority": "--",
        "seen_count": "-.",
        "recency": ":",
        "fifo": ":",
        "random": ":",
    }
    table_rows = []
    figure, axes = plt.subplots(1, len(SETTINGS), figsize=(12, 4.4), sharey=True)
    for axis, setting in zip(np.atleast_1d(axes), SETTINGS):
        base = runs / f"final-{setting}"
        if not base.exists():
            continue
        result = {}
        for method in METHODS:
            rows = _read_jsonl(base / method / "metrics.jsonl")
            manifest = json.loads((base / method / "seeds.json").read_text())
            validation = [r for r in rows if r["split"] == "validation"]
            points = sorted({r["training_episode"] for r in validation})
            curve = np.array(
                [
                    [
                        np.mean(
                            [
                                r["accuracy"]
                                for r in validation
                                if r["run_index"] == i and r["training_episode"] == p
                            ]
                        )
                        for p in points
                    ]
                    for i in range(FINAL_RUNS)
                ]
            )
            trapezoid = getattr(np, "trapezoid", None) or np.trapz
            auc = trapezoid(curve, points, axis=1) / TRAINING_EPISODES
            test = [r for r in rows if r["split"] == "test"]
            per_run = {
                k: [np.mean([r[k] for r in test if r["run_index"] == i]) for i in range(FINAL_RUNS)]
                for k in ("accuracy", "missing_rate", "stale_rate")
            }
            final_ckpts = sorted(
                (base / method / "checkpoints").glob(
                    f"*/run-*/episode-{TRAINING_EPISODES:06d}.json"
                )
            )
            table_size = [
                max(r["table_size"] for r in test if r["run_index"] == i) for i in range(FINAL_RUNS)
            ]
            coverage = [_q_coverage(path, setting, manifest["test"][:300]) for path in final_ckpts]
            runtime = [
                max(r["elapsed_seconds"] for r in rows if r["run_index"] == i)
                for i in range(FINAL_RUNS)
            ]
            result[method] = {
                "test_accuracy_per_run": per_run["accuracy"],
                "test_accuracy": t_interval(per_run["accuracy"]),
                "test_missing_rate": t_interval(per_run["missing_rate"]),
                "test_stale_rate": t_interval(per_run["stale_rate"]),
                "validation_auc": t_interval(auc),
                "q_table_size": t_interval(table_size),
                "greedy_state_coverage": t_interval(coverage),
                "cumulative_seconds": runtime[-1],
            }
            mean = curve.mean(axis=0)
            half = np.array([t_interval(curve[:, j])[1] for j in range(len(points))])
            axis.plot(points, mean, color=colors[method], label=method)
            axis.fill_between(points, mean - half, mean + half, color=colors[method], alpha=0.2)
        baselines = _read_jsonl(base / "baselines.jsonl")
        for name in sorted({r["method"] for r in baselines}):
            per = {
                split: {
                    k: [
                        np.mean(
                            [
                                r[k]
                                for r in baselines
                                if r["method"] == name
                                and r["split"] == split
                                and r["run_index"] == i
                            ]
                        )
                        for i in range(FINAL_RUNS)
                    ]
                    for k in ("accuracy", "missing_rate", "stale_rate")
                }
                for split in ("validation", "test")
            }
            result[name] = {
                "test_accuracy_per_run": per["test"]["accuracy"],
                "test_accuracy": t_interval(per["test"]["accuracy"]),
                "test_missing_rate": t_interval(per["test"]["missing_rate"]),
                "test_stale_rate": t_interval(per["test"]["stale_rate"]),
                "validation_accuracy": t_interval(per["validation"]["accuracy"]),
            }
            axis.axhline(
                result[name]["validation_accuracy"][0],
                color="gray",
                linestyle=baseline_styles.get(name, ":"),
                linewidth=1,
            )
            if name in ("priority", "seen_count"):
                axis.annotate(
                    name,
                    (TRAINING_EPISODES, result[name]["validation_accuracy"][0]),
                    fontsize=7,
                    color="gray",
                    xytext=(3, 0),
                    textcoords="offset points",
                    va="center",
                )
        naive = np.mean(
            [result[n]["validation_accuracy"][0] for n in ("random", "fifo", "recency")]
        )
        axis.annotate(
            "random / FIFO /\nrecency",
            (TRAINING_EPISODES, naive),
            fontsize=7,
            color="gray",
            xytext=(3, -8),
            textcoords="offset points",
            va="center",
        )
        reference = 0.9 if setting == "fixed" else 0.8
        axis.axhline(reference, color="black", linewidth=0.8)
        axis.annotate(
            f"reference {reference}",
            (0, reference),
            fontsize=7,
            xytext=(2, 3),
            textcoords="offset points",
        )
        axis.set_title(f"{setting} setting")
        axis.set_xlabel("training episodes")
        axis.set_xlim(0, TRAINING_EPISODES * 1.12)
        axis.grid(alpha=0.3)
        # Paired differences across matched training seeds.
        pairs = {}
        for a, b in (
            ("hindsight", "terminal"),
            ("hindsight_loss", "terminal"),
            ("hindsight_loss", "hindsight"),
        ):
            diff = np.array(result[a]["test_accuracy_per_run"]) - np.array(
                result[b]["test_accuracy_per_run"]
            )
            pairs[f"{a} - {b}"] = t_interval(diff)
        best_baseline = "priority" if setting == "fixed" else "seen_count"
        for method in METHODS:
            diff = np.array(result[method]["test_accuracy_per_run"]) - np.array(
                result[best_baseline]["test_accuracy_per_run"]
            )
            pairs[f"{method} - {best_baseline}"] = t_interval(diff)
        result["paired_test_accuracy_differences"] = pairs
        summary["settings"][setting] = result
        for name, values in result.items():
            if name == "paired_test_accuracy_differences":
                continue
            fmt = lambda pair: (
                f"{pair[0]:.3f} ± {pair[1]:.3f}" if math.isfinite(pair[1]) else f"{pair[0]:.3f}"
            )
            table_rows.append(
                [
                    setting,
                    name,
                    fmt(values["test_accuracy"]),
                    fmt(values["test_missing_rate"]),
                    fmt(values["test_stale_rate"]),
                    fmt(values["validation_auc"]) if "validation_auc" in values else "—",
                    f"{values['q_table_size'][0]:.0f}" if "q_table_size" in values else "—",
                    fmt(values["greedy_state_coverage"])
                    if "greedy_state_coverage" in values
                    else "—",
                ]
            )
    np.atleast_1d(axes)[0].set_ylabel("held-out validation accuracy (greedy)")
    np.atleast_1d(axes)[0].legend(loc="lower right", fontsize=8)
    figure.suptitle(
        f"Mean over {FINAL_RUNS} training seeds, shaded 95% t-interval; gray = baselines"
    )
    figure.tight_layout()
    figure.savefig(output / "learning_curves.png", dpi=160)
    figure.savefig(output / "learning_curves.pdf")
    header = [
        "setting",
        "method",
        "test accuracy",
        "missing rate",
        "stale rate",
        "AUC (val)",
        "Q-table size",
        "greedy-state coverage",
    ]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in table_rows]
    lines.append("")
    lines.append(
        f"Test: {TEST_EPISODES} held-out episodes per run, {FINAL_RUNS} training seeds; "
        "± is a 95% Student-t interval across seeds."
    )
    (output / "results_table.md").write_text("\n".join(lines) + "\n")
    _write_json(output / "summary.json", summary)
    print("\n".join(lines))
    print(
        json.dumps(
            {s: v["paired_test_accuracy_differences"] for s, v in summary["settings"].items()},
            indent=1,
        )
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=("tune", "final", "report", "boundary", "budget"))
    parser.add_argument("--setting", choices=SETTINGS)
    parser.add_argument("--runs", default=str(ROOT / "runs"))
    parser.add_argument("--artifacts", default=str(ROOT / "artifacts"))
    args = parser.parse_args()
    runs = Path(args.runs)
    if args.command != "report" and not args.setting:
        parser.error("--setting is required")
    if args.command == "tune":
        tune(args.setting, runs / f"tune-{args.setting}")
    elif args.command == "boundary":
        boundary(args.setting, runs / f"boundary-{args.setting}")
    elif args.command == "budget":
        budget(args.setting, runs / f"budget-{args.setting}")
    elif args.command == "final":
        final(args.setting, runs / f"final-{args.setting}")
    else:
        report(runs, Path(args.artifacts))


if __name__ == "__main__":
    main()
