"""Frozen fresh-test confirmation for the agent-state extension (December 1, 2026).

Protocol fixed before any test evaluation (see docs/agent_state_extension.md):
- Learners use the unchanged EpisodicControlAgent / QLearningAgent; 500,000
  training episodes; epsilon 1 -> 0.05 by 90% of training; 10 training seeds.
- context: mc_agent_state (MC, alpha 0.5, step decay 0.6, rank_seen state, cap 2),
           mc_public (same learner, public observation),
           td_marginal_public (TD Q-learning, alpha 0.05, pure marginal credit).
- fixed:   mc_public (rank relabelling does not apply: keys are not exchangeable).
- References on the same test episodes: Bayes-optimal planner, seen-count (context),
  priority (fitted per run on its first 30,000 training quizzes), random, FIFO, recency.
- 5,000 fresh test episodes and 1,000 validation episodes per setting from master
  seed 20261208; validation curve every 50,000 episodes. Test is evaluated once.

Usage: python scripts/agent_state_confirmation.py --output runs/agent-state-confirmation
                                                   --evidence results/agent-state-extension-001
"""

import argparse
import gzip
import json
import os
import platform
import random
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from bounded_memory.agent_state import AgentStateLearner
from bounded_memory.baselines import (
    FIFO,
    EstimatedQueryPriority,
    RandomReplacement,
    SeenCount,
    UpdateAwareRecency,
)
from bounded_memory.ceiling import BayesOptimalPolicy, bayes_optimal
from bounded_memory.config import EnvironmentConfig
from bounded_memory.contracts import identity_rewards
from bounded_memory.environment import make_environment
from bounded_memory.episodic_control import EpisodicControlAgent
from bounded_memory.marginal_credit import redistribute_marginal_credit
from bounded_memory.q_learning import QLearningAgent
from bounded_memory.rollout import evaluate_policy
from bounded_memory.statistics import t_interval
from bounded_memory.stream import generate_episode
from bounded_memory.training import evaluate, train

MASTER_SEED = 20261208
EPISODES = 500_000
RUNS = 10
TEST_EPISODES = 5_000
VALIDATION_EPISODES = 1_000
CURVE_INTERVAL = 50_000
PRIORITY_FIT_EPISODES = 30_000
if os.environ.get("AGENT_STATE_SMOKE") == "1":  # software check only, never results
    EPISODES, RUNS, TEST_EPISODES, VALIDATION_EPISODES = 2_000, 2, 50, 20
    CURVE_INTERVAL, PRIORITY_FIT_EPISODES = 1_000, 100
METHODS = {
    "context": ("mc_agent_state", "mc_public", "td_marginal_public"),
    "fixed": ("mc_public",),
}


def held_out(setting):
    """Validation and test seeds for a setting (small, stored with the evidence)."""
    rng = random.Random(f"{MASTER_SEED}-{setting}-held-out")
    seeds = [rng.getrandbits(62) for _ in range(VALIDATION_EPISODES + TEST_EPISODES)]
    if len(set(seeds)) != len(seeds):
        raise RuntimeError("Held-out seeds collided")
    return {"validation": seeds[:VALIDATION_EPISODES], "test": seeds[VALIDATION_EPISODES:]}


def run_seeds(setting, run_index):
    """Agent seed and training-episode seeds for one run, from their own RNG stream."""
    rng = random.Random(f"{MASTER_SEED}-{setting}-run-{run_index}")
    return rng.getrandbits(62), [rng.getrandbits(62) for _ in range(EPISODES)]


def check_disjoint():
    """Training seeds must not reuse any held-out seed (checked for every run)."""
    for setting in ("fixed", "context"):
        held = held_out(setting)
        reserved = set(held["validation"]) | set(held["test"])
        for run_index in range(RUNS):
            agent_seed, training = run_seeds(setting, run_index)
            if reserved.intersection(training) or agent_seed in reserved:
                raise RuntimeError("Training and held-out seeds overlap")


def make_learner(method, agent_seed):
    if method.startswith("mc"):
        inner = EpisodicControlAgent(
            target="mc", step_decay=0.6, alpha=0.5, epsilon=1.0, seed=agent_seed
        )
    else:
        inner = QLearningAgent(alpha=0.05, epsilon=1.0, seed=agent_seed)
    if method == "mc_agent_state":
        return inner, AgentStateLearner(inner, repetition_cap=2, mode="rank_seen")
    return inner, inner


def learner_job(args):
    setting, method, run_index = args
    config = EnvironmentConfig(setting=setting)
    factory = lambda: make_environment(config)  # noqa: E731
    seeds = held_out(setting)
    agent_seed, training = run_seeds(setting, run_index)
    inner, agent = make_learner(method, agent_seed)
    transform = redistribute_marginal_credit if method == "td_marginal_public" else identity_rewards
    decay = 0.05 ** (1 / (0.9 * EPISODES))
    curve = []
    started = time.time()
    for index, seed in enumerate(training):
        agent.epsilon = max(0.05, decay**index)
        train(agent, factory, (seed,), reward_transform=transform)
        if (index + 1) % CURVE_INTERVAL == 0:
            accuracy = np.mean([m.accuracy for m in evaluate(agent, factory, seeds["validation"])])
            curve.append([index + 1, float(accuracy)])
    test = evaluate(agent, factory, seeds["test"])
    return {
        "setting": setting,
        "method": method,
        "run_index": run_index,
        "agent_seed": agent_seed,
        "validation_curve": curve,
        "test_accuracy": [m.accuracy for m in test],
        "test_missing": [m.missing_rate for m in test],
        "test_stale": [m.stale_rate for m in test],
        "table_size": inner.table_size,
        "seconds": round(time.time() - started, 1),
    }


def baseline_rows(setting):
    seeds = held_out(setting)
    config = EnvironmentConfig(setting=setting)
    factory = lambda: make_environment(config)  # noqa: E731
    rows = []

    def record(name, run_index, policy):
        metrics = evaluate_policy(factory, policy, seeds["test"])
        rows.append(
            {
                "setting": setting,
                "method": name,
                "run_index": run_index,
                "test_accuracy": [m.accuracy for m in metrics],
                "test_missing": [m.missing_rate for m in metrics],
                "test_stale": [m.stale_rate for m in metrics],
            }
        )

    record("bayes_planner", 0, BayesOptimalPolicy(config))
    record("fifo", 0, FIFO())
    record("recency", 0, UpdateAwareRecency())
    if setting == "context":
        record("seen_count", 0, SeenCount())
    for run_index in range(RUNS):
        agent_seed, training = run_seeds(setting, run_index)
        quizzes = (
            generate_episode(config, seed=s).quiz_keys for s in training[:PRIORITY_FIT_EPISODES]
        )
        record("priority", run_index, EstimatedQueryPriority().fit(quizzes))
        record("random", run_index, RandomReplacement(np.random.default_rng(agent_seed)))
    return rows


def summarize(rows):
    summary = {}
    for setting in ("fixed", "context"):
        per_method = {}
        for row in rows:
            if row["setting"] != setting:
                continue
            per_method.setdefault(row["method"], []).append(row)
        result = {}
        for method, group in per_method.items():
            group.sort(key=lambda r: r["run_index"])
            means = {
                k: [float(np.mean(r[f"test_{k}"])) for r in group]
                for k in ("accuracy", "missing", "stale")
            }
            entry = {
                "runs": len(group),
                "test_accuracy_per_run": means["accuracy"],
                **{
                    f"test_{k}": t_interval(v) if len(v) > 1 else (v[0], 0.0)
                    for k, v in means.items()
                },
            }
            if "validation_curve" in group[0]:
                points = [p[0] for p in group[0]["validation_curve"]]
                values = np.array([[p[1] for p in r["validation_curve"]] for r in group])
                entry["validation_curve"] = {
                    "episodes": points,
                    "mean": values.mean(axis=0).tolist(),
                    "interval": [t_interval(values[:, j])[1] for j in range(len(points))],
                }
                entry["table_size"] = t_interval([r["table_size"] for r in group])
                entry["seconds_per_run"] = float(np.mean([r["seconds"] for r in group]))
            result[method] = entry
        learners = METHODS[setting]
        references = ["bayes_planner", "priority"] + (
            ["seen_count"] if setting == "context" else []
        )
        paired = {}
        for learner in learners:
            mine = np.array(result[learner]["test_accuracy_per_run"])
            for reference in references + [m for m in learners if m != learner]:
                other = np.array(result[reference]["test_accuracy_per_run"])
                other = other if len(other) == len(mine) else np.repeat(other, len(mine))
                paired[f"{learner} - {reference}"] = t_interval(mine - other)
        result["paired_test_accuracy_differences"] = paired
        result["exact_optimum"] = bayes_optimal(EnvironmentConfig(setting=setting))[
            "optimal_expected_accuracy"
        ]
        summary[setting] = result
    return summary


def write_table(summary, path):
    lines = [
        "| setting | method | test accuracy | missing | stale |",
        "|---|---|---|---|---|",
    ]
    fmt = lambda p: f"{p[0]:.4f} ± {p[1]:.4f}"  # noqa: E731
    for setting, result in ((s, summary[s]) for s in ("fixed", "context")):
        for method, entry in result.items():
            if not isinstance(entry, dict) or "test_accuracy" not in entry:
                continue
            lines.append(
                f"| {setting} | {method} | {fmt(entry['test_accuracy'])} | "
                f"{fmt(entry['test_missing'])} | {fmt(entry['test_stale'])} |"
            )
        lines.append(f"| {setting} | exact optimum (DP) | {result['exact_optimum']:.4f} | | |")
    lines += ["", "Paired differences (mean ± 95% t-interval across training seeds):", ""]
    for setting, result in ((s, summary[s]) for s in ("fixed", "context")):
        for name, pair in result["paired_test_accuracy_differences"].items():
            lines.append(f"- {setting}: {name}: {pair[0]:+.4f} ± {pair[1]:.4f}")
    lines.append("")
    lines.append(
        f"{TEST_EPISODES} fresh test episodes per setting, shared by every method; "
        f"{RUNS} training seeds of {EPISODES:,} episodes; master seed {MASTER_SEED}."
    )
    path.write_text("\n".join(lines) + "\n")


def validation_references(setting):
    """Planner (and seen-count in context) scored on the curves' own validation episodes.

    In fixed, priority with the true frequencies is the optimal policy, so only the
    planner line is drawn."""
    config = EnvironmentConfig(setting=setting)
    seeds = held_out(setting)["validation"]
    factory = lambda: make_environment(config)  # noqa: E731
    policies = {"bayes_planner": BayesOptimalPolicy(config)}
    if setting == "context":
        policies["seen_count"] = SeenCount()
    return {
        name: float(np.mean([m.accuracy for m in evaluate_policy(factory, policy, seeds)]))
        for name, policy in policies.items()
    }


def plot(summary, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    colors = {"mc_agent_state": "#2ca02c", "mc_public": "#1f77b4", "td_marginal_public": "#d62728"}
    for axis, setting in zip(axes, ("fixed", "context")):
        result = summary[setting]
        for method in METHODS[setting]:
            curve = result[method]["validation_curve"]
            x, mean, half = (np.array(curve[k]) for k in ("episodes", "mean", "interval"))
            axis.plot(x, mean, color=colors[method], label=method, marker="o", markersize=3)
            axis.fill_between(x, mean - half, mean + half, color=colors[method], alpha=0.2)
        references = summary.get("validation_references", {}).get(setting) or validation_references(
            setting
        )
        for name, value in references.items():
            style = {"bayes_planner": ("black", "-")}.get(name, ("gray", "--"))
            axis.axhline(value, color=style[0], linestyle=style[1], linewidth=1)
            axis.annotate(
                f"{name} {value:.3f}",
                (0, value),
                xycoords=("axes fraction", "data"),
                xytext=(4, 3 if name == "bayes_planner" else -10),
                textcoords="offset points",
                fontsize=8,
                color=style[0],
            )
        axis.set_title(f"{setting} setting")
        axis.set_xlabel("training episodes")
        axis.grid(alpha=0.3)
        axis.legend(loc="lower right", fontsize=8)
    axes[0].set_ylabel("validation accuracy (greedy)")
    figure.suptitle(
        "Agent-state extension: mean over training seeds, shaded 95% t-interval; "
        "reference lines scored on the same validation episodes"
    )
    figure.tight_layout()
    figure.savefig(path.with_suffix(".png"), dpi=160)
    figure.savefig(path.with_suffix(".pdf"))


def provenance(root):
    def run(*args):
        try:
            return subprocess.run(
                args, cwd=root, capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    import gymnasium
    import matplotlib

    return {
        "git_commit": run("git", "rev-parse", "HEAD"),
        "git_dirty": bool(run("git", "status", "--porcelain")),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "gymnasium": gymnasium.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": platform.platform(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="new directory for raw per-episode records")
    parser.add_argument("--evidence", required=True, help="new directory for compact report files")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument(
        "--smoke", action="store_true", help="tiny budget software check (not results)"
    )
    parser.add_argument(
        "--replot", action="store_true", help="only redraw the figure from an existing --evidence"
    )
    args = parser.parse_args()
    if not args.replot and not args.output:
        parser.error("--output is required unless --replot")
    if args.smoke and os.environ.get("AGENT_STATE_SMOKE") != "1":
        os.environ["AGENT_STATE_SMOKE"] = "1"
        os.execv(sys.executable, [sys.executable] + sys.argv)
    root = Path(__file__).resolve().parents[1]
    if args.replot:
        evidence = Path(args.evidence)
        summary = json.loads((evidence / "summary.json").read_text())
        summary.setdefault("validation_references", {})
        for setting in ("fixed", "context"):
            summary["validation_references"][setting] = validation_references(setting)
        (evidence / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        plot(summary, evidence / "agent_state_results")
        print(json.dumps(summary["validation_references"], indent=2))
        return
    source = provenance(root)
    output, evidence = Path(args.output), Path(args.evidence)
    output.mkdir(parents=True, exist_ok=False)
    evidence.mkdir(parents=True, exist_ok=False)
    started = time.time()
    check_disjoint()
    held = {setting: held_out(setting) for setting in ("fixed", "context")}
    (evidence / "held_out_seeds.json").write_text(json.dumps(held) + "\n")
    (evidence / "provenance.json").write_text(json.dumps(source, indent=2) + "\n")
    jobs = [
        (setting, method, run_index)
        for setting, methods in METHODS.items()
        for method in methods
        for run_index in range(RUNS)
    ]
    rows = []
    with Pool(args.workers) as pool:
        pending = [pool.apply_async(baseline_rows, (s,)) for s in ("fixed", "context")]
        for record in pool.imap_unordered(learner_job, jobs):
            rows.append(record)
            print(
                record["setting"],
                record["method"],
                record["run_index"],
                round(float(np.mean(record["test_accuracy"])), 4),
                record["seconds"],
                flush=True,
            )
        for result in pending:
            rows.extend(result.get())
    with gzip.open(output / "records.jsonl.gz", "wt") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    summary = summarize(rows)
    summary["validation_references"] = {s: validation_references(s) for s in ("fixed", "context")}
    summary["protocol"] = {
        "master_seed": MASTER_SEED,
        "seed_recipe": "random.Random(f'{master}-{setting}-run-{i}') for agent/training seeds; "
        "random.Random(f'{master}-{setting}-held-out') for validation then test",
        "training_episodes": EPISODES,
        "runs": RUNS,
        "test_episodes": TEST_EPISODES,
        "validation_episodes": VALIDATION_EPISODES,
        "curve_interval": CURVE_INTERVAL,
        "methods": METHODS,
        "elapsed_seconds": round(time.time() - started, 1),
        "data_kind": "software_test" if os.environ.get("AGENT_STATE_SMOKE") == "1" else "project",
    }
    (evidence / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_table(summary, evidence / "results_table.md")
    plot(summary, evidence / "agent_state_results")
    print((evidence / "results_table.md").read_text())


if __name__ == "__main__":
    main()
