"""Analyze a completed fresh-test extension without changing selected settings."""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bounded_memory.config import EnvironmentConfig
from bounded_memory.environment import make_environment
from bounded_memory.marginal_credit import redistribute_marginal_credit
from bounded_memory.q_learning import QLearningAgent
from bounded_memory.reproduction import pilot_record
from bounded_memory.statistics import t_interval
from bounded_memory.storage import write_json as dump
from bounded_memory.training import collect_episode

METHODS = ("terminal", "loss_debit", "marginal_selected")


def summarize(directory):
    if json.loads((directory / "status.json").read_text())["status"] != "completed":
        raise ValueError("Cannot report incomplete learner runs")
    sums, counts = defaultdict(lambda: np.zeros(3)), defaultdict(int)
    with (directory / "metrics.jsonl").open() as file:
        for line in file:
            row = json.loads(line)
            if row["split"] not in ("validation", "test"):
                continue
            key = row["split"], row["run_index"], row["training_episode"]
            sums[key] += (row["accuracy"], row["missing_rate"], row["stale_rate"])
            counts[key] += 1
    points = sorted({point for split, _, point in sums if split == "validation"})
    if points != list(range(0, 30001, 5000)):
        raise ValueError("Unexpected validation checkpoints")
    curves = [
        [float(sums[("validation", i, p)][0] / counts[("validation", i, p)]) for p in points]
        for i in range(10)
    ]
    for key, count in counts.items():
        if count != (4000 if key[0] == "test" else 1000):
            raise ValueError("Incomplete held-out evaluation")
    test = np.array([sums[("test", i, 30000)] / counts[("test", i, 30000)] for i in range(10)])
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    auc = trapezoid(curves, points, axis=1) / 30000
    return {
        "test_accuracy": t_interval(test[:, 0]),
        "test_accuracy_per_run": test[:, 0].tolist(),
        "missing_rate": t_interval(test[:, 1]),
        "stale_rate": t_interval(test[:, 2]),
        "validation_auc": t_interval(auc),
        "training_episodes": points,
        "validation_accuracy_per_seed": curves,
    }


def baselines(path):
    sums, counts = defaultdict(lambda: np.zeros(3)), defaultdict(int)
    with path.open() as file:
        for line in file:
            row = json.loads(line)
            key = row["method"], row["run_index"]
            sums[key] += (row["accuracy"], row["missing_rate"], row["stale_rate"])
            counts[key] += 1
    result = {}
    for method in sorted({key[0] for key in sums}):
        if any(counts[(method, i)] != 4000 for i in range(10)):
            raise ValueError("Incomplete baseline evaluation")
        matrix = np.array([sums[(method, i)] / counts[(method, i)] for i in range(10)])
        result[method] = {
            "test_accuracy": t_interval(matrix[:, 0]),
            "test_accuracy_per_run": matrix[:, 0].tolist(),
            "missing_rate": t_interval(matrix[:, 1]),
            "stale_rate": t_interval(matrix[:, 2]),
        }
    return result


def behavior_diagnostics(directory, setting, seeds):
    """Exploratory diagnostics on the first 300 held-out episodes per seed."""
    per_run = []
    for model in sorted((directory / "checkpoints").glob("*/run-*/episode-030000.json")):
        agent = QLearningAgent.load(model)
        environment = make_environment(EnvironmentConfig(setting=setting))
        counts = defaultdict(int)
        try:
            for seed in seeds[:300]:
                trace = collect_episode(environment, agent, seed=seed, explore=False)
                marginal = redistribute_marginal_credit(trace)
                for row, credit in zip(trace.transitions, marginal):
                    counts["decisions"] += 1
                    counts["negative_memory_changes"] += credit.reward < 0
                    if row.action:
                        counts["writes"] += 1
                        slot = row.action - 1
                        if row.observation[:2] == row.observation[2 + 2 * slot : 4 + 2 * slot]:
                            counts["redundant_inplace_writes"] += 1
                        elif row.observation[:2] in (row.observation[2:4], row.observation[4:6]):
                            counts["redundant_moves"] += 1
        finally:
            environment.close()
        per_run.append(
            {
                key: counts[key] / counts["decisions"]
                for key in (
                    "writes",
                    "redundant_inplace_writes",
                    "redundant_moves",
                    "negative_memory_changes",
                )
            }
        )
    if len(per_run) != 10:
        raise ValueError("Missing final models for diagnostics")
    return {
        "episodes_per_run": 300,
        "per_run": per_run,
        "rates": {key: t_interval([row[key] for row in per_run]) for key in per_run[0]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/learning-extension-001/final"))
    parser.add_argument("--output", type=Path, default=Path("results/learning-extension-001"))
    parser.add_argument(
        "--pilot-evidence", type=Path, default=Path("results/learning-extension-001")
    )
    args = parser.parse_args()
    if json.loads((args.runs / "status.json").read_text())["status"] != "completed":
        parser.error("Wait for all final confirmation jobs")
    args.output.mkdir(parents=True, exist_ok=True)
    selected = json.loads((args.runs / "selected-final.json").read_text())
    seeds = json.loads((args.runs / "seeds.json").read_text())["test"]
    summary = {
        "data_kind": "project",
        "study": "post-hoc fresh-test confirmation",
        "training_seeds": 10,
        "test_episodes": 4000,
        "master_seed": 20261204,
        "settings": {},
        "selected": selected,
    }
    figure, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    colors = {"terminal": "#0072B2", "loss_debit": "#D55E00", "marginal_selected": "#009E73"}
    labels = {
        "terminal": "Terminal reward",
        "loss_debit": "Loss debit",
        "marginal_selected": "Marginal credit (selected)",
    }
    table = [
        "| Setting | Method | Test accuracy (95% t CI) | Missing | Stale | Validation AUC |",
        "|---|---|---|---|---|---|",
    ]
    for column, setting in enumerate(("fixed", "context")):
        results = {method: summarize(args.runs / setting / method) for method in METHODS}
        for method in METHODS:
            results[method]["behavior_diagnostics"] = behavior_diagnostics(
                args.runs / setting / method, setting, seeds
            )
        results.update(baselines(args.runs / setting / "baselines.jsonl"))
        reference = "priority" if setting == "fixed" else "seen_count"
        paired = {}
        for other in ("terminal", "loss_debit", reference):
            difference = (
                np.array(results["marginal_selected"]["test_accuracy_per_run"])
                - results[other]["test_accuracy_per_run"]
            )
            paired["marginal_selected - " + other] = t_interval(difference)
        summary["settings"][setting] = {
            "methods": results,
            "paired_differences": paired,
            "reference": reference,
        }
        for method in METHODS:
            values = results[method]
            matrix = np.array(values["validation_accuracy_per_seed"])
            mean = matrix.mean(axis=0)
            half = np.array([t_interval(matrix[:, i])[1] for i in range(matrix.shape[1])])
            axis = axes[0, column]
            axis.plot(values["training_episodes"], mean, color=colors[method], label=labels[method])
            axis.fill_between(
                values["training_episodes"],
                mean - half,
                mean + half,
                color=colors[method],
                alpha=0.15,
            )
        axes[0, column].set(
            title=setting.capitalize() + " setting", xlabel="Training episodes", ylim=(0, 1)
        )
        axes[0, column].grid(alpha=0.2)
        bar_methods = (*METHODS, reference)
        means = [results[method]["test_accuracy"][0] for method in bar_methods]
        errors = [results[method]["test_accuracy"][1] for method in bar_methods]
        axes[1, column].bar(
            range(4),
            means,
            yerr=errors,
            capsize=4,
            color=[colors.get(method, "0.55") for method in bar_methods],
        )
        axes[1, column].set_xticks(
            range(4),
            [
                "Terminal",
                "Loss debit",
                "Marginal\n(selected)",
                "Priority" if setting == "fixed" else "Seen-count",
            ],
        )
        axes[1, column].set(ylim=(0, 1), xlabel="Final policy")
        axes[1, column].grid(axis="y", alpha=0.2)
        for i, value in enumerate(means):
            axes[1, column].text(
                i, value + errors[i] + 0.015, f"{value:.1%}", ha="center", fontsize=9
            )
        for method, values in results.items():
            fmt = lambda pair: f"{pair[0]:.4f} ± {pair[1]:.4f}"
            table.append(
                f"| {setting} | {method} | {fmt(values['test_accuracy'])} | {fmt(values['missing_rate'])} | {fmt(values['stale_rate'])} | "
                + (fmt(values["validation_auc"]) if "validation_auc" in values else "—")
                + " |"
            )
    axes[0, 0].set_ylabel("Validation quiz accuracy (greedy)")
    axes[1, 0].set_ylabel("Test quiz accuracy (greedy)")
    axes[0, 0].legend(loc="lower right", fontsize=8, frameon=False)
    figure.suptitle("Fresh-test confirmation: marginal memory credit", fontsize=14)
    figure.text(
        0.5,
        0.015,
        "10 training seeds; 4,000 matched test episodes; 95% Student-t intervals across seeds. Exploratory extension.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.95))
    for extension in ("png", "pdf"):
        figure.savefig(args.output / ("extension_results." + extension), dpi=180)
    plt.close(figure)
    dump(args.output / "summary.json", summary)
    (args.output / "results_table.md").write_text("\n".join(table) + "\n")
    for name in ("protocol.json", "selected-final.json", "provenance.json", "status.json"):
        shutil.copy2(args.runs / name, args.output / name)
    for phase in ("pilot", "shaping-pilot"):
        directory = args.runs.parent / phase
        for name in ("protocol.json", "results.json", "selected.json", "status.json"):
            value = pilot_record(
                args.pilot_evidence,
                phase,
                name,
                live=directory if directory.exists() else None,
            )
            dump(args.output / (phase + "-" + name), value)
    print(
        json.dumps(
            {
                setting: value["paired_differences"]
                for setting, value in summary["settings"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
