"""Render report figures from compact, verified per-seed validation curves."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bounded_memory.statistics import t_interval


def extract_curves(runs):
    curves = {
        "format_version": 1,
        "metric": "original held-out validation quiz accuracy",
        "data_kind": "project",
        "training_runs": 10,
        "episodes_per_validation": 500,
        "settings": {},
    }
    for setting in ("fixed", "context"):
        curves["settings"][setting] = {}
        for method in ("terminal", "hindsight", "hindsight_loss"):
            directory = runs / ("final-" + setting) / method
            if json.loads((directory / "status.json").read_text())["status"] != "completed":
                raise ValueError("Cannot plot an incomplete final run")
            sums, counts = defaultdict(float), defaultdict(int)
            with (directory / "metrics.jsonl").open() as file:
                for line in file:
                    row = json.loads(line)
                    if row["split"] == "validation":
                        key = row["run_index"], row["training_episode"]
                        sums[key] += row["accuracy"]
                        counts[key] += 1
            points = sorted({point for _, point in sums})
            if (
                len(points) != 16
                or len(counts) != 160
                or any(count != 500 for count in counts.values())
            ):
                raise ValueError("Expected complete 30k-budget, ten-seed validation records")
            curves["settings"][setting][method] = {
                "training_episodes": points,
                "accuracy_per_seed": [
                    [sums[(i, point)] / counts[(i, point)] for point in points] for i in range(10)
                ],
            }
    return curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("results/reproduction-001"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/reproduction-001"))
    parser.add_argument(
        "--runs", type=Path, help="optionally rebuild compact curves from complete raw runs"
    )
    args = parser.parse_args()
    if args.runs:
        curves = extract_curves(args.runs)
        (args.evidence / "validation-curves.json").write_text(json.dumps(curves, indent=2) + "\n")
    else:
        curves = json.loads((args.evidence / "validation-curves.json").read_text())
    summary = json.loads((args.evidence / "summary.json").read_text())["settings"]
    if curves["data_kind"] != "project" or curves["training_runs"] != 10:
        raise ValueError("Expected the verified ten-seed project validation curves")
    labels = {
        "terminal": "Terminal reward",
        "hindsight": "Write credit",
        "hindsight_loss": "Write credit + loss debit",
    }
    colors = {"terminal": "#0072B2", "hindsight": "#D55E00", "hindsight_loss": "#009E73"}
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for axis, setting in zip(axes, ("fixed", "context")):
        for method, label in labels.items():
            values = curves["settings"][setting][method]
            points = np.asarray(values["training_episodes"])
            matrix = np.asarray(values["accuracy_per_seed"])
            if matrix.shape != (10, len(points)) or not np.isfinite(matrix).all():
                raise ValueError("Incomplete validation curve matrix")
            mean = matrix.mean(axis=0)
            half = np.array([t_interval(matrix[:, i])[1] for i in range(len(points))])
            axis.plot(points, mean, color=colors[method], label=label, linewidth=1.8)
            axis.fill_between(points, mean - half, mean + half, color=colors[method], alpha=0.15)
        for name, style in (
            ("random", ":"),
            ("fifo", ":"),
            ("recency", ":"),
            ("priority", "--"),
            ("seen_count", "-."),
        ):
            if name not in summary[setting]:
                continue
            value = summary[setting][name]["validation_accuracy"][0]
            axis.axhline(value, color="0.5", linestyle=style, linewidth=1)
            if name in ("priority", "seen_count"):
                axis.annotate(
                    name.replace("_", "-"),
                    (33000, value),
                    xytext=(0, -2),
                    textcoords="offset points",
                    ha="right",
                    va="top",
                    fontsize=8,
                    color="0.35",
                )
        naive = np.mean(
            [
                summary[setting][name]["validation_accuracy"][0]
                for name in ("random", "fifo", "recency")
            ]
        )
        axis.annotate(
            "Random / FIFO / recency",
            (33000, naive),
            xytext=(0, 7),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=8,
            color="0.35",
        )
        reference = 0.9 if setting == "fixed" else 0.8
        reference_label = (
            "Retention bound: 0.9" if setting == "fixed" else "Known-hot-key bound: 0.8"
        )
        axis.axhline(reference, color="0.15", linewidth=0.8)
        axis.annotate(
            reference_label, (0, reference), xytext=(3, 3), textcoords="offset points", fontsize=8
        )
        axis.set(
            title=setting.capitalize() + " setting",
            xlabel="Training episodes",
            xlim=(0, 33600),
            ylim=(-0.02, 0.95),
        )
        axis.grid(alpha=0.22)
    axes[0].set_ylabel("Held-out validation quiz accuracy (greedy)")
    axes[0].legend(loc="lower right", fontsize=8, frameon=False)
    figure.suptitle("Bounded-memory learning curves", fontsize=14)
    figure.text(
        0.5,
        0.905,
        "Shaded bands: 95% Student-t intervals across 10 training seeds; gray lines: baselines",
        ha="center",
        fontsize=9,
    )
    figure.text(
        0.5,
        0.02,
        "Source: regenerated final runs; 500 matched validation episodes per seed and checkpoint.",
        ha="center",
        fontsize=8,
        color="0.3",
    )
    figure.subplots_adjust(left=0.075, right=0.985, top=0.80, bottom=0.16, wspace=0.12)
    args.output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        figure.savefig(args.output / ("learning_curves_report." + extension), dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
