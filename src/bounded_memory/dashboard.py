"""Local, read-only results dashboard and publication figure exports.

Run ``bounded-memory-dashboard`` from the repository root. No JavaScript build,
external assets, network services, or model training are required.
"""

import argparse
import csv
import hashlib
import io
import json
import tempfile
import threading
import zipfile
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np

from bounded_memory.baselines import FIFO, RandomReplacement, SeenCount, UpdateAwareRecency
from bounded_memory.ceiling import BayesOptimalPolicy, BayesPlanner
from bounded_memory.config import EnvironmentConfig
from bounded_memory.credit import redistribute_credit, redistribute_credit_with_loss
from bounded_memory.dashboard_data import LABELS, STUDIES, load_study, paired_difference
from bounded_memory.marginal_credit import redistribute_marginal_credit
from bounded_memory.rollout import run_policy_episode
from bounded_memory.stream import generate_episode

PLOT_LOCK = threading.Lock()
COLORS = ("#087f7b", "#42649a", "#bc7042", "#7e668f")


@lru_cache(maxsize=2)
def _planner(setting):
    return BayesPlanner(EnvironmentConfig(setting=setting))


def episode_replay(setting, seed, policy):
    if setting not in ("fixed", "context") or not 0 <= seed < 2**63:
        raise ValueError("Choose a valid setting and a nonnegative 63-bit seed")
    config = EnvironmentConfig(setting=setting)
    if policy == "planner":
        actor = BayesOptimalPolicy(config)
        actor.planner = _planner(setting)
    elif policy == "seen_count" and setting == "context":
        actor = SeenCount()
    elif policy == "fifo":
        actor = FIFO()
    elif policy == "recency":
        actor = UpdateAwareRecency()
    elif policy == "random":
        actor = RandomReplacement(np.random.default_rng(seed))
    else:
        raise ValueError("Unknown or unavailable replay policy")
    from bounded_memory.environment import make_environment

    environment = make_environment(config)
    try:
        trace = run_policy_episode(environment, actor, seed=seed)
    finally:
        environment.close()
    episode = generate_episode(config, seed=seed)
    rewards = {
        "terminal": trace.transitions,
        "write": redistribute_credit(trace),
        "loss": redistribute_credit_with_loss(trace),
        "marginal": redistribute_marginal_credit(trace),
    }
    return {
        "seed": seed,
        "setting": setting,
        "policy": policy,
        "kind": "planner_or_baseline_demonstration",
        "notice": "This is a planner/baseline replay, not a saved Monte Carlo policy. Quiz and credit are inspected post hoc; the policy receives only observations.",
        "steps": [
            {
                "incoming": [fact.key, fact.version],
                "event": event,
                "before": list(row.observation[2:6]),
                "after": list(row.next_observation[2:6]),
                "action": row.action,
                "rewards": {name: rows[i].reward for name, rows in rewards.items()},
            }
            for i, (row, fact, event) in enumerate(
                zip(trace.transitions, episode.facts, episode.event_types)
            )
        ],
        "quiz": [
            {"key": key, "outcome": outcome}
            for key, outcome in zip(trace.quiz_keys, trace.question_outcomes)
        ],
        "accuracy": trace.transitions[-1].reward,
    }


def figure_bytes(data, setting, kind, extension):
    if setting not in ("fixed", "context") or kind not in ("accuracy", "learning", "paired"):
        raise ValueError("Unknown setting or figure")
    if extension not in ("pdf", "png", "svg"):
        raise ValueError("Choose PDF, PNG, or SVG")
    with PLOT_LOCK:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        content = data["settings"][setting]
        methods = content["methods"]
        with plt.rc_context(
            {
                "font.size": 10,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "pdf.fonttype": 42,
                "svg.fonttype": "none",
            }
        ):
            figure, axis = plt.subplots(figsize=(7.2, 4.6), layout="constrained")
            if kind == "accuracy":
                for index, row in enumerate(methods):
                    axis.errorbar(
                        100 * row["accuracy"][0],
                        index,
                        xerr=100 * row["accuracy"][1],
                        fmt="o",
                        capsize=3,
                        color=COLORS[0] if row["id"] == content["primary"] else "#526174",
                    )
                axis.set_yticks(range(len(methods)), [row["label"] for row in methods])
                axis.invert_yaxis()
                axis.set_xlabel("Test quiz accuracy (%) · mean and 95% seed interval")
                axis.set_ylabel("Method")
                axis.set_xlim(
                    max(0, min(100 * (r["accuracy"][0] - r["accuracy"][1]) for r in methods) - 3),
                    min(100, max(100 * (r["accuracy"][0] + r["accuracy"][1]) for r in methods) + 3),
                )
            elif kind == "learning":
                learners = [r for r in methods if r["curve"]]
                for index, row in enumerate(learners):
                    curve = row["curve"]
                    x = np.asarray(curve["episodes"])
                    y, half = np.asarray(curve["mean"]) * 100, np.asarray(curve["interval"]) * 100
                    color = COLORS[index % len(COLORS)]
                    axis.plot(x, y, label=row["label"], color=color)
                    axis.fill_between(x, y - half, y + half, color=color, alpha=0.12)
                for method, value in content["validation_references"].items():
                    if method in (content["baseline"], "bayes_planner"):
                        axis.axhline(
                            value * 100,
                            color="#657080",
                            linestyle="--",
                            linewidth=1,
                            label=LABELS[method] + " (validation)",
                        )
                axis.set_xlabel("Training episodes")
                axis.set_ylabel("Validation quiz accuracy (%)")
                axis.set_ylim(0, 100)
                axis.legend(fontsize=8, loc="lower right")
                axis.ticklabel_format(style="plain", axis="x")
            else:
                references = [
                    row
                    for row in methods
                    if row["id"] != content["primary"]
                    and (row["learner"] or row["id"] in (content["baseline"], "bayes_planner"))
                ]
                deltas = [
                    paired_difference(data, setting, content["primary"], row["id"])
                    for row in references
                ]
                for index, delta in enumerate(deltas):
                    axis.errorbar(
                        100 * delta["mean"],
                        index,
                        xerr=100 * delta["interval"],
                        fmt="o",
                        capsize=3,
                        color=COLORS[0],
                    )
                axis.axvline(0, color="#657080", linewidth=1, linestyle="--")
                axis.set_yticks(
                    range(len(references)), ["vs " + row["label"] for row in references]
                )
                axis.invert_yaxis()
                axis.set_xlabel(
                    "Paired test-accuracy difference (percentage points)\nMean and 95% seed interval; exploratory, unadjusted comparisons"
                )
                axis.set_ylabel(LABELS[content["primary"]])
            axis.grid(axis="x" if kind != "learning" else "both", alpha=0.18)
            axis.set_title(
                f"{data['title']} · {setting} setting\n{data['budget']:,} training episodes · {data['test_episodes']:,} test episodes",
                fontsize=11,
            )
            output = io.BytesIO()
            figure.savefig(output, format=extension, dpi=300)
            plt.close(figure)
        return output.getvalue()


def results_csv(data, setting):
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "study",
            "setting",
            "method",
            "mean_accuracy_fraction",
            "ci95_half_width_fraction",
            "missing_fraction",
            "stale_fraction",
            "recorded_runs",
            "training_episodes",
            "test_episodes",
        ]
    )
    for row in data["settings"][setting]["methods"]:
        writer.writerow(
            [
                data["id"],
                setting,
                row["id"],
                *row["accuracy"],
                row["missing"][0],
                row["stale"][0],
                len(row["per_seed"]),
                data["budget"],
                data["test_episodes"],
            ]
        )
    return output.getvalue().encode()


def export_report(root, output, study):
    data = load_study(root, study)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    metadata, captions, latex = [], [], []
    for setting in ("fixed", "context"):
        for kind in ("accuracy", "learning", "paired"):
            stem = f"{study}-{setting}-{kind}"
            caption = (
                f"{data['title']}, {setting} setting: {kind} comparison at {data['budget']:,} training episodes "
                f"per seed across ten independent training seeds, with {data['test_episodes']:,} matched test episodes "
                f"and {data['validation_episodes']:,} separate validation episodes. "
                "Intervals are 95% Student-t across training seeds, conditional on the held-out set. "
                "Deterministic baseline intervals do not measure population uncertainty. "
                + (
                    "Paired contrasts are exploratory and unadjusted for multiple comparisons. "
                    if kind == "paired"
                    else ""
                )
                + "Compare methods within this cohort; other studies have different seeds and budgets."
            )
            for extension in ("pdf", "svg", "png"):
                name = stem + "." + extension
                blob = figure_bytes(data, setting, kind, extension)
                (output / name).write_bytes(blob)
                metadata.append(
                    {
                        "file": name,
                        "sha256": hashlib.sha256(blob).hexdigest(),
                        "source": data["source"],
                        "caption": caption,
                    }
                )
            captions.append(f"## {stem}\n\n{caption}\n")
            escaped = caption.replace("%", r"\%").replace("_", r"\_")
            latex.append(
                "\\begin{figure}[t]\n\\centering\n\\includegraphics[width=\\linewidth]{"
                + stem
                + ".pdf}\n\\caption{"
                + escaped
                + "}\n\\label{fig:"
                + stem
                + "}\n\\end{figure}\n"
            )
    (output / "captions.md").write_text("# Figure captions\n\n" + "\n".join(captions))
    (output / "figures.tex").write_text(
        "% Requires \\usepackage{graphicx}; copy figures beside this file.\n" + "\n".join(latex)
    )
    source_hash = hashlib.sha256((Path(root) / data["source"]).read_bytes()).hexdigest()
    (output / "manifest.json").write_text(
        json.dumps({"study": study, "source_sha256": source_hash, "figures": metadata}, indent=2)
        + "\n"
    )
    return output


def report_bundle_bytes(root, study):
    """Build a portable figure bundle in temporary storage, leaving evidence untouched."""
    with tempfile.TemporaryDirectory() as temporary:
        directory = export_report(root, Path(temporary) / "figures", study)
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as bundle:
            for path in sorted(directory.iterdir()):
                bundle.write(path, f"{study}-report-figures/{path.name}")
        return output.getvalue()


def make_server(root, port=8765):
    root = Path(root).resolve()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                url = urlsplit(self.path)
                query = parse_qs(url.query)
                arg = lambda name, default: query.get(name, [default])[0]
                study, setting = arg("study", "agent-state"), arg("setting", "context")
                if url.path in ("/", "/app.js", "/style.css"):
                    name = {"/": "index.html", "/app.js": "app.js", "/style.css": "style.css"}[
                        url.path
                    ]
                    blob = files("bounded_memory").joinpath("web", name).read_bytes()
                    mime = {
                        "index.html": "text/html; charset=utf-8",
                        "app.js": "text/javascript",
                        "style.css": "text/css",
                    }[name]
                elif url.path == "/api/study":
                    blob, mime = (
                        json.dumps(load_study(root, study), allow_nan=False).encode(),
                        "application/json",
                    )
                elif url.path == "/api/paired":
                    blob = json.dumps(
                        paired_difference(
                            load_study(root, study),
                            setting,
                            arg("left", "mc_agent_state"),
                            arg("right", "seen_count"),
                        ),
                        allow_nan=False,
                    ).encode()
                    mime = "application/json"
                elif url.path == "/api/episode":
                    blob = json.dumps(
                        episode_replay(setting, int(arg("seed", "42")), arg("policy", "planner")),
                        allow_nan=False,
                    ).encode()
                    mime = "application/json"
                elif url.path == "/api/export":
                    extension, kind = arg("format", "pdf"), arg("figure", "accuracy")
                    blob = figure_bytes(load_study(root, study), setting, kind, extension)
                    mime = {"pdf": "application/pdf", "svg": "image/svg+xml", "png": "image/png"}[
                        extension
                    ]
                    return self.respond(blob, mime, f"{study}-{setting}-{kind}.{extension}")
                elif url.path == "/api/report.zip":
                    blob = report_bundle_bytes(root, study)
                    return self.respond(blob, "application/zip", f"{study}-report-figures.zip")
                elif url.path == "/api/table.csv":
                    if setting not in ("fixed", "context"):
                        raise ValueError("Unknown setting")
                    return self.respond(
                        results_csv(load_study(root, study), setting),
                        "text/csv",
                        f"{study}-{setting}.csv",
                    )
                else:
                    return self.respond(b"Not found", "text/plain", status=404)
                self.respond(blob, mime)
            except (ValueError, KeyError) as error:
                self.respond(
                    json.dumps({"error": str(error)}).encode(), "application/json", status=400
                )
            except FileNotFoundError:
                self.respond(
                    b'{"error":"Saved evidence or a packaged web asset is missing. Run from the repository root or use --project-root."}',
                    "application/json",
                    status=404,
                )

        def respond(self, blob, mime, filename=None, status=200):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(blob)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(blob)

        def log_message(self, format, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--export-report",
        type=Path,
        help="Export report figures and captions without starting a server",
    )
    parser.add_argument("--study", choices=tuple(STUDIES), default="agent-state")
    args = parser.parse_args()
    if args.export_report:
        print(export_report(args.project_root, args.export_report, args.study))
        return
    load_study(args.project_root, args.study)
    server = make_server(args.project_root, args.port)
    print(f"Results dashboard: http://127.0.0.1:{server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
