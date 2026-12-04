"""Read-only adapters for the three preserved experiment cohorts."""

import json
from pathlib import Path

import numpy as np

from bounded_memory.statistics import t_interval

LABELS = {
    "terminal": "Terminal Q-learning",
    "hindsight": "Write credit",
    "hindsight_loss": "Loss-debit Q-learning",
    "loss_debit": "Loss-debit Q-learning",
    "marginal_selected": "Marginal-credit Q-learning",
    "mc_agent_state": "MC + symmetric state",
    "mc_public": "Monte Carlo (public state)",
    "td_marginal_public": "Marginal-credit TD",
    "bayes_planner": "Bayes planner",
    "priority": "Estimated priority",
    "seen_count": "Seen-count rule",
    "fifo": "FIFO",
    "random": "Random replacement",
    "recency": "Update-aware recency",
}
STUDIES = {
    "original": {
        "title": "Original credit study",
        "directory": "reproduction-001",
        "budget": 30000,
        "test_episodes": 2000,
        "validation_episodes": 500,
        "primary": "hindsight_loss",
    },
    "marginal": {
        "title": "Marginal-credit extension",
        "directory": "learning-extension-001",
        "budget": 30000,
        "test_episodes": 4000,
        "validation_episodes": 1000,
        "primary": "marginal_selected",
    },
    "agent-state": {
        "title": "Agent-state extension",
        "directory": "agent-state-reproduction-001",
        "budget": 500000,
        "test_episodes": 5000,
        "validation_episodes": 1000,
        "primary": "mc_agent_state",
    },
}
LEARNERS = {
    "terminal",
    "hindsight",
    "hindsight_loss",
    "loss_debit",
    "marginal_selected",
    "mc_agent_state",
    "mc_public",
    "td_marginal_public",
}


def _read(path):
    return json.loads(Path(path).read_text())


def _curve(points, values):
    values = np.asarray(values, dtype=float)
    return {
        "episodes": list(points),
        "mean": values.mean(axis=0).tolist(),
        "interval": [t_interval(values[:, j])[1] for j in range(len(points))],
    }


def load_study(root, study):
    """Normalize saved summaries without mixing training budgets or test cohorts."""
    if study not in STUDIES:
        raise ValueError("Unknown study")
    root = Path(root)
    meta = dict(STUDIES[study])
    directory = root / "results" / meta.pop("directory")
    if study == "agent-state" and not (directory / "summary.json").exists():
        directory = root / "results/agent-state-extension-001"
    summary = _read(directory / "summary.json")
    old_curves = _read(directory / "validation-curves.json") if study == "original" else None
    settings = {}
    for setting in ("fixed", "context"):
        saved = summary[setting] if study == "agent-state" else summary["settings"][setting]
        methods = saved["methods"] if study == "marginal" else saved
        rows, references = [], {}
        for method, entry in methods.items():
            if not isinstance(entry, dict) or "test_accuracy" not in entry:
                continue
            curve = entry.get("validation_curve")
            if study == "original" and method in old_curves["settings"][setting]:
                recorded = old_curves["settings"][setting][method]
                curve = _curve(recorded["training_episodes"], recorded["accuracy_per_seed"])
            if study == "marginal" and "validation_accuracy_per_seed" in entry:
                curve = _curve(entry["training_episodes"], entry["validation_accuracy_per_seed"])
            missing = entry.get(
                "test_missing", entry.get("test_missing_rate", entry.get("missing_rate"))
            )
            stale = entry.get("test_stale", entry.get("test_stale_rate", entry.get("stale_rate")))
            rows.append(
                {
                    "id": method,
                    "label": LABELS[method],
                    "learner": method in LEARNERS,
                    "accuracy": entry["test_accuracy"],
                    "per_seed": entry["test_accuracy_per_run"],
                    "missing": missing,
                    "stale": stale,
                    "curve": curve,
                }
            )
            if "validation_accuracy" in entry and method not in LEARNERS:
                references[method] = entry["validation_accuracy"][0]
        if study == "agent-state":
            references = summary.get("validation_references", {}).get(setting, {})
        rows.sort(key=lambda row: -row["accuracy"][0])
        primary = "mc_public" if study == "agent-state" and setting == "fixed" else meta["primary"]
        settings[setting] = {
            "methods": rows,
            "primary": primary,
            "baseline": "priority" if setting == "fixed" else "seen_count",
            "validation_references": references,
            "exact_optimum": saved.get("exact_optimum"),
        }
    verification = directory / "verification.json"
    return {
        "id": study,
        **meta,
        "source": str((directory / "summary.json").relative_to(root)),
        "verified_reproduction": verification.exists()
        and _read(verification).get("status") == "passed",
        "settings": settings,
        "uncertainty": "95% Student-t intervals across training seeds, conditional on shared held-out episodes. Zero baseline intervals do not imply zero population sampling uncertainty.",
        "cohort_note": "Compare methods within this study. Test seeds, selection procedures, and budgets differ across studies.",
    }


def paired_difference(data, setting, left, right):
    if setting not in ("fixed", "context"):
        raise ValueError("Unknown setting")
    methods = {row["id"]: row for row in data["settings"][setting]["methods"]}
    if left not in methods or right not in methods or left == right:
        raise ValueError("Choose two distinct methods in this cohort")
    if not methods[left]["learner"]:
        raise ValueError("The left method must be a learner with independent training seeds")
    a = np.asarray(methods[left]["per_seed"], dtype=float)
    b = np.asarray(methods[right]["per_seed"], dtype=float)
    if len(a) < 2 or len(b) not in (1, len(a)):
        raise ValueError("Methods do not have matched training runs")
    delta = a - b
    mean, interval = t_interval(delta)
    return {
        "left": left,
        "right": right,
        "mean": mean,
        "interval": interval,
        "per_seed": delta.tolist(),
        "runs": len(a),
        "note": "Paired across training seeds on the same held-out episodes. Exploratory comparison; no multiple-comparison correction.",
    }
