"""Regenerate committed results without retuning or overwriting selected configs.

Run from the repository root with the installed project Python. Independent
jobs execute in separate processes; each keeps its own raw records and log.
"""

import argparse
import json
import math
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from importlib import metadata
from pathlib import Path

from bounded_memory.storage import write_json


def run_job(kind, setting, method, output):
    from importlib import reload

    from bounded_memory import study

    study = reload(study)  # Worker processes can be reused after a method-specific grid.
    name = "-".join(item for item in (kind, setting, method) if item)
    root = Path(output)
    started = time.perf_counter()
    log = root / "logs" / (name + ".log")
    with log.open("w", buffering=1) as handle, redirect_stdout(handle), redirect_stderr(handle):
        try:
            if kind == "final":
                study.final(setting, root / ("final-" + setting))
            elif kind == "tune":
                study.METHODS = {method: study.METHODS[method]}
                study.tune(setting, root / ("tune-" + setting) / method, write_selected=False)
            elif kind == "boundary":
                study.boundary(setting, root / ("boundary-" + setting))
            elif kind == "budget":
                study.budget(setting, root / ("budget-" + setting))
            return {"job": name, "status": "completed", "seconds": time.perf_counter() - started}
        except Exception as error:
            traceback.print_exc()
            return {
                "job": name,
                "status": "failed",
                "error": str(error),
                "seconds": time.perf_counter() - started,
            }


def compare_selected(actual, expected):
    fields = ("alpha", "epsilon_decay_fraction", "epsilon_decay", "mean_final_validation_accuracy")
    for field in fields:
        if not math.isclose(actual[field], expected[field], rel_tol=0, abs_tol=1e-12):
            return False
    if len(actual["per_run_validation_accuracy"]) != len(expected["per_run_validation_accuracy"]):
        return False
    return all(
        math.isclose(a, b, rel_tol=0, abs_tol=1e-12)
        for a, b in zip(
            actual["per_run_validation_accuracy"], expected["per_run_validation_accuracy"]
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/reproduction-001"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/reproduction-001"))
    parser.add_argument("--evidence", type=Path, default=Path("results/reproduction-001"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error("Choose one to four worker processes")
    from bounded_memory import study

    for path in (args.output, args.artifacts, args.evidence):
        if path.exists():
            parser.error(f"Refusing to overwrite {path}")
    args.output.mkdir(parents=True)
    (args.output / "logs").mkdir()
    args.evidence.mkdir(parents=True)
    original_configs = {
        setting: (study.ROOT / "configs/selected" / (setting + ".json")).read_bytes()
        for setting in study.SETTINGS
    }
    packages = sorted(
        (distribution.metadata["Name"], distribution.version)
        for distribution in metadata.distributions()
    )
    (args.evidence / "requirements-exact.txt").write_text(
        "".join(
            f"{name}=={version}\n"
            for name, version in packages
            if name.lower() != "bounded-memory-rl"
        )
    )
    write_json(
        args.evidence / "runtime.json",
        {
            "python": sys.version,
            "executable": sys.executable,
            "workers": args.workers,
            "data_kind": "project",
        },
    )
    # Long checks start early so tuning jobs can fill otherwise idle workers.
    jobs = [
        (kind, setting, "")
        for kind in ("final", "budget", "boundary")
        for setting in study.SETTINGS
    ]
    jobs += [("tune", setting, method) for setting in study.SETTINGS for method in study.METHODS]
    completed = []
    write_json(
        args.output / "reproduction-status.json",
        {"status": "running", "jobs": completed, "total_jobs": len(jobs)},
    )
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_job, *job, str(args.output.resolve())) for job in jobs]
        for future in as_completed(futures):
            result = future.result()
            completed.append(result)
            write_json(
                args.output / "reproduction-status.json",
                {"status": "running", "jobs": completed, "total_jobs": len(jobs)},
            )
            print(json.dumps(result), flush=True)
    if any(job["status"] != "completed" for job in completed):
        write_json(
            args.output / "reproduction-status.json", {"status": "failed", "jobs": completed}
        )
        raise RuntimeError("A reproduction job failed; inspect its log")
    checks = {}
    for setting in study.SETTINGS:
        trials = []
        selected = {}
        for method in study.METHODS:
            directory = args.output / ("tune-" + setting) / method
            trials.extend(
                json.loads(line) for line in (directory / "trials.jsonl").read_text().splitlines()
            )
            summary = json.loads((directory / "selected.json").read_text())
            selected[method] = summary["selected"][method]
        (args.evidence / ("tuning-trials-" + setting + ".jsonl")).write_text(
            "".join(json.dumps(record, sort_keys=True) + "\n" for record in trials)
        )
        write_json(args.evidence / ("selected-reproduced-" + setting + ".json"), selected)
        expected = json.loads(original_configs[setting])["selected"]
        checks[setting] = {
            method: compare_selected(selected[method], expected[method]) for method in study.METHODS
        }
        assert (
            study.ROOT / "configs/selected" / (setting + ".json")
        ).read_bytes() == original_configs[setting]
        for kind in ("boundary", "budget"):
            shutil.copy2(
                args.output / (kind + "-" + setting) / (kind + "_check.jsonl"),
                args.evidence / (kind + "-" + setting + ".jsonl"),
            )
    summary = study.report(args.output, args.artifacts)
    for filename in (
        "summary.json",
        "results_table.md",
        "learning_curves.png",
        "learning_curves.pdf",
    ):
        shutil.copy2(args.artifacts / filename, args.evidence / filename)
    write_json(args.evidence / "selection-verification.json", checks)
    write_json(
        args.output / "reproduction-status.json",
        {"status": "completed", "jobs": completed, "selection_matches": checks},
    )
    print(
        json.dumps(
            {
                "status": "completed",
                "evidence": str(args.evidence),
                "selection_matches": checks,
                "settings": list(summary["settings"]),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
