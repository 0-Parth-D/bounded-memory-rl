"""Audit a full agent-state rerun against its raw records and frozen reference.

Does not tune, train, rewrite scientific results, or ignore numerical differences.
Only machine-dependent timing fields are excluded from the reference comparison.
"""

import argparse
import gzip
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from bounded_memory.statistics import t_interval
from bounded_memory.storage import write_json

TIMING = {"elapsed_seconds", "seconds_per_run"}


def compare(expected, actual, path="summary"):
    errors = []
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(expected) != set(actual):
            return [f"{path}: different keys or types"]
        for key in expected:
            if key not in TIMING:
                errors.extend(compare(expected[key], actual[key], f"{path}.{key}"))
    elif isinstance(expected, list):
        if not isinstance(actual, (list, tuple)) or len(expected) != len(actual):
            return [f"{path}: different lengths or types"]
        for index, (left, right) in enumerate(zip(expected, actual)):
            errors.extend(compare(left, right, f"{path}[{index}]"))
    elif isinstance(expected, int) and not isinstance(expected, bool):
        # Large RNG seeds must never pass through floating-point comparison.
        if type(actual) is not int or expected != actual:
            errors.append(f"{path}: {expected!r} != {actual!r}")
    elif isinstance(expected, float):
        if not isinstance(actual, (int, float)) or not math.isclose(
            expected, actual, rel_tol=0, abs_tol=1e-12
        ):
            errors.append(f"{path}: {expected!r} != {actual!r}")
    elif expected != actual:
        errors.append(f"{path}: {expected!r} != {actual!r}")
    return errors


def audit(reference, reproduction, records):
    expected = json.loads((reference / "summary.json").read_text())
    actual = json.loads((reproduction / "summary.json").read_text())
    protocol = actual["protocol"]
    if protocol["data_kind"] != "project":
        raise ValueError("A software smoke run cannot verify scientific reproduction")
    errors = compare(expected, actual)
    with gzip.open(records, "rt") as handle:
        rows = [json.loads(line) for line in handle]
    groups = defaultdict(list)
    for row in rows:
        groups[row["setting"], row["method"]].append(row)
    expected_groups = {
        (setting, method)
        for setting in ("fixed", "context")
        for method, entry in actual[setting].items()
        if isinstance(entry, dict) and "test_accuracy_per_run" in entry
    }
    if set(groups) != expected_groups:
        errors.append("raw records: unexpected or missing method groups")
    checked_arrays = 0
    for (setting, method), group in groups.items():
        group.sort(key=lambda row: row["run_index"])
        entry = actual[setting][method]
        if [row["run_index"] for row in group] != list(range(entry["runs"])):
            errors.append(f"{setting}.{method}: missing or duplicate run indices")
        means = defaultdict(list)
        for row in group:
            arrays = [
                np.asarray(row[f"test_{metric}"]) for metric in ("accuracy", "missing", "stale")
            ]
            for array in arrays:
                if array.shape != (protocol["test_episodes"],) or not np.all(np.isfinite(array)):
                    errors.append(f"{setting}.{method}: incomplete or nonfinite test outcomes")
                elif np.any(array < 0) or np.any(array > 1):
                    errors.append(f"{setting}.{method}: test outcomes outside [0,1]")
                checked_arrays += 1
            if len({array.shape for array in arrays}) == 1 and not np.allclose(
                sum(arrays), 1, rtol=0, atol=1e-12
            ):
                errors.append(f"{setting}.{method}: correct/missing/stale do not sum to one")
            for metric, array in zip(("accuracy", "missing", "stale"), arrays):
                means[metric].append(float(array.mean()))
            if method in protocol["methods"][setting]:
                rng = random.Random(f"{protocol['master_seed']}-{setting}-run-{row['run_index']}")
                if row["agent_seed"] != rng.getrandbits(62):
                    errors.append(f"{setting}.{method}: agent seed differs from recipe")
        errors.extend(
            compare(
                entry["test_accuracy_per_run"], means["accuracy"], f"{setting}.{method}.per_run"
            )
        )
        for metric, values in means.items():
            interval = t_interval(values) if len(values) > 1 else (values[0], 0.0)
            errors.extend(
                compare(entry[f"test_{metric}"], interval, f"{setting}.{method}.{metric}")
            )
        if "validation_curve" in entry:
            points = entry["validation_curve"]["episodes"]
            if points != list(
                range(
                    protocol["curve_interval"],
                    protocol["training_episodes"] + 1,
                    protocol["curve_interval"],
                )
            ):
                errors.append(f"{setting}.{method}: unexpected validation checkpoints")
            values = np.array([[point[1] for point in row["validation_curve"]] for row in group])
            errors.extend(
                compare(
                    entry["validation_curve"]["mean"],
                    values.mean(axis=0).tolist(),
                    f"{setting}.{method}.curve.mean",
                )
            )
            errors.extend(
                compare(
                    entry["validation_curve"]["interval"],
                    [t_interval(values[:, j])[1] for j in range(len(points))],
                    f"{setting}.{method}.curve.interval",
                )
            )
    seeds = json.loads((reproduction / "held_out_seeds.json").read_text())
    errors.extend(
        compare(
            json.loads((reference / "held_out_seeds.json").read_text()), seeds, "held_out_seeds"
        )
    )
    for setting in ("fixed", "context"):
        rng = random.Random(f"{protocol['master_seed']}-{setting}-held-out")
        values = [
            rng.getrandbits(62)
            for _ in range(protocol["validation_episodes"] + protocol["test_episodes"])
        ]
        rebuilt = {
            "validation": values[: protocol["validation_episodes"]],
            "test": values[protocol["validation_episodes"] :],
        }
        errors.extend(compare(seeds[setting], rebuilt, f"{setting}.seed_recipe"))
        for name, interval in actual[setting]["paired_test_accuracy_differences"].items():
            left, right = name.split(" - ")
            difference = np.array(actual[setting][left]["test_accuracy_per_run"]) - np.array(
                actual[setting][right]["test_accuracy_per_run"]
            )
            errors.extend(compare(interval, t_interval(difference), f"{setting}.{name}"))
    return {
        "status": "passed" if not errors else "failed",
        "numerical_tolerance": 1e-12,
        "excluded_fields": sorted(TIMING),
        "raw_record_count": len(rows),
        "method_groups": len(groups),
        "test_outcome_arrays_checked": checked_arrays,
        "raw_records_sha256": hashlib.sha256(records.read_bytes()).hexdigest(),
        "reference_summary_sha256": hashlib.sha256(
            (reference / "summary.json").read_bytes()
        ).hexdigest(),
        "reproduced_summary_sha256": hashlib.sha256(
            (reproduction / "summary.json").read_bytes()
        ).hexdigest(),
        "differences": errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("results/agent-state-extension-001"))
    parser.add_argument("--reproduction", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.reference, args.reproduction, args.records)
    write_json(args.output, result)
    print(json.dumps(result, indent=2))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
