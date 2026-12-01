"""Run preparation, provenance snapshots, and append-only structured records."""

import hashlib
import json
import math
import platform
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Mapping, Optional, Union

from bounded_memory.experiments import ExperimentConfig, SeedManifest, make_seed_manifest
from bounded_memory.stream import GENERATOR_VERSION
from bounded_memory.training import EpisodeMetrics


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _git(root: Path, *args: str) -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=True, timeout=5
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def provenance(project_root: Union[str, Path]) -> dict:
    root = Path(project_root).resolve()
    versions = {}
    for package in ("bounded-memory-rl", "numpy", "gymnasium", "matplotlib", "pytest"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    paths = {root / "pyproject.toml"}
    for pattern in (
        "src/**/*.py",
        "tests/**/*.py",
        "tests/fixtures/*.json",
        "configs/*.json",
        ".github/workflows/*.yml",
    ):
        paths.update(root.glob(pattern))
    source_hashes = {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(paths)
        if path.is_file()
    }
    status = _git(root, "status", "--porcelain")
    return {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "dependencies": versions,
        "git_revision": _git(root, "rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "source_sha256": source_hashes,
        "generator_version": GENERATOR_VERSION,
    }


class RunLogger:
    """One new directory per run; preparation never claims a completed experiment."""

    def __init__(
        self,
        directory: Path,
        config: ExperimentConfig,
        manifest: SeedManifest,
        data_kind: str = "unspecified",
    ):
        self.directory = directory
        self.config = config
        self.manifest = manifest
        self._has_metrics = False
        self.data_kind = data_kind

    @classmethod
    def create(
        cls,
        directory: Union[str, Path],
        config: ExperimentConfig,
        *,
        project_root: Union[str, Path],
        manifest: Optional[SeedManifest] = None,
        data_kind: str = "unspecified",
    ) -> "RunLogger":
        seeds = make_seed_manifest(config) if manifest is None else manifest
        seeds.validate(config)
        snapshot = provenance(project_root)
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=False)
        (path / "config.json").write_text(_json(config.to_dict()))
        (path / "seeds.json").write_text(_json(seeds.to_dict()))
        (path / "provenance.json").write_text(_json(snapshot))
        (path / "status.json").write_text(_json({"status": "prepared", "results_available": False}))
        return cls(path, config, seeds, data_kind)

    def write_status(self, status: str, **details: Any) -> None:
        if status not in ("running", "completed", "failed", "interrupted"):
            raise ValueError("Unknown execution status")
        metrics = self.directory / "metrics.jsonl"
        record = {
            **details,
            "status": status,
            "data_kind": self.data_kind,
            "results_available": metrics.exists() and metrics.stat().st_size > 0,
        }
        temporary = self.directory / "status.json.tmp"
        temporary.write_text(_json(record))
        temporary.replace(self.directory / "status.json")

    def _append(self, filename: str, record: Mapping[str, Any]) -> None:
        encoded = json.dumps(dict(record), sort_keys=True, allow_nan=False)
        with (self.directory / filename).open("a") as output:
            output.write(encoded + "\n")

    def log_metrics(
        self,
        metrics: EpisodeMetrics,
        *,
        method: str,
        split: str,
        run_index: int,
        training_episode: int,
        epsilon: float,
        table_size: int,
        elapsed_seconds: float,
    ) -> None:
        if method not in ("terminal", "hindsight") or split not in (
            "training",
            "validation",
            "test",
        ):
            raise ValueError("Unknown learning method or data split")
        if type(run_index) is not int or not 0 <= run_index < len(self.manifest.training):
            raise ValueError("Unknown training run index")
        if (
            type(training_episode) is not int
            or not 0 <= training_episode <= self.config.training_episodes
        ):
            raise ValueError("Training episode count is outside the configured budget")
        if type(table_size) is not int or table_size < 0:
            raise ValueError("table_size must be a nonnegative integer")
        if not math.isfinite(epsilon) or not 0 <= epsilon <= 1:
            raise ValueError("Invalid epsilon")
        if not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
            raise ValueError("Invalid elapsed time")
        if split == "training":
            if (
                training_episode == 0
                or metrics.seed
                != self.manifest.training[run_index].episode_seeds[training_episode - 1]
            ):
                raise ValueError("Training metric seed does not match episode index")
        elif metrics.seed not in getattr(self.manifest, split):
            raise ValueError("Metric seed does not belong to the claimed split")
        if split == "test" and training_episode != self.config.training_episodes:
            raise ValueError("Test metrics are reserved for the final trained policy")
        rates = (metrics.accuracy, metrics.missing_rate, metrics.stale_rate)
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in rates):
            raise ValueError("Invalid outcome rates")
        if not math.isclose(sum(rates), 1, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Accuracy/missing/stale rates must sum to one")
        if (
            type(metrics.steps) is not int
            or metrics.steps != self.config.environment.stream_length
            or not math.isclose(metrics.episode_return, metrics.accuracy, rel_tol=0, abs_tol=1e-12)
        ):
            raise ValueError("Metrics must describe a complete episode with original quiz reward")
        self._append(
            "metrics.jsonl",
            {
                **asdict(metrics),
                "method": method,
                "setting": self.config.environment.setting,
                "data_kind": self.data_kind,
                "purpose": self.config.purpose,
                "split": split,
                "run_index": run_index,
                "training_seed": self.manifest.training[run_index].agent_seed,
                "training_episode": training_episode,
                "epsilon": epsilon,
                "table_size": table_size,
                "elapsed_seconds": elapsed_seconds,
            },
        )
        if not self._has_metrics:
            self.write_status("running")
            self._has_metrics = True

    def log_validation_trial(
        self, *, trial_id: str, candidate: Mapping[str, Any], mean_accuracy: float, notes: str
    ) -> None:
        """Record real tuning attempts; no test-score field is accepted."""
        if not trial_id.strip() or not notes.strip():
            raise ValueError("Trial identifier and notes are required")
        if not math.isfinite(mean_accuracy) or not 0 <= mean_accuracy <= 1:
            raise ValueError("Invalid validation accuracy")
        self._append(
            "validation_trials.jsonl",
            {
                "trial_id": trial_id,
                "candidate": dict(candidate),
                "split": "validation",
                "mean_accuracy": mean_accuracy,
                "notes": notes,
            },
        )
