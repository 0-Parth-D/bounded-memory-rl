"""Schedule, manifest, provenance, and logging checks without a live environment."""

import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from bounded_memory.experiments import (
    ExperimentConfig,
    ExplorationSchedule,
    SeedManifest,
    make_seed_manifest,
    manifest_seed_values,
)
from bounded_memory.run_logging import RunLogger, provenance
from bounded_memory.training import EpisodeMetrics

ROOT = Path(__file__).resolve().parents[1]


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.config = ExperimentConfig.load(ROOT / "configs" / "smoke.json")

    def test_manifest_seed_values_includes_every_split_and_agent(self):
        payload = {
            "validation": [10, 11],
            "test": [12],
            "training": [
                {"agent_seed": 13, "episode_seeds": [14, 15]},
                {"agent_seed": 16, "episode_seeds": [17, 18]},
            ],
        }
        self.assertEqual(manifest_seed_values(payload), set(range(10, 19)))
        self.assertEqual(payload["training"][0]["episode_seeds"], [14, 15])

    def test_schedule_zero_index_decay_and_floor(self):
        schedule = ExplorationSchedule(initial=1, minimum=0.1, decay=0.5)
        self.assertEqual([schedule.value(i) for i in range(5)], [1, 0.5, 0.25, 0.125, 0.1])
        self.assertEqual(schedule.value(10000), 0.1)
        with self.assertRaises(ValueError):
            schedule.value(-1)

    def test_evaluation_counts_include_initial_final_and_nondivisible_budget(self):
        self.assertEqual(self.config.evaluation_episodes, (0, 25, 50, 75, 100))
        self.assertEqual(
            replace(self.config, training_episodes=63).evaluation_episodes, (0, 25, 50, 63)
        )
        self.assertEqual(
            replace(self.config, evaluation_interval=200).evaluation_episodes, (0, 100)
        )

    def test_invalid_settings_and_unsupported_contract_are_rejected(self):
        for kwargs in (
            {"minimum": 1.1},
            {"minimum": 0.9, "initial": 0.1},
            {"decay": 0},
            {"decay": float("nan")},
        ):
            values = dict(initial=1, minimum=0.1, decay=0.9)
            values.update(kwargs)
            with self.assertRaises(ValueError):
                ExplorationSchedule(**values)
        for kwargs in (
            {"training_runs": 0},
            {"evaluation_interval": True},
            {"purpose": "other"},
            {"parameter_selection": " "},
            {"master_seed": -1},
            {"purpose": "final"},
            {"environment": replace(self.config.environment, memory_slots=3)},
        ):
            with self.assertRaises(ValueError):
                replace(self.config, **kwargs)
        with self.assertRaises(ValueError):
            replace(self.config.learning, gamma=0.9)

    def test_manifest_is_deterministic_disjoint_and_does_not_touch_global_rng(self):
        state = random.getstate()
        manifest = make_seed_manifest(self.config)
        self.assertEqual(manifest, make_seed_manifest(self.config))
        self.assertEqual(state, random.getstate())
        combined = list(manifest.validation) + list(manifest.test)
        for run in manifest.training:
            combined.extend((run.agent_seed, *run.episode_seeds))
        self.assertEqual(len(combined), len(set(combined)))
        self.assertEqual(len(manifest.training), 2)
        # Hyperparameter candidates use matched data when allocation sizes stay fixed.
        candidate = replace(self.config, learning=replace(self.config.learning, alpha=0.2))
        self.assertEqual(manifest, make_seed_manifest(candidate))

    def test_manifest_overlap_budget_and_version_are_checked(self):
        manifest = make_seed_manifest(self.config)
        for broken in (
            replace(manifest, test=manifest.validation),
            replace(manifest, training=manifest.training[:1]),
            replace(manifest, master_seed=0),
            replace(manifest, format_version=2),
        ):
            with self.assertRaises(ValueError):
                broken.validate(self.config)

    def test_prepare_run_snapshots_roundtrip_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "run"
            logger = RunLogger.create(path, self.config, project_root=ROOT)
            self.assertEqual(ExperimentConfig.load(path / "config.json"), self.config)
            self.assertEqual(
                SeedManifest.load(path / "seeds.json", config=self.config), logger.manifest
            )
            self.assertEqual(
                json.loads((path / "status.json").read_text()),
                {"status": "prepared", "results_available": False},
            )
            self.assertFalse((path / "metrics.jsonl").exists())
            info = json.loads((path / "provenance.json").read_text())
            self.assertIn("src/bounded_memory/q_learning.py", info["source_sha256"])
            self.assertIn("python_version", info)
            self.assertIn("gymnasium", info["dependencies"])
            with self.assertRaises(FileExistsError):
                RunLogger.create(path, self.config, project_root=ROOT)

    def test_provenance_works_without_git_and_tracks_uncommitted_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "src").mkdir()
            source = root / "src" / "sample.py"
            source.write_text("x = 1\n")
            before = provenance(root)
            source.write_text("x = 2\n")
            after = provenance(root)
            self.assertIsNone(before["git_revision"])
            self.assertNotEqual(before["source_sha256"], after["source_sha256"])

    def test_logging_keeps_raw_records_split_identity_and_tuning_history(self):
        with tempfile.TemporaryDirectory() as temp:
            logger = RunLogger.create(Path(temp) / "run", self.config, project_root=ROOT)
            metric = EpisodeMetrics(
                logger.manifest.training[0].episode_seeds[0], 8, 0.75, 0.75, 0.25, 0
            )
            arguments = dict(
                method="terminal",
                split="training",
                run_index=0,
                training_episode=1,
                epsilon=1,
                table_size=8,
                elapsed_seconds=0.01,
            )
            logger.log_metrics(metric, **arguments)
            logger.log_metrics(
                replace(metric, seed=logger.manifest.validation[0]),
                **dict(arguments, split="validation"),
            )
            records = [
                json.loads(line)
                for line in (logger.directory / "metrics.jsonl").read_text().splitlines()
            ]
            self.assertEqual([row["split"] for row in records], ["training", "validation"])
            self.assertEqual(records[0]["training_seed"], logger.manifest.training[0].agent_seed)
            self.assertEqual(records[0]["purpose"], "smoke")
            self.assertEqual(
                json.loads((logger.directory / "status.json").read_text())["status"], "running"
            )
            logger.log_validation_trial(
                trial_id="test-only",
                candidate={"alpha": 0.5},
                mean_accuracy=0.75,
                notes="Synthetic logger unit-test record.",
            )
            self.assertEqual(
                len((logger.directory / "validation_trials.jsonl").read_text().splitlines()), 1
            )

    def test_logger_rejects_wrong_seed_early_test_and_invalid_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            logger = RunLogger.create(Path(temp) / "run", self.config, project_root=ROOT)
            metric = EpisodeMetrics(logger.manifest.test[0], 8, 0.75, 0.75, 0.25, 0)
            args = dict(
                method="terminal",
                split="test",
                run_index=0,
                training_episode=1,
                epsilon=0.1,
                table_size=1,
                elapsed_seconds=0.1,
            )
            with self.assertRaisesRegex(ValueError, "final"):
                logger.log_metrics(metric, **args)
            with self.assertRaisesRegex(ValueError, "split"):
                logger.log_metrics(metric, **dict(args, split="validation"))
            with self.assertRaises(ValueError):
                logger.log_metrics(
                    replace(metric, stale_rate=0.5),
                    **dict(args, training_episode=self.config.training_episodes),
                )
            self.assertFalse((logger.directory / "metrics.jsonl").exists())
            logger.log_metrics(metric, **dict(args, training_episode=self.config.training_episodes))

    def test_prepare_cli_and_ambiguous_setting_rejection(self):
        with tempfile.TemporaryDirectory() as temp:
            base = [
                sys.executable,
                "-m",
                "bounded_memory",
                "--experiment-config",
                str(ROOT / "configs/smoke.json"),
                "--prepare-run",
                str(Path(temp) / "cli"),
            ]
            environment = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
            result = subprocess.run(base, env=environment, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("no training or evaluation", result.stdout)
            result = subprocess.run(
                base + ["--setting", "context"], env=environment, capture_output=True, text=True
            )
            self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
