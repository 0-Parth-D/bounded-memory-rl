"""Full-run behavior with deliberately fake inputs, not project experiments."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from bounded_memory.experiments import ExperimentConfig
from bounded_memory.q_learning import QLearningAgent
from bounded_memory.runner import evaluate_checkpoint, run_experiment
from bounded_memory.smoke import make_smoke_environment

ROOT = Path(__file__).resolve().parents[1]


def records(directory):
    return [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]


class RunnerTests(unittest.TestCase):
    def setUp(self):
        base = ExperimentConfig.load(ROOT / "configs/smoke.json")
        self.config = replace(
            base, training_episodes=4, validation_episodes=2, test_episodes=2, evaluation_interval=3
        )
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def run_fake(self, directory="run", **kwargs):
        return run_experiment(
            self.config,
            self.root / directory,
            project_root=ROOT,
            environment_factory=make_smoke_environment,
            data_kind="software_test",
            **kwargs,
        )

    def final_model(self, root, method="terminal", run_index=0):
        return root / "checkpoints" / method / f"run-{run_index:03d}" / "episode-000004.json"

    def test_full_multiseed_run_schedules_metrics_and_saves_models(self):
        root = self.run_fake()
        rows = records(root)
        self.assertEqual(len(rows), 20)  # 2 * (4 training + 3*2 validation)
        self.assertEqual(Counter(row["split"] for row in rows), {"training": 8, "validation": 12})
        self.assertEqual({row["data_kind"] for row in rows}, {"software_test"})
        for run_index in range(2):
            train_rows = [
                row for row in rows if row["run_index"] == run_index and row["split"] == "training"
            ]
            self.assertEqual(
                [row["epsilon"] for row in train_rows],
                [self.config.learning.exploration.value(i) for i in range(4)],
            )
            validation_rows = [
                row
                for row in rows
                if row["run_index"] == run_index and row["split"] == "validation"
            ]
            self.assertEqual({row["training_episode"] for row in validation_rows}, {0, 3, 4})
            initial = root / "checkpoints/terminal" / f"run-{run_index:03d}" / "episode-000000.json"
            self.assertEqual(QLearningAgent.load(initial).table_size, 0)
            self.assertGreater(
                QLearningAgent.load(self.final_model(root, run_index=run_index)).table_size, 0
            )
        status = json.loads((root / "status.json").read_text())
        self.assertEqual(
            (status["status"], status["metric_records"], status["completed_method_runs"]),
            ("completed", 20, 2),
        )
        self.assertEqual(len(list((root / "checkpoints").rglob("*.meta.json"))), 6)

    def test_repeated_runs_reproduce_models_and_nontiming_metrics(self):
        left = self.run_fake("left")
        right = self.run_fake("right")
        normalize = lambda rows: [
            {k: v for k, v in row.items() if k != "elapsed_seconds"} for row in rows
        ]
        self.assertEqual(normalize(records(left)), normalize(records(right)))
        self.assertEqual(self.final_model(left).read_bytes(), self.final_model(right).read_bytes())
        self.assertEqual((left / "seeds.json").read_bytes(), (right / "seeds.json").read_bytes())

    def test_methods_start_fresh_and_receive_matched_seeds(self):
        calls = []

        def counting_identity(trace):
            calls.append(trace)
            return trace.transitions  # plumbing stub, NOT hindsight implementation

        root = self.run_fake(
            methods=("terminal", "hindsight"), hindsight_transform=counting_identity
        )
        self.assertEqual(len(calls), 8)
        rows = records(root)
        for run_index in range(2):

            def keys(method):
                return [
                    (r["split"], r["training_episode"], r["seed"], r["training_seed"])
                    for r in rows
                    if r["method"] == method and r["run_index"] == run_index
                ]

            self.assertEqual(keys("terminal"), keys("hindsight"))
            self.assertEqual(
                self.final_model(root, "terminal", run_index).read_bytes(),
                self.final_model(root, "hindsight", run_index).read_bytes(),
            )

    def test_test_split_is_opt_in_and_only_final(self):
        root = self.run_fake(include_test=True)
        test_rows = [row for row in records(root) if row["split"] == "test"]
        self.assertEqual(len(test_rows), 4)
        self.assertEqual({row["training_episode"] for row in test_rows}, {4})

    def test_context_fake_environment_is_supported(self):
        self.config = replace(
            self.config, environment=replace(self.config.environment, setting="context")
        )
        root = self.run_fake()
        agent = QLearningAgent.load(self.final_model(root))
        self.assertTrue(
            all(
                len(entry["observation"]) == 10
                for entry in json.loads(self.final_model(root).read_text())["q_table"]
            )
        )
        self.assertGreater(agent.table_size, 0)

    def test_failure_is_recorded_and_never_marked_complete(self):
        def broken_factory(config):
            raise RuntimeError("Deliberate factory failure")

        with self.assertRaisesRegex(RuntimeError, "Deliberate"):
            run_experiment(
                self.config,
                self.root / "failed",
                project_root=ROOT,
                environment_factory=broken_factory,
                data_kind="software_test",
            )
        status = json.loads((self.root / "failed/status.json").read_text())
        self.assertEqual(status["status"], "failed")
        self.assertEqual(status["metric_records"], 0)
        self.assertFalse(status["results_available"])

    def test_interruption_records_partial_progress(self):
        def interrupted(trace):
            raise KeyboardInterrupt()

        with self.assertRaises(KeyboardInterrupt):
            self.run_fake("interrupt", methods=("hindsight",), hindsight_transform=interrupted)
        status = json.loads((self.root / "interrupt/status.json").read_text())
        self.assertEqual(status["status"], "interrupted")
        self.assertEqual(status["metric_records"], 2)  # initial validation only

    def test_saved_model_evaluation_reuses_manifest_and_does_not_modify_model(self):
        root = self.run_fake()
        model = self.final_model(root)
        before = model.read_bytes()
        result = evaluate_checkpoint(
            model,
            self.root / "eval",
            environment_factory=make_smoke_environment,
            project_root=ROOT,
            data_kind="software_test",
        )
        original = [
            r
            for r in records(root)
            if r["split"] == "validation" and r["training_episode"] == 4 and r["run_index"] == 0
        ]
        self.assertEqual(
            [(r["seed"], r["accuracy"]) for r in records(result)],
            [(r["seed"], r["accuracy"]) for r in original],
        )
        self.assertEqual(model.read_bytes(), before)
        self.assertEqual(json.loads((result / "status.json").read_text())["status"], "completed")

    def test_runner_evaluation_preserves_the_action_rng_and_q_table(self):
        import bounded_memory.runner as runner

        original = runner.evaluate

        def checked_evaluate(agent, *args, **kwargs):
            before = (
                tuple((k, tuple(v)) for k, v in agent._q_table.items()),
                agent._rng.getstate(),
                agent.epsilon,
            )
            result = original(agent, *args, **kwargs)
            after = (
                tuple((k, tuple(v)) for k, v in agent._q_table.items()),
                agent._rng.getstate(),
                agent.epsilon,
            )
            self.assertEqual(before, after)
            return result

        with patch.object(runner, "evaluate", checked_evaluate):
            self.run_fake()

    def test_early_test_evaluation_and_modified_checkpoints_are_rejected(self):
        root = self.run_fake()
        initial = root / "checkpoints/terminal/run-000/episode-000000.json"
        with self.assertRaisesRegex(ValueError, "final-budget"):
            evaluate_checkpoint(
                initial,
                self.root / "early",
                environment_factory=make_smoke_environment,
                project_root=ROOT,
                data_kind="software_test",
                split="test",
            )
        model = self.final_model(root)
        model.write_text(model.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "integrity"):
            evaluate_checkpoint(
                model,
                self.root / "modified",
                environment_factory=make_smoke_environment,
                project_root=ROOT,
                data_kind="software_test",
            )

    def test_missing_callbacks_and_fake_data_mislabeling_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "callback"):
            self.run_fake(methods=("hindsight",))
        with self.assertRaisesRegex(ValueError, "software_test"):
            run_experiment(
                self.config,
                self.root / "bad-label",
                project_root=ROOT,
                environment_factory=make_smoke_environment,
            )
        self.config = replace(self.config, purpose="pilot")
        with self.assertRaisesRegex(ValueError, "purpose=smoke"):
            self.run_fake()

    def test_cli_training_and_saved_model_evaluation(self):
        config_path = self.root / "tiny.json"
        config_path.write_text(json.dumps(self.config.to_dict()))
        environment = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
        command = [sys.executable, "-m", "bounded_memory"]
        result = subprocess.run(
            command
            + [
                "--run-experiment",
                str(self.root / "cli"),
                "--experiment-config",
                str(config_path),
                "--smoke",
            ],
            env=environment,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("not project experiment results", result.stdout)
        result = subprocess.run(
            command
            + [
                "--evaluate-model",
                str(self.final_model(self.root / "cli")),
                "--evaluation-output",
                str(self.root / "cli-eval"),
                "--smoke",
            ],
            env=environment,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(records(self.root / "cli-eval")), 2)


if __name__ == "__main__":
    unittest.main()
