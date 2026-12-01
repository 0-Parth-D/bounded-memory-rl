"""Software check of the study pipeline at a tiny budget. Not experimental results."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bounded_memory import study


class StudyPipelineTests(unittest.TestCase):
    def test_tuning_can_preserve_committed_selections(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with mock.patch.multiple(
                study,
                ROOT=root,
                TRAINING_EPISODES=3,
                VALIDATION_EPISODES=1,
                TUNING_RUNS=1,
                ALPHAS=(0.5,),
                DECAY_FRACTIONS=(0.5,),
                METHODS={"terminal": study.METHODS["terminal"]},
            ):
                study.tune("fixed", root / "tune", write_selected=False)
            self.assertTrue((root / "tune/selected.json").exists())
            self.assertFalse((root / "configs/selected/fixed.json").exists())

    def test_tune_final_report_on_tiny_budget(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "configs").mkdir()
            with mock.patch.multiple(
                study,
                ROOT=root,
                TRAINING_EPISODES=20,
                VALIDATION_EPISODES=3,
                TEST_EPISODES=3,
                FINAL_INTERVAL=10,
                TUNING_RUNS=2,
                ALPHAS=(0.5,),
                DECAY_FRACTIONS=(0.5, 1.0),
            ):
                for setting in study.SETTINGS:
                    summary = study.tune(setting, root / "runs" / f"tune-{setting}")
                    self.assertEqual(summary["total_trials"], 6)
                    self.assertEqual(
                        len(
                            (root / "runs" / f"tune-{setting}" / "trials.jsonl")
                            .read_text()
                            .splitlines()
                        ),
                        6,
                    )
                    study.final(setting, root / "runs" / f"final-{setting}")
                    seeds = {
                        m: json.loads(
                            (root / "runs" / f"final-{setting}" / m / "seeds.json").read_text()
                        )
                        for m in study.METHODS
                    }
                    self.assertEqual(
                        len({json.dumps(v, sort_keys=True) for v in seeds.values()}), 1
                    )
                result = study.report(root / "runs", root / "artifacts")
            self.assertTrue((root / "artifacts" / "learning_curves.png").exists())
            self.assertIn("seen_count", result["settings"]["context"])
            self.assertNotIn("seen_count", result["settings"]["fixed"])
            for setting in study.SETTINGS:
                for method in list(study.METHODS) + ["priority", "fifo"]:
                    accuracy = result["settings"][setting][method]["test_accuracy"][0]
                    self.assertTrue(0 <= accuracy <= 1)


if __name__ == "__main__":
    unittest.main()
