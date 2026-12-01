"""Checks for the shared integration boundary, independent of both work tracks."""

import unittest
from dataclasses import replace
from pathlib import Path

from bounded_memory.contracts import (
    identity_rewards,
    load_trace,
    validate_reward_transform,
    validate_trace,
)


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.trace = load_trace(Path(__file__).parent / "fixtures" / "episode_trace.json")

    def test_fixture_and_identity_transform(self):
        self.assertEqual(self.trace.transitions[-1].reward, 0.75)
        self.assertIsInstance(hash(self.trace.transitions[0].observation), int)
        validate_reward_transform(self.trace, identity_rewards(self.trace))

    def test_conserved_example_rewards(self):
        rewards = (0.5, 0.25, 0, 0, 0, 0, 0, 0)
        updated = tuple(
            replace(row, reward=reward) for row, reward in zip(self.trace.transitions, rewards)
        )
        validate_reward_transform(self.trace, updated)
        self.assertEqual(self.trace.transitions[0].reward, 0)

    def test_broken_continuity_is_rejected(self):
        rows = list(self.trace.transitions)
        rows[1] = replace(rows[1], observation=(2,) + rows[1].observation[1:])
        with self.assertRaisesRegex(ValueError, "continuous"):
            validate_trace(replace(self.trace, transitions=tuple(rows)))

    def test_credit_to_skip_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "surviving write"):
            validate_trace(replace(self.trace, correct_write_steps=(4, 1, 0, None)))

    def test_schema_and_observation_mismatch_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_trace(replace(self.trace, schema_version=2))
        with self.assertRaisesRegex(ValueError, "length"):
            validate_trace(replace(self.trace, setting="context"))

    def test_context_observations_are_supported(self):
        counts = [0, 0, 0]
        rows = []
        for row in self.trace.transitions:
            key = row.observation[0]
            if key < 3:
                counts[key] = min(2, counts[key] + 1)
            observation = row.observation + tuple(counts)
            next_counts = counts.copy()
            if not row.terminated and row.next_observation[0] < 3:
                key = row.next_observation[0]
                next_counts[key] = min(2, next_counts[key] + 1)
            rows.append(
                replace(
                    row,
                    observation=observation,
                    next_observation=row.next_observation + tuple(next_counts),
                )
            )
        validate_trace(replace(self.trace, setting="context", transitions=tuple(rows)))

    def test_impossible_memory_change_is_rejected(self):
        row = self.trace.transitions[-1]
        bad_next = row.next_observation[:2] + (-1, -1) + row.next_observation[4:]
        with self.assertRaisesRegex(ValueError, "Memory change"):
            validate_trace(
                replace(
                    self.trace,
                    transitions=self.trace.transitions[:-1]
                    + (replace(row, next_observation=bad_next),),
                )
            )

    def test_reward_transform_cannot_change_actions_or_return(self):
        for replacement in (
            replace(self.trace.transitions[0], action=0),
            replace(self.trace.transitions[0], reward=0.5),
        ):
            with self.assertRaises(ValueError):
                validate_reward_transform(self.trace, (replacement,) + self.trace.transitions[1:])

    def test_nonfinite_reward_and_early_termination_are_rejected(self):
        for replacement in (
            replace(self.trace.transitions[0], reward=float("nan")),
            replace(self.trace.transitions[0], terminated=True),
        ):
            with self.assertRaises(ValueError):
                validate_trace(
                    replace(self.trace, transitions=(replacement,) + self.trace.transitions[1:])
                )


if __name__ == "__main__":
    unittest.main()
