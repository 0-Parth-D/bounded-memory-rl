import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from bounded_memory.baselines import (
    FIFO,
    EstimatedQueryPriority,
    RandomReplacement,
    SeenCount,
    UpdateAwareRecency,
)
from bounded_memory.config import EnvironmentConfig
from bounded_memory.contracts import EpisodeTrace
from bounded_memory.rollout import evaluate_policy, run_policy_episode
from bounded_memory.smoke import SmokeEnvironment

A, B, C, D = 0, 1, 2, 3


def obs(incoming, slot0=None, slot1=None, remaining=5, counts=None, version=0):
    """Build a public observation; slots are (key, version) or None."""
    parts = (incoming, version if incoming != -1 else -1)
    for slot in (slot0, slot1):
        parts += (-1, -1) if slot is None else slot
    parts += (remaining,)
    return parts if counts is None else parts + tuple(counts)


def fitted_priority():
    # A 4/8, B 2/8, C 2/8: B and C tie.
    return EstimatedQueryPriority().fit([(A, A, B, C), (A, A, B, C)])


def all_policies():
    return [
        RandomReplacement(np.random.default_rng(0)),
        FIFO(),
        UpdateAwareRecency(),
        fitted_priority(),
        SeenCount(),
    ]


def ctx(observation):
    """Context version of an observation with all counts 1, for SeenCount."""
    return observation + (1, 1, 1)


class SharedRuleTests(unittest.TestCase):
    def act(self, policy, observation):
        return policy.act(ctx(observation) if isinstance(policy, SeenCount) else observation)

    def test_matching_key_is_updated_in_place(self):
        for policy in all_policies():
            policy.reset()
            self.assertEqual(self.act(policy, obs(A, (B, 0), (A, 0), version=1)), 2, policy)

    def test_empty_slot_preferred_lowest_index_first(self):
        for policy in all_policies():
            policy.reset()
            self.assertEqual(self.act(policy, obs(A, None, None)), 1, policy)
            self.assertEqual(self.act(policy, obs(B, (C, 0), None)), 2, policy)
            self.assertEqual(self.act(policy, obs(B, None, (C, 0))), 1, policy)

    def test_terminal_observation_skips(self):
        for policy in all_policies():
            self.assertEqual(self.act(policy, obs(-1, (A, 0), (B, 0), remaining=0)), 0)

    def test_naive_rules_store_distractor(self):
        for policy in (RandomReplacement(np.random.default_rng(0)), FIFO(), UpdateAwareRecency()):
            self.assertEqual(policy.act(obs(D, (A, 0), None)), 2)

    def test_actions_are_python_ints(self):
        policy = RandomReplacement(np.random.default_rng(3))
        self.assertIs(type(policy.act(obs(C, (A, 0), (B, 0)))), int)


class FifoVersusRecencyTests(unittest.TestCase):
    # A->slot0, B->slot1, A updated in place, then C arrives with memory full.
    script = [obs(A), obs(B, (A, 0)), obs(A, (A, 0), (B, 0), version=1)]
    full = obs(C, (A, 1), (B, 0))

    def run_script(self, policy):
        policy.reset()
        self.assertEqual([policy.act(o) for o in self.script], [1, 2, 1])
        return policy.act(self.full)

    def test_fifo_keeps_insertion_age_on_update(self):
        self.assertEqual(self.run_script(FIFO()), 1)  # evicts A, inserted first

    def test_recency_refreshes_age_on_update(self):
        self.assertEqual(self.run_script(UpdateAwareRecency()), 2)  # evicts B

    def test_recency_counts_identical_repetition_as_refresh(self):
        policy = UpdateAwareRecency()
        for o in [obs(A), obs(B, (A, 0)), obs(A, (A, 0), (B, 0))]:
            policy.act(o)
        self.assertEqual(policy.act(obs(C, (A, 0), (B, 0))), 2)

    def test_reset_clears_bookkeeping(self):
        history = [obs(A), obs(B, (A, 0)), obs(C, (A, 0), (B, 0))]  # C evicts A from slot 0
        later = obs(D, (C, 0), (B, 0))
        continued, fresh = FIFO(), FIFO()
        for policy in (continued, fresh):
            for o in history:
                policy.act(o)
        fresh.reset()
        self.assertEqual(continued.act(later), 2)  # B is now the oldest insertion
        self.assertEqual(fresh.act(later), 1)  # no history: tie goes to slot 0


class RandomReplacementTests(unittest.TestCase):
    def test_same_seed_reproduces_evictions(self):
        full = obs(C, (A, 0), (B, 0))
        first = RandomReplacement(np.random.default_rng(7))
        second = RandomReplacement(np.random.default_rng(7))
        draws = [first.act(full) for _ in range(50)]
        self.assertEqual(draws, [second.act(full) for _ in range(50)])
        self.assertEqual(set(draws), {1, 2})

    def test_requires_numpy_generator(self):
        with self.assertRaises(TypeError):
            RandomReplacement(7)


class EstimatedQueryPriorityTests(unittest.TestCase):
    def test_fit_estimates_frequencies_and_freezes(self):
        policy = fitted_priority()
        self.assertEqual(policy.priorities, (0.5, 0.25, 0.25, 0.0))
        self.assertEqual(policy.training_questions, 8)
        with self.assertRaises(RuntimeError):
            policy.fit([(A,)])

    def test_must_fit_before_acting_and_rejects_bad_keys(self):
        with self.assertRaises(RuntimeError):
            EstimatedQueryPriority().act(obs(A))
        with self.assertRaises(ValueError):
            EstimatedQueryPriority().fit([(A, D)])
        with self.assertRaises(ValueError):
            EstimatedQueryPriority().fit([])

    def test_replaces_only_for_strictly_higher_priority(self):
        policy = fitted_priority()
        self.assertEqual(policy.act(obs(C, (A, 0), (B, 0))), 0)  # 0.25 vs 0.25: skip
        self.assertEqual(policy.act(obs(A, (B, 0), (C, 0))), 2)  # tie B/C: evict later key C
        self.assertEqual(policy.act(obs(A, (C, 0), (B, 0))), 1)

    def test_zero_priority_keys_never_fill_empty_slots(self):
        policy = EstimatedQueryPriority().fit([(A, B)])
        self.assertEqual(policy.act(obs(D)), 0)
        self.assertEqual(policy.act(obs(C)), 0)  # never asked in training


class SeenCountTests(unittest.TestCase):
    def test_tie_break_evicts_later_key(self):
        policy = SeenCount()
        self.assertEqual(policy.act(obs(C, (A, 0), (B, 0), counts=(1, 1, 2))), 2)
        self.assertEqual(policy.act(obs(C, (B, 0), (A, 0), counts=(1, 1, 2))), 1)

    def test_strictly_higher_count_needed(self):
        policy = SeenCount()
        self.assertEqual(policy.act(obs(C, (A, 0), (B, 0), counts=(2, 1, 1))), 0)
        self.assertEqual(policy.act(obs(B, (A, 0), (C, 0), counts=(1, 2, 1))), 2)

    def test_distractor_never_stored(self):
        policy = SeenCount()
        self.assertEqual(policy.act(obs(D, counts=(0, 0, 0))), 0)
        self.assertEqual(policy.act(obs(D, (A, 0), None, counts=(1, 0, 0))), 0)

    def test_rejects_fixed_observations(self):
        with self.assertRaises(ValueError):
            SeenCount().act(obs(A))


class LeakyEnvironment(SmokeEnvironment):
    """Parth's fake smoke environment plus privileged info on every step."""

    def reset(self, *, seed=None):
        observation, info = super().reset(seed=seed)
        return observation, dict(info, hot_key=A, quiz_keys=(A, A, A, A))

    def step(self, action):
        result = super().step(action)
        return result[:4] + (dict(result[4], hot_key=A),)


class RecordingPolicy(FIFO):
    def __init__(self):
        self.seen, self.resets = [], 0
        super().__init__()

    def reset(self):
        self.resets += 1
        super().reset()

    def act(self, observation):
        self.seen.append(observation)
        return super().act(observation)


class RolloutTests(unittest.TestCase):
    config = EnvironmentConfig()

    def test_policy_receives_only_observations(self):
        policy = RecordingPolicy()
        resets_before = policy.resets
        trace = run_policy_episode(LeakyEnvironment(self.config), policy, seed=3)
        self.assertIsInstance(trace, EpisodeTrace)
        self.assertEqual(policy.resets, resets_before + 1)
        self.assertEqual(len(policy.seen), 8)
        self.assertTrue(all(isinstance(o, tuple) and len(o) == 7 for o in policy.seen))
        self.assertEqual(tuple(row.observation for row in trace.transitions), tuple(policy.seen))

    def test_evaluate_policy_returns_metrics_per_seed(self):
        closed = []

        class Closing(SmokeEnvironment):
            def close(self):
                closed.append(True)

        metrics = evaluate_policy(lambda: Closing(self.config), FIFO(), [5, 6, 7])
        self.assertEqual([m.seed for m in metrics], [5, 6, 7])
        self.assertTrue(all(m.accuracy == 1.0 and m.steps == 8 for m in metrics))
        self.assertEqual(len(closed), 3)

    def test_rejects_truncation_and_missing_trace(self):
        class Truncating(SmokeEnvironment):
            def step(self, action):
                return super().step(action)[:3] + (True, {})

        class NoTrace(SmokeEnvironment):
            def step(self, action):
                return super().step(action)[:4] + ({},)

        for environment in (Truncating(self.config), NoTrace(self.config)):
            with self.assertRaises(ValueError):
                run_policy_episode(environment, FIFO(), seed=0)

    def test_rollout_does_not_import_q_learning(self):
        code = (
            "import sys, bounded_memory.rollout, bounded_memory.baselines; "
            "print('bounded_memory.q_learning' in sys.modules)"
        )
        output = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env={"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
        ).stdout.strip()
        self.assertEqual(output, "False")


if __name__ == "__main__":
    unittest.main()
