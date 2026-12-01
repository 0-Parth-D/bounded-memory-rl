"""Test integration without the real memory environment or hindsight module."""

import random
import unittest
from dataclasses import replace
from pathlib import Path

from bounded_memory.contracts import EpisodeTrace, Transition, load_trace
from bounded_memory.q_learning import QLearningAgent
from bounded_memory.training import collect_episode, evaluate, train


class ScriptedLearner:
    def __init__(self, trace):
        self.trace = trace
        self.calls = []
        self.updates = []

    def act(self, observation, explore=True):
        index = len(self.calls) % len(self.trace.transitions)
        expected = self.trace.transitions[index]
        if observation != expected.observation:
            raise AssertionError("Expected public observation only")
        self.calls.append((observation, explore))
        return expected.action

    def update_episode(self, transitions):
        if len(self.calls) % len(self.trace.transitions):
            raise AssertionError("Update occurred before the episode completed")
        self.updates.append(tuple(transitions))


class ReplayEnvironment:
    """A scripted contract test double, not an experimental simulator."""

    def __init__(self, trace):
        self.trace = trace
        self.index = 0
        self.seed = None
        self.closed = False

    def reset(self, *, seed=None):
        self.index = 0
        self.seed = seed
        return self.trace.transitions[0].observation, {"secret": "do not forward"}

    def step(self, action):
        row = self.trace.transitions[self.index]
        if action != row.action:
            raise AssertionError("Replay requires scripted actions")
        self.index += 1
        info = {"episode_trace": self.trace} if row.terminated else {"secret": "do not forward"}
        return row.next_observation, row.reward, row.terminated, False, info

    def close(self):
        self.closed = True


class OneStepEnvironment:
    """Minimal action-dependent fake: writing A succeeds; skipping misses."""

    observation = (0, 0, -1, -1, -1, -1, 1)

    def reset(self, *, seed=None):
        return self.observation, {}

    def step(self, action):
        slots = [-1, -1, -1, -1]
        if action:
            slots[2 * (action - 1) : 2 * action] = [0, 0]
        end = (-1, -1, *slots, 0)
        reward = float(action != 0)
        row = Transition(self.observation, action, reward, end, True)
        trace = EpisodeTrace(
            "fixed", (row,), (0,), ("correct" if action else "missing",), (0 if action else None,)
        )
        return end, reward, True, False, {"episode_trace": trace}


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.trace = load_trace(Path(__file__).parent / "fixtures" / "episode_trace.json")
        self.agent = ScriptedLearner(self.trace)
        self.environments = []

    def factory(self):
        environment = ReplayEnvironment(self.trace)
        self.environments.append(environment)
        return environment

    def test_collection_is_complete_and_never_updates(self):
        environment = self.factory()
        result = collect_episode(environment, self.agent, seed=11, explore=True)
        self.assertEqual(result, self.trace)
        self.assertEqual(len(self.agent.calls), 8)
        self.assertTrue(all(explore for _, explore in self.agent.calls))
        self.assertEqual(self.agent.updates, [])
        self.assertEqual(environment.seed, 11)

    def test_identity_training_updates_once_per_episode_and_preserves_seed_order(self):
        results = train(self.agent, self.factory, [23, 4])
        self.assertEqual(self.agent.updates, [self.trace.transitions, self.trace.transitions])
        self.assertEqual([result.seed for result in results], [23, 4])
        self.assertEqual([env.seed for env in self.environments], [23, 4])
        self.assertTrue(all(env.closed for env in self.environments))
        self.assertEqual(
            (results[0].accuracy, results[0].missing_rate, results[0].stale_rate), (0.75, 0.25, 0)
        )

    def test_transform_runs_after_collection_and_metrics_keep_original_objective(self):
        def transform(trace):
            self.assertEqual(len(self.agent.calls), 8)
            self.assertEqual(self.agent.updates, [])
            self.assertEqual(trace, self.trace)
            rewards = (0.5, 0.25, 0, 0, 0, 0, 0, 0)
            return [replace(row, reward=reward) for row, reward in zip(trace.transitions, rewards)]

        results = train(self.agent, self.factory, [8], reward_transform=transform)
        self.assertEqual(
            [row.reward for row in self.agent.updates[0]], [0.5, 0.25, 0, 0, 0, 0, 0, 0]
        )
        self.assertEqual((results[0].episode_return, results[0].accuracy), (0.75, 0.75))
        self.assertEqual(self.trace.transitions[-1].reward, 0.75)

    def test_bad_transform_is_rejected_before_update(self):
        def bad_transform(trace):
            return (replace(trace.transitions[0], reward=1),) + trace.transitions[1:]

        with self.assertRaisesRegex(ValueError, "conserve"):
            train(self.agent, self.factory, [1], reward_transform=bad_transform)
        self.assertEqual(self.agent.updates, [])
        self.assertTrue(self.environments[0].closed)

    def test_evaluation_uses_greedy_actions_and_never_updates(self):
        results = evaluate(self.agent, self.factory, [9, 10])
        self.assertEqual([result.seed for result in results], [9, 10])
        self.assertFalse(any(explore for _, explore in self.agent.calls))
        self.assertEqual(self.agent.updates, [])
        self.assertTrue(all(env.closed for env in self.environments))

    def test_real_agent_learns_in_action_dependent_fake_and_evaluation_is_frozen(self):
        rng = random.Random(17)
        agent = QLearningAgent(alpha=1, epsilon=1, rng=rng)
        before = evaluate(agent, OneStepEnvironment, [100])
        self.assertEqual(before[0].accuracy, 0)
        train(agent, OneStepEnvironment, range(30))
        values, size, state = (
            agent.q_values(OneStepEnvironment.observation),
            agent.table_size,
            rng.getstate(),
        )
        after = evaluate(agent, OneStepEnvironment, [100, 101])
        self.assertEqual([result.accuracy for result in after], [1, 1])
        self.assertEqual(
            (agent.q_values(OneStepEnvironment.observation), agent.table_size, rng.getstate()),
            (values, size, state),
        )
        self.assertEqual(agent.epsilon, 1)

    def test_terminal_trace_must_match_collected_transitions(self):
        environment = self.factory()
        original_step = environment.step

        def step(action):
            obs, reward, terminated, truncated, info = original_step(action)
            return obs, reward / 2 if terminated else reward, terminated, truncated, info

        environment.step = step
        with self.assertRaisesRegex(ValueError, "differs"):
            collect_episode(environment, self.agent, seed=1, explore=True)
        self.assertEqual(self.agent.updates, [])

    def test_missing_terminal_metadata_and_truncation_are_rejected(self):
        for truncated in (False, True):
            agent = QLearningAgent(alpha=1, epsilon=0)

            class BrokenEnvironment(OneStepEnvironment):
                def step(self, action):
                    obs, reward, terminated, _, info = super().step(action)
                    return obs, reward, terminated, truncated, {}

            with self.assertRaises(ValueError):
                train(agent, BrokenEnvironment, [1])
            self.assertEqual(agent.table_size, 0)

    def test_step_limit_prevents_learning_from_incomplete_episode_and_closes(self):
        with self.assertRaisesRegex(ValueError, "max_steps"):
            train(self.agent, self.factory, [1], max_steps=7)
        self.assertEqual(self.agent.updates, [])
        self.assertTrue(self.environments[0].closed)

    def test_seed_and_limit_validation_and_empty_batches(self):
        self.assertEqual(train(self.agent, self.factory, []), ())
        self.assertEqual(evaluate(self.agent, self.factory, []), ())
        for seed in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                train(self.agent, self.factory, [seed])
        for limit in (0, -1, True):
            with self.assertRaises(ValueError):
                train(self.agent, self.factory, [1], max_steps=limit)
        self.assertEqual(self.environments, [])


if __name__ == "__main__":
    unittest.main()
