"""Learner behavior checked with hand-computed examples, without an environment."""

import json
import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from bounded_memory.contracts import Transition, load_trace
from bounded_memory.q_learning import QLearningAgent

S0 = (0, 0, -1, -1, -1, -1, 2)
S1 = (1, 0, 0, 0, -1, -1, 1)
END = (-1, -1, 0, 0, 1, 0, 0)


class QLearningTests(unittest.TestCase):
    def test_observation_keys_preserve_slot_order_and_context_counts(self):
        agent = QLearningAgent(alpha=1, epsilon=0)
        observations = (S1, (1, 0, -1, -1, 0, 0, 1), S1 + (2, 1, 0), S1 + (2, 2, 0))
        for index, observation in enumerate(observations):
            agent.update_episode([Transition(observation, 1, index + 1, END, True)])
        self.assertEqual(agent.table_size, 4)
        self.assertEqual([agent.q_values(obs)[1] for obs in observations], [1, 2, 3, 4])

    def test_terminal_update_ignores_existing_next_state_value(self):
        agent = QLearningAgent(alpha=0.5, epsilon=0)
        agent.update_episode([Transition(END, 0, 10, END, True)])
        agent.update_episode([Transition(S1, 2, 0.75, END, True)])
        self.assertEqual(agent.q_values(S1), (0, 0, 0.375))

    def test_nonterminal_bootstrap_uses_maximum_and_discount(self):
        agent = QLearningAgent(alpha=0.5, epsilon=0, gamma=0.8)
        agent.update_episode([Transition(S1, 2, 4, END, True)])  # Q(S1,2) = 2
        agent.update_episode(
            [
                Transition(S0, 1, 0.2, S1, False),
                Transition(S1, 2, 0, END, True),
            ]
        )
        self.assertAlmostEqual(agent.q_values(S0)[1], 0.9)  # .5 * (.2 + .8 * 2)
        self.assertEqual(agent.q_values(S1)[2], 1)

    def test_forward_updates_propagate_delayed_reward_one_pass_at_a_time(self):
        agent = QLearningAgent(alpha=1, epsilon=0)
        episode = [Transition(S0, 1, 0, S1, False), Transition(S1, 2, 1, END, True)]
        agent.update_episode(episode)
        self.assertEqual(agent.q_values(S0)[1], 0)
        self.assertEqual(agent.q_values(S1)[2], 1)
        agent.update_episode(episode)
        self.assertEqual(agent.q_values(S0)[1], 1)

    def test_evaluation_never_inserts_states_or_consumes_rng(self):
        rng = random.Random(7)
        agent = QLearningAgent(alpha=1, epsilon=1, rng=rng)
        agent.update_episode([Transition(S1, 2, 0.75, END, True)])
        before = rng.getstate()
        self.assertEqual(agent.act(S0, explore=False), 0)
        self.assertEqual(agent.act(S1, explore=False), 2)
        self.assertEqual(agent.table_size, 1)
        self.assertEqual(agent.q_values(S1), (0, 0, 0.75))
        self.assertEqual(rng.getstate(), before)

    def test_full_exploration_is_seeded_and_uses_all_actions(self):
        agents = [QLearningAgent(alpha=1, epsilon=1, seed=21) for _ in range(2)]
        sequences = [[agent.act(S0) for _ in range(100)] for agent in agents]
        self.assertEqual(sequences[0], sequences[1])
        self.assertEqual(set(sequences[0]), {0, 1, 2})
        self.assertEqual(agents[0].table_size, 0)

    def test_zero_epsilon_exploits_and_training_ties_are_seeded(self):
        agent = QLearningAgent(alpha=1, epsilon=0, seed=5)
        agent.update_episode([Transition(S1, 1, 1, END, True)])
        self.assertEqual({agent.act(S1) for _ in range(20)}, {1})
        self.assertEqual({agent.act(S0) for _ in range(100)}, {0, 1, 2})

    def test_fixture_and_redistributed_rewards_use_the_same_learner(self):
        trace = load_trace(Path(__file__).parent / "fixtures" / "episode_trace.json")
        agent = QLearningAgent(alpha=1, epsilon=0)
        agent.update_episode(trace.transitions)
        self.assertEqual(agent.table_size, 8)
        self.assertEqual(agent.q_values(trace.transitions[-1].observation)[0], 0.75)
        rewards = (0.5, 0.25, 0, 0, 0, 0, 0, 0)
        relabeled = [replace(row, reward=reward) for row, reward in zip(trace.transitions, rewards)]
        other = QLearningAgent(alpha=1, epsilon=0)
        other.update_episode(relabeled)
        self.assertEqual(other.q_values(trace.transitions[0].observation)[1], 0.5)
        self.assertEqual(trace.transitions[0].reward, 0)

    def test_rejects_invalid_episode_before_changing_table(self):
        agent = QLearningAgent(alpha=1, epsilon=0)
        valid = Transition(S0, 1, 0.5, S1, False)
        for invalid in (
            Transition(S1, 3, 1, END, True),
            Transition(S1, 0, float("nan"), END, True),
            Transition(S1, 0, 1, END, False),
        ):
            with self.assertRaises(ValueError):
                agent.update_episode([valid, invalid])
            self.assertEqual(agent.table_size, 0)
        with self.assertRaises(ValueError):
            agent.update_episode([])
        with self.assertRaises(ValueError):
            agent.update_episode([valid, Transition(S0, 0, 1, END, True)])

    def test_learning_settings_are_validated(self):
        for arguments in (
            {"alpha": 0},
            {"alpha": float("nan")},
            {"epsilon": -0.1},
            {"gamma": 1.1},
            {"epsilon": True},
        ):
            kwargs = dict(alpha=0.5, epsilon=0.1)
            kwargs.update(arguments)
            with self.assertRaises(ValueError):
                QLearningAgent(**kwargs)
        agent = QLearningAgent(alpha=0.5, epsilon=0.1)
        agent.epsilon = 0.05
        self.assertEqual(agent.epsilon, 0.05)
        with self.assertRaises(ValueError):
            agent.epsilon = 2

    def test_save_load_restores_values_settings_and_future_actions(self):
        agent = QLearningAgent(alpha=0.5, epsilon=0.4, seed=9)
        agent.update_episode([Transition(S1, 2, 1, END, True)])
        for _ in range(7):
            agent.act(S0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "agent.json"
            agent.save(path)
            loaded = QLearningAgent.load(path)
            self.assertEqual((loaded.alpha, loaded.epsilon, loaded.gamma), (0.5, 0.4, 1))
            self.assertEqual(loaded.q_values(S1), agent.q_values(S1))
            self.assertEqual(loaded.table_size, agent.table_size)
            self.assertEqual(
                [loaded.act(S0) for _ in range(50)], [agent.act(S0) for _ in range(50)]
            )
            payload = json.loads(path.read_text())
            payload["q_table"][0]["values"] = [0, 1]
            path.write_text(json.dumps(payload))
            with self.assertRaises(ValueError):
                QLearningAgent.load(path)


if __name__ == "__main__":
    unittest.main()
