"""Full-return arithmetic and matched TD controls, independent of experiments."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from bounded_memory.contracts import Transition
from bounded_memory.episodic_control import EpisodicControlAgent
from bounded_memory.q_learning import QLearningAgent

S0, S1, END = (0,), (1,), (-1,)
EPISODE = (Transition(S0, 1, 0, S1, False), Transition(S1, 2, 1, END, True))


class EpisodicControlTests(unittest.TestCase):
    def test_mc_propagates_full_return_immediately_without_terminal_bootstrap(self):
        agent = EpisodicControlAgent(target="mc", step_decay=0, alpha=0.5, epsilon=0, gamma=0.8)
        agent.update_episode((Transition(END, 0, 100, END, True),))
        agent.update_episode(EPISODE)
        self.assertAlmostEqual(agent.q_values(S0)[1], 0.4)
        self.assertEqual(agent.q_values(S1)[2], 0.5)

    def test_sample_average_is_per_state_action_and_evaluation_does_not_count(self):
        agent = EpisodicControlAgent(target="mc", step_decay=1, alpha=1, epsilon=0)
        agent.update_episode(EPISODE)
        agent.update_episode((Transition(S0, 1, 0, S1, False), Transition(S1, 2, 0, END, True)))
        self.assertEqual(agent.q_values(S0)[1], 0.5)
        self.assertEqual(agent.visit_counts(S0), (0, 2, 0))
        before = agent._rng.getstate()
        agent.act(S0, explore=False)
        agent.act((9,), explore=False)
        self.assertEqual(agent.visit_counts(S0), (0, 2, 0))
        self.assertEqual(agent.table_size, 2)
        self.assertEqual(agent._rng.getstate(), before)

    def test_constant_td_is_identical_to_original_q_learning(self):
        original = QLearningAgent(alpha=0.2, epsilon=0.3, seed=8)
        control = EpisodicControlAgent(target="td", step_decay=0, alpha=0.2, epsilon=0.3, seed=8)
        for _ in range(10):
            self.assertEqual(original.act(S0), control.act(S0))
            original.update_episode(EPISODE)
            control.update_episode(EPISODE)
            self.assertEqual(original.q_values(S0), control.q_values(S0))
            self.assertEqual(original.q_values(S1), control.q_values(S1))

    def test_invalid_episode_does_not_partially_update(self):
        agent = EpisodicControlAgent(target="mc", step_decay=0.6, alpha=0.5, epsilon=0)
        with self.assertRaises(ValueError):
            agent.update_episode((EPISODE[0], replace(EPISODE[1], reward=float("nan"))))
        self.assertEqual(agent.table_size, 0)
        self.assertEqual(agent.visit_counts(S0), (0, 0, 0))

    def test_checkpoint_restores_counts_values_and_future_training(self):
        agent = EpisodicControlAgent(target="mc", step_decay=0.6, alpha=0.5, epsilon=0.2, seed=9)
        agent.update_episode(EPISODE)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "agent.json"
            agent.save(path)
            loaded = EpisodicControlAgent.load(path)
            with self.assertRaises(ValueError):
                QLearningAgent.load(path)
            self.assertEqual(loaded.visit_counts(S0), agent.visit_counts(S0))
            self.assertEqual(
                [loaded.act(S0) for _ in range(20)], [agent.act(S0) for _ in range(20)]
            )
            loaded.update_episode(EPISODE)
            agent.update_episode(EPISODE)
            self.assertEqual(loaded.q_values(S0), agent.q_values(S0))
            self.assertEqual(loaded.visit_counts(S0), agent.visit_counts(S0))

    def test_invalid_modes_are_rejected(self):
        for target, power in (("other", 0), ("mc", -1), ("td", float("nan")), ("mc", True)):
            with self.assertRaises(ValueError):
                EpisodicControlAgent(target=target, step_decay=power, alpha=0.5, epsilon=0)


if __name__ == "__main__":
    unittest.main()
