import random
import unittest

from bounded_memory.agent_state import AgentStateLearner, EpisodeTracker
from bounded_memory.ceiling import BayesOptimalPolicy, bayes_optimal
from bounded_memory.config import EnvironmentConfig
from bounded_memory.contracts import Transition
from bounded_memory.environment import make_environment
from bounded_memory.q_learning import QLearningAgent
from bounded_memory.rollout import evaluate_policy, run_policy_episode
from bounded_memory.stream import generate_episode
from bounded_memory.training import collect_episode

FIXED = EnvironmentConfig(setting="fixed")
CONTEXT = EnvironmentConfig(setting="context")


class CeilingTests(unittest.TestCase):
    def test_fixed_optimum_is_top_two_query_mass(self):
        self.assertAlmostEqual(bayes_optimal(FIXED)["optimal_expected_accuracy"], 0.9, places=12)

    def test_context_optimum_value(self):
        value = bayes_optimal(CONTEXT)["optimal_expected_accuracy"]
        self.assertAlmostEqual(value, 0.74135232768, places=9)
        self.assertLess(value, 0.8)  # the known-hot-key reference is not attainable
        self.assertGreater(value, 2 / 3)  # beats any fixed two-key rule

    def test_planner_policy_plays_valid_episodes(self):
        policy = BayesOptimalPolicy(CONTEXT)
        for seed in range(30):
            trace = run_policy_episode(make_environment(CONTEXT), policy, seed=seed)
            self.assertEqual(len(trace.transitions), 8)

    def test_planner_policy_reaches_fixed_optimum(self):
        metrics = evaluate_policy(
            lambda: make_environment(FIXED), BayesOptimalPolicy(FIXED), range(400)
        )
        self.assertEqual({m.stale_rate for m in metrics}, {0.0})
        missing = sum(m.missing_rate for m in metrics) / len(metrics)
        self.assertLess(abs(missing - 0.1), 0.03)  # only C questions are missed


def permute(observation, mapping):
    relabel = lambda key: mapping.get(key, key)
    counts = observation[7:]
    permuted_counts = tuple(counts[mapping_inverse(mapping)[k]] for k in range(3)) if counts else ()
    return (
        relabel(observation[0]),
        observation[1],
        relabel(observation[2]),
        observation[3],
        relabel(observation[4]),
        observation[5],
        observation[6],
    ) + permuted_counts


def mapping_inverse(mapping):
    return {v: k for k, v in mapping.items()}


class AgentStateTests(unittest.TestCase):
    def test_tracker_matches_generator_events(self):
        for seed in range(100):
            episode = generate_episode(CONTEXT, seed=seed)
            tracker = EpisodeTracker(8, repetition_cap=10)
            trace = collect_episode(
                make_environment(CONTEXT),
                QLearningAgent(alpha=0.1, epsilon=1.0, seed=seed),
                seed=seed,
                explore=True,
            )
            for row in trace.transitions:
                tracker.observe(row.observation)
            reps = [0, 0, 0]
            updated = [0, 0, 0]
            for fact, event in zip(episode.facts, episode.event_types):
                if event == "repetition":
                    reps[fact.key] += 1
                elif event == "update":
                    updated[fact.key] = 1
            self.assertEqual((tracker.reps, tracker.updated), (reps, updated))

    def test_rank_seen_state_is_invariant_to_relabelling_keys(self):
        rng = random.Random(0)
        mapping = {0: 2, 1: 0, 2: 1}
        for seed in range(50):
            trace = collect_episode(
                make_environment(CONTEXT),
                QLearningAgent(alpha=0.1, epsilon=1.0, seed=seed),
                seed=seed,
                explore=True,
            )
            relabelled = [
                Transition(
                    permute(r.observation, mapping),
                    r.action,
                    r.reward,
                    permute(r.next_observation, mapping),
                    r.terminated,
                )
                for r in trace.transitions
            ]
            symmetric = AgentStateLearner(QLearningAgent(alpha=0.1, epsilon=0.0), mode="rank_seen")
            original = symmetric.augment_episode(trace.transitions)
            moved = symmetric.augment_episode(relabelled)
            self.assertEqual([r.observation for r in original], [r.observation for r in moved])
            rng.random()

    def test_wrapper_learns_with_augmented_keys_and_forwards_epsilon(self):
        inner = QLearningAgent(alpha=0.5, epsilon=1.0, seed=1)
        agent = AgentStateLearner(inner, mode="raw")
        agent.epsilon = 0.25
        self.assertEqual(inner.epsilon, 0.25)
        trace = collect_episode(make_environment(CONTEXT), agent, seed=3, explore=True)
        agent.update_episode(trace.transitions)
        self.assertTrue(all(len(key) == 13 for key in inner._q_table))
        with self.assertRaises(ValueError):
            AgentStateLearner(inner, mode="other")


if __name__ == "__main__":
    unittest.main()
