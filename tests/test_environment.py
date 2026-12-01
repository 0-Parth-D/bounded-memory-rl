import random
import unittest

from bounded_memory.config import EnvironmentConfig
from bounded_memory.contracts import EpisodeTrace, validate_trace
from bounded_memory.environment import MemoryEnv, make_environment
from bounded_memory.stream import generate_episode

FIXED = EnvironmentConfig(setting="fixed")
CONTEXT = EnvironmentConfig(setting="context")


def rollout(env, seed, actions):
    observations = [env.reset(seed=seed)[0]]
    for action in actions:
        observation, reward, terminated, truncated, info = env.step(action)
        observations.append(observation)
        assert not truncated
    return observations, reward, terminated, info


class MemoryEnvTests(unittest.TestCase):
    def test_random_rollouts_produce_valid_traces(self):
        rng = random.Random(0)
        for config in (FIXED, CONTEXT):
            env = make_environment(config)
            for seed in range(200):
                actions = [rng.randrange(3) for _ in range(8)]
                observations, reward, terminated, info = rollout(env, seed, actions)
                self.assertTrue(terminated)
                trace = info["episode_trace"]
                self.assertIsInstance(trace, EpisodeTrace)
                validate_trace(trace)
                self.assertEqual(reward, trace.question_outcomes.count("correct") / 4)
                self.assertTrue(all(type(v) is int for o in observations for v in o))
                self.assertTrue(all(o in env.observation_space for o in observations))

    def test_stream_does_not_depend_on_actions(self):
        env = MemoryEnv(CONTEXT)
        skip, _, _, info_a = rollout(env, 9, [0] * 8)
        write, _, _, info_b = rollout(env, 9, [1, 2, 1, 2, 1, 2, 1, 2])
        self.assertEqual([o[:2] for o in skip], [o[:2] for o in write])
        self.assertEqual([o[7:] for o in skip], [o[7:] for o in write])
        self.assertEqual(info_a["episode_trace"].quiz_keys, info_b["episode_trace"].quiz_keys)

    def test_observation_matches_stream_and_counts(self):
        env = MemoryEnv(CONTEXT)
        episode = generate_episode(CONTEXT, seed=5)
        observations, _, _, _ = rollout(env, 5, [0] * 8)
        counts = [0, 0, 0]
        for index, fact in enumerate(episode.facts):
            if fact.key < 3:
                counts[fact.key] = min(counts[fact.key] + 1, 2)
            self.assertEqual(observations[index][:2], (fact.key, fact.version))
            self.assertEqual(observations[index][6], 8 - index)
            self.assertEqual(observations[index][7:], tuple(counts))
        terminal = observations[-1]
        self.assertEqual(terminal[:2] + (terminal[6],), (-1, -1, 0))
        self.assertEqual(terminal[7:], tuple(counts))

    def test_skip_everything_answers_nothing(self):
        observations, reward, _, info = rollout(MemoryEnv(FIXED), 3, [0] * 8)
        self.assertEqual(reward, 0.0)
        self.assertEqual(set(info["episode_trace"].question_outcomes), {"missing"})
        self.assertEqual(len(observations[0]), 7)

    def test_reward_only_at_end_and_step_after_end_rejected(self):
        env = MemoryEnv(FIXED)
        env.reset(seed=1)
        for _ in range(7):
            _, reward, terminated, _, info = env.step(1)
            self.assertEqual((reward, terminated, info), (0.0, False, {}))
        env.step(1)
        with self.assertRaises(RuntimeError):
            env.step(0)

    def test_gymnasium_env_checker(self):
        from gymnasium.utils.env_checker import check_env

        check_env(MemoryEnv(CONTEXT), skip_render_check=True)


if __name__ == "__main__":
    unittest.main()
