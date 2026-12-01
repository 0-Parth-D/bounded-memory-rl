"""Generator invariants and controlled distribution checks; no policy needed."""

import json
import random
import unittest
from collections import Counter
from dataclasses import FrozenInstanceError, replace

from bounded_memory.config import EnvironmentConfig
from bounded_memory.stream import Fact, generate_episode


class StreamTests(unittest.TestCase):
    def test_same_seed_reproduces_complete_episode_in_both_settings(self):
        for setting in ("fixed", "context"):
            config = EnvironmentConfig(setting=setting)
            self.assertEqual(generate_episode(config, seed=42), generate_episode(config, seed=42))
            self.assertNotEqual(
                generate_episode(config, seed=42), generate_episode(config, seed=43)
            )

    def test_generation_neither_consumes_nor_depends_on_other_rngs(self):
        before = random.getstate()
        config = EnvironmentConfig(setting="context")
        episode = generate_episode(config, seed=5)
        policy_rng = random.Random(22)
        for _ in range(100):
            policy_rng.randrange(3)
        self.assertEqual(generate_episode(config, seed=5), episode)
        self.assertEqual(random.getstate(), before)

    def test_independent_quiz_and_fact_rngs(self):
        config = EnvironmentConfig(setting="context")
        base = generate_episode(config, seed=9)
        longer_quiz = generate_episode(replace(config, quiz_questions=20), seed=9)
        longer_stream = generate_episode(replace(config, stream_length=30), seed=9)
        self.assertEqual(base.facts, longer_quiz.facts)
        self.assertEqual(base.quiz_keys, longer_quiz.quiz_keys[:4])
        self.assertEqual(base.quiz_keys, longer_stream.quiz_keys)
        self.assertEqual(base.hot_key, longer_stream.hot_key)

    def test_stream_rules_and_ground_truth_across_seeds(self):
        for setting in ("fixed", "context"):
            for seed in range(100):
                episode = generate_episode(
                    EnvironmentConfig(setting=setting, stream_length=30), seed=seed
                )
                self.assertEqual(len(episode.facts), 30)
                self.assertEqual(set(f.key for f in episode.facts[:3]), {0, 1, 2})
                self.assertEqual(episode.event_types[:3], ("introduction",) * 3)
                latest = {}
                for fact, event in zip(episode.facts, episode.event_types):
                    self.assertIn(fact.value, range(3))
                    if event == "introduction":
                        self.assertNotIn(fact.key, latest)
                        self.assertEqual(fact.version, 0)
                        latest[fact.key] = fact
                    elif event == "update":
                        self.assertEqual(latest[fact.key].version, 0)
                        self.assertEqual(fact.version, 1)
                        self.assertNotEqual(fact.value, latest[fact.key].value)
                        latest[fact.key] = fact
                    elif event == "repetition":
                        self.assertEqual(fact, latest[fact.key])
                    else:
                        self.assertEqual((event, fact.key, fact.version), ("distractor", 3, 0))
                self.assertEqual(episode.ground_truth, tuple(latest[key] for key in range(3)))
                self.assertTrue(all(key in (0, 1, 2) for key in episode.quiz_keys))

    def test_update_exhaustion_falls_back_to_repetitions(self):
        config = EnvironmentConfig(
            stream_length=12,
            distractor_probability=0,
            update_probability=1,
            repetition_probability=0,
        )
        episode = generate_episode(config, seed=7)
        self.assertEqual(episode.event_types[3:6], ("update",) * 3)
        self.assertEqual(episode.event_types[6:], ("repetition",) * 6)
        self.assertEqual({fact.key for fact in episode.facts[3:6]}, {0, 1, 2})

    def test_distractor_only_and_minimum_stream(self):
        config = EnvironmentConfig(
            distractor_probability=1, update_probability=0, repetition_probability=0
        )
        episode = generate_episode(config, seed=0)
        self.assertEqual(episode.event_types[3:], ("distractor",) * 5)
        self.assertEqual(len(generate_episode(replace(config, stream_length=3), seed=0).facts), 3)

    def test_two_value_updates_always_flip_values(self):
        config = EnvironmentConfig(
            values_per_key=2,
            distractor_probability=0,
            update_probability=1,
            repetition_probability=0,
        )
        episode = generate_episode(config, seed=0)
        initial = {fact.key: fact.value for fact in episode.facts[:3]}
        for fact in episode.ground_truth:
            self.assertEqual(fact.value, 1 - initial[fact.key])

    def test_quiz_sampling_is_with_replacement_and_respects_probabilities(self):
        config = EnvironmentConfig(fixed_query_probabilities=(1, 0, 0))
        episode = generate_episode(config, seed=0)
        self.assertEqual(episode.quiz_keys, (0, 0, 0, 0))
        self.assertIsNone(episode.hot_key)

    def test_context_hot_key_controls_quiz_and_repetition_weights(self):
        config = EnvironmentConfig(
            setting="context",
            hot_key_probability=1,
            other_key_probability=0,
            distractor_probability=0,
            update_probability=0,
            repetition_probability=1,
        )
        for seed in range(20):
            episode = generate_episode(config, seed=seed)
            self.assertEqual(set(episode.quiz_keys), {episode.hot_key})
            self.assertEqual({fact.key for fact in episode.facts[3:]}, {episode.hot_key})

    def test_fixed_quiz_prior_does_not_change_uniform_repetition_rule(self):
        config = EnvironmentConfig(
            fixed_query_probabilities=(1, 0, 0),
            stream_length=3003,
            distractor_probability=0,
            update_probability=0,
            repetition_probability=1,
        )
        episode = generate_episode(config, seed=14)
        counts = Counter(fact.key for fact in episode.facts[3:])
        for key in range(3):
            self.assertLess(abs(counts[key] / 3000 - 1 / 3), 0.06)

    def test_context_sampling_frequencies_with_broad_tolerances(self):
        hot_keys = Counter()
        hot_repetitions = 0
        hot_questions = 0
        config = EnvironmentConfig(
            setting="context",
            distractor_probability=0,
            update_probability=0,
            repetition_probability=1,
        )
        for seed in range(600):
            episode = generate_episode(config, seed=seed)
            hot_keys[episode.hot_key] += 1
            hot_repetitions += sum(fact.key == episode.hot_key for fact in episode.facts[3:])
            hot_questions += episode.quiz_keys.count(episode.hot_key)
        for key in range(3):
            self.assertLess(abs(hot_keys[key] / 600 - 1 / 3), 0.08)
        self.assertLess(abs(hot_repetitions / 3000 - 0.6), 0.06)
        self.assertLess(abs(hot_questions / 2400 - 0.6), 0.06)

    def test_episode_is_immutable_and_serializable(self):
        episode = generate_episode(EnvironmentConfig(), seed=1)
        payload = json.loads(json.dumps(episode.to_dict()))
        self.assertEqual(payload["ground_truth"][0]["key"], 0)
        self.assertEqual(payload["generator_version"], 1)
        with self.assertRaises(FrozenInstanceError):
            episode.facts[0].value = 100
        self.assertIsInstance(episode.ground_truth[0], Fact)

    def test_invalid_configuration_and_seeds_are_rejected(self):
        bad_configs = (
            {"setting": "other"},
            {"stream_length": 2},
            {"quiz_questions": 0},
            {"values_per_key": 1},
            {"memory_slots": True},
            {"count_cap": 0},
            {"update_probability": -1},
            {"distractor_probability": float("nan")},
            {"repetition_probability": 0.5},
            {"hot_key_probability": 0.7},
            {"fixed_query_probabilities": (0.5, 0.5)},
            {"fixed_query_probabilities": (True, 0, 0)},
        )
        for kwargs in bad_configs:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                EnvironmentConfig(**kwargs)
        for seed in (-1, True, 1.1):
            with self.assertRaises(ValueError):
                generate_episode(EnvironmentConfig(), seed=seed)


if __name__ == "__main__":
    unittest.main()
