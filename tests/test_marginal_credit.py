import random
import unittest

from helpers import build_trace

from bounded_memory.config import EnvironmentConfig
from bounded_memory.contracts import validate_reward_transform
from bounded_memory.environment import make_environment
from bounded_memory.marginal_credit import redistribute_marginal_credit


class MarginalCreditTests(unittest.TestCase):
    def test_redundant_rewrite_gets_zero_but_initial_write_is_credited(self):
        trace = build_trace(
            [(0, 0), (1, 0), (2, 0), (0, 0)], [1, 0, 0, 1], (0, 0, 0, 0), {0: 0, 1: 0, 2: 0}
        )
        self.assertEqual([row.reward for row in redistribute_marginal_credit(trace)], [1, 0, 0, 0])

    def test_destructive_overwrite_is_negative_and_totals_are_preserved(self):
        trace = build_trace([(0, 0), (1, 0), (2, 0)], [1, 2, 1], (0, 0, 1, 2), {0: 0, 1: 0, 2: 0})
        self.assertEqual(
            [row.reward for row in redistribute_marginal_credit(trace)], [0.5, 0.25, -0.25]
        )
        self.assertEqual(
            [row.reward for row in redistribute_marginal_credit(trace, weight=0)],
            [row.reward for row in trace.transitions],
        )
        self.assertEqual(
            [row.reward for row in redistribute_marginal_credit(trace, weight=0.5)],
            [0.25, 0.125, 0.125],
        )

    def test_update_only_credits_the_final_version(self):
        trace = build_trace(
            [(0, 0), (1, 0), (2, 0), (0, 1)], [1, 0, 0, 1], (0, 0, 0, 0), {0: 1, 1: 0, 2: 0}
        )
        self.assertEqual([row.reward for row in redistribute_marginal_credit(trace)], [0, 0, 0, 1])

    def test_real_random_episodes_conserve_returns_and_do_not_mutate_trace(self):
        rng = random.Random(72)
        for setting in ("fixed", "context"):
            for seed in range(100):
                env = make_environment(EnvironmentConfig(setting=setting))
                env.reset(seed=seed)
                for _ in range(8):
                    _, _, _, _, info = env.step(rng.randrange(3))
                trace = info["episode_trace"]
                original = trace.transitions
                for weight in (0, 0.5, 1):
                    result = redistribute_marginal_credit(trace, weight=weight)
                    validate_reward_transform(trace, result)
                self.assertEqual(original, trace.transitions)

    def test_invalid_weight_is_rejected(self):
        for weight in (-1, 2, float("nan"), True):
            with self.assertRaises(ValueError):
                redistribute_marginal_credit(None, weight=weight)


if __name__ == "__main__":
    unittest.main()
