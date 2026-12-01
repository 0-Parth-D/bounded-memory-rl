"""Exploratory marginal retention rewards, computed after an episode.

Let C(memory) be realized quiz accuracy if answered from that memory using final
ground truth. Rewards are C(after)-C(before). Empty initial memory gives C=0,
so they telescope to final quiz accuracy. Redundant rewrites receive no gain.
This is related to potential differences (Ng, Harada & Russell, ICML 1999), but
the potential is privileged/future-dependent relative to policy observations;
no fully observable Q-learning guarantee is claimed for compressed observations.
"""

import math
from dataclasses import replace

from bounded_memory.contracts import validate_reward_transform, validate_trace


def redistribute_marginal_credit(trace, *, weight=1.0):
    if (
        isinstance(weight, bool)
        or not isinstance(weight, (int, float))
        or not math.isfinite(weight)
        or not 0 <= weight <= 1
    ):
        raise ValueError("weight must be a finite number in [0, 1]")
    validate_trace(trace)
    if trace.transitions[0].observation[2:6] != (-1, -1, -1, -1):
        raise ValueError("Marginal retention assumes empty initial memory")
    latest = {}
    for row in trace.transitions:
        key, version = row.observation[:2]
        latest[key] = max(version, latest.get(key, -1))
    counts = {key: trace.quiz_keys.count(key) for key in set(trace.quiz_keys)}

    def score(observation):
        held = {observation[2:4], observation[4:6]}
        return sum(count for key, count in counts.items() if (key, latest[key]) in held) / len(
            trace.quiz_keys
        )

    if not math.isclose(
        score(trace.transitions[-1].next_observation), trace.transitions[-1].reward, abs_tol=1e-12
    ):
        raise ValueError("Final memory score and trace reward disagree")
    result = tuple(
        replace(
            row,
            reward=(1 - weight) * row.reward
            + weight * (score(row.next_observation) - score(row.observation)),
        )
        for row in trace.transitions
    )
    validate_reward_transform(trace, result)
    return result


def redistribute_mixed_marginal_credit(trace):
    return redistribute_marginal_credit(trace, weight=0.5)
