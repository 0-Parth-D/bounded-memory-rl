"""Hindsight write credit: a post-episode reward transform.

Each correct quiz answer's 1/N share of the terminal reward is moved to the
transition whose write produced the surviving memory entry used to answer it.
These rewards replace the original ones, so the episode return is unchanged.

Known limitation (by design, discussed in the report): skips that preserved a
useful entry and overwrites that destroyed one receive no direct credit.
"""

from dataclasses import replace
from typing import List, Tuple

from bounded_memory.contracts import EpisodeTrace, Transition, validate_trace


def redistribute_credit(trace: EpisodeTrace) -> Tuple[Transition, ...]:
    """Return new transitions with surviving-write credit; never mutates `trace`.

    Plugs into the training loop's `reward_transform` argument. Observations,
    actions, next observations, and termination flags are copied unchanged.
    """
    validate_trace(trace)
    share = 1.0 / len(trace.quiz_keys)
    rewards: List[float] = [0.0] * len(trace.transitions)
    for outcome, write_step in zip(trace.question_outcomes, trace.correct_write_steps):
        if outcome == "correct":
            rewards[write_step] += share
    return tuple(replace(transition, reward=reward)
                 for transition, reward in zip(trace.transitions, rewards))
