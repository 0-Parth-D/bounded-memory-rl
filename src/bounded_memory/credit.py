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
    return tuple(
        replace(transition, reward=reward) for transition, reward in zip(trace.transitions, rewards)
    )


def redistribute_credit_with_loss(trace: EpisodeTrace) -> Tuple[Transition, ...]:
    """Improvement over `redistribute_credit` (a separate, extra method).

    Plain write credit never penalises a step that destroys a useful entry: the
    credit for that entry already went to an earlier write. This variant adds a
    return-conserving "loss debit". Whenever a step removes an entry holding the
    latest version of a key (by overwrite or duplicate clearing) and memory no
    longer holds that latest version afterwards, each quiz question on that key
    moves 1/N from the destroying step to the write that stored the lost entry
    (+1/N there, -1/N at the destroying step). Each loss nets to zero, so the
    total return still equals quiz accuracy.

    Everything is computed from the trace alone: the latest version of a key is
    the highest version among incoming facts, and same version implies same value.
    """
    validate_trace(trace)
    rewards = list(row.reward for row in redistribute_credit(trace))
    share = 1.0 / len(trace.quiz_keys)
    latest = {}
    for row in trace.transitions:
        key, version = row.observation[0], row.observation[1]
        if key != -1:
            latest[key] = max(version, latest.get(key, -1))
    questions = {key: trace.quiz_keys.count(key) for key in set(trace.quiz_keys)}
    writers = [None, None]  # write step of the entry in each slot
    for step, row in enumerate(trace.transitions):
        if not row.action:
            continue
        before, after = row.observation[2:6], row.next_observation[2:6]
        slot, other = row.action - 1, 2 - row.action
        held = [(before[2 * s], before[2 * s + 1], writers[s]) for s in (0, 1)]
        if row.observation[2 + 2 * other] == row.observation[0]:
            writers[other] = None
        writers[slot] = step
        kept = {(after[0], after[1]), (after[2], after[3])}
        for key, version, written in held:
            if (
                key in questions
                and version == latest[key]
                and (key, version) not in kept
                and written is not None
            ):
                rewards[written] += share * questions[key]
                rewards[step] -= share * questions[key]
    return tuple(
        replace(transition, reward=reward) for transition, reward in zip(trace.transitions, rewards)
    )
