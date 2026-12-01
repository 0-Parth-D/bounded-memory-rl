"""Validation shared by observation-only learners.

Learner keys may have arbitrary lengths; simulator-specific trace validation
remains in contracts.py. Validate complete episodes before changing any values.
"""

import math
from typing import Sequence

from bounded_memory.contracts import Observation, Transition


def validate_probability(name: str, value: float, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    if not math.isfinite(value) or not 0 <= value <= 1 or (positive and value == 0):
        raise ValueError(f"{name} must be in {'(0, 1]' if positive else '[0, 1]'}")
    return float(value)


def validate_observation_key(value: Observation) -> None:
    if not isinstance(value, tuple) or not value or any(type(item) is not int for item in value):
        raise ValueError("Observations must be nonempty tuples of integers")


def validate_learning_episode(transitions: Sequence[Transition]) -> None:
    if not transitions:
        raise ValueError("Expected a nonempty complete episode")
    for index, row in enumerate(transitions):
        validate_observation_key(row.observation)
        validate_observation_key(row.next_observation)
        if type(row.action) is not int or row.action not in (0, 1, 2):
            raise ValueError("Action must be 0, 1, or 2")
        if (
            isinstance(row.reward, bool)
            or not isinstance(row.reward, (int, float))
            or not math.isfinite(row.reward)
        ):
            raise ValueError("Rewards must be finite numbers")
        final = index == len(transitions) - 1
        if type(row.terminated) is not bool or row.terminated != final:
            raise ValueError("Only the last transition must terminate")
        if not final and row.next_observation != transitions[index + 1].observation:
            raise ValueError("Transitions must form a continuous episode")
