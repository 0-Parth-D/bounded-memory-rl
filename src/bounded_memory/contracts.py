"""Shared boundaries for independently implemented environment and learning code.

Policy/learner interfaces contain no quiz or provenance metadata. EpisodeTrace is
for post-episode training and evaluation only. The JSON schema is version 1.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol, Sequence, Tuple, Union

Observation = Tuple[int, ...]
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Transition:
    observation: Observation
    action: int
    reward: float
    next_observation: Observation
    terminated: bool


@dataclass(frozen=True)
class EpisodeTrace:
    setting: str
    transitions: Tuple[Transition, ...]
    quiz_keys: Tuple[int, ...]
    question_outcomes: Tuple[str, ...]
    correct_write_steps: Tuple[Optional[int], ...]
    schema_version: int = SCHEMA_VERSION


class Policy(Protocol):
    def reset(self) -> None: ...

    def act(self, observation: Observation) -> int: ...


class Learner(Protocol):
    def act(self, observation: Observation, explore: bool = True) -> int: ...

    def update_episode(self, transitions: Sequence[Transition]) -> None: ...


class RewardTransform(Protocol):
    def __call__(self, trace: EpisodeTrace) -> Sequence[Transition]: ...


class Environment(Protocol):
    def reset(self, *, seed: Optional[int] = None) -> Tuple[Observation, Mapping[str, Any]]: ...

    def step(self, action: int) -> Tuple[Observation, float, bool, bool, Mapping[str, Any]]: ...


def _validate_observation(observation: Observation, setting: str) -> None:
    size = 7 if setting == "fixed" else 10
    if not isinstance(observation, tuple) or len(observation) != size:
        raise ValueError("Observation must be a tuple of the agreed length")
    if any(type(value) is not int for value in observation):
        raise ValueError("Observation entries must be integers")
    for offset in (0, 2, 4):
        key, version = observation[offset : offset + 2]
        if (key, version) != (-1, -1) and not (key in range(4) and version in (0, 1)):
            raise ValueError("Invalid key/version pair")
    if observation[6] < 0 or ((observation[0] == -1) != (observation[6] == 0)):
        raise ValueError("Terminal marker and remaining decisions disagree")
    if setting == "context" and any(value not in (0, 1, 2) for value in observation[7:]):
        raise ValueError("Context counts must be capped at two")


def validate_trace(trace: EpisodeTrace) -> None:
    """Check original terminal-reward records at the module boundary."""
    if trace.schema_version != SCHEMA_VERSION or trace.setting not in ("fixed", "context"):
        raise ValueError("Unsupported schema version or setting")
    if not trace.transitions or not trace.quiz_keys:
        raise ValueError("A complete trace needs transitions and quiz questions")
    if not (len(trace.quiz_keys) == len(trace.question_outcomes) == len(trace.correct_write_steps)):
        raise ValueError("Quiz metadata lengths differ")
    if any(type(key) is not int or key not in range(3) for key in trace.quiz_keys):
        raise ValueError("Quiz keys must be A, B, or C")
    writers = [None, None]
    for index, transition in enumerate(trace.transitions):
        _validate_observation(transition.observation, trace.setting)
        _validate_observation(transition.next_observation, trace.setting)
        if type(transition.action) is not int or transition.action not in (0, 1, 2):
            raise ValueError("Invalid action")
        if not isinstance(transition.reward, (int, float)) or not math.isfinite(transition.reward):
            raise ValueError("Reward must be finite")
        final = index == len(trace.transitions) - 1
        if type(transition.terminated) is not bool or transition.terminated != final:
            raise ValueError("Only the last transition may terminate")
        if transition.observation[6] != len(trace.transitions) - index:
            raise ValueError("Remaining-decision counter is inconsistent")
        if transition.next_observation[6] != len(trace.transitions) - index - 1:
            raise ValueError("Next decision counter is inconsistent")
        if not final and transition.next_observation != trace.transitions[index + 1].observation:
            raise ValueError("Transitions do not form a continuous episode")
        if not final and transition.reward != 0:
            raise ValueError("Original traces must use terminal rewards")
        expected_slots = list(transition.observation[2:6])
        if transition.action:
            destination = transition.action - 1
            other = 1 - destination
            if expected_slots[2 * other] == transition.observation[0]:
                expected_slots[2 * other : 2 * other + 2] = [-1, -1]
            expected_slots[2 * destination : 2 * destination + 2] = transition.observation[:2]
        if tuple(expected_slots) != transition.next_observation[2:6]:
            raise ValueError("Memory change does not match the action")
        # Track writes by slot so successful questions cannot point at evicted writes.
        if transition.action:
            slot = transition.action - 1
            other = 1 - slot
            if transition.observation[2 + 2 * other] == transition.observation[0]:
                writers[other] = None
            writers[slot] = index
    final_observation = trace.transitions[-1].next_observation
    for key, outcome, write in zip(
        trace.quiz_keys, trace.question_outcomes, trace.correct_write_steps
    ):
        if outcome not in ("correct", "missing", "stale"):
            raise ValueError("Unknown question outcome")
        if outcome != "correct":
            if write is not None:
                raise ValueError("Incorrect answers cannot receive write credit")
            continue
        if type(write) is not int or write not in range(len(trace.transitions)):
            raise ValueError("Correct answers need a valid write index")
        surviving = [writers[slot] for slot in (0, 1) if final_observation[2 + 2 * slot] == key]
        if write not in surviving or trace.transitions[write].observation[0] != key:
            raise ValueError("Credit must identify the surviving write for the queried key")
    accuracy = trace.question_outcomes.count("correct") / len(trace.quiz_keys)
    if not math.isclose(trace.transitions[-1].reward, accuracy, abs_tol=1e-12):
        raise ValueError("Terminal reward must equal quiz accuracy")


def load_trace(path: Union[str, Path]) -> EpisodeTrace:
    """Load and validate version-1 JSON, converting observations to hashable tuples."""
    data = json.loads(Path(path).read_text())
    transitions = tuple(
        Transition(
            observation=tuple(row["observation"]),
            action=row["action"],
            reward=row["reward"],
            next_observation=tuple(row["next_observation"]),
            terminated=row["terminated"],
        )
        for row in data["transitions"]
    )
    trace = EpisodeTrace(
        setting=data["setting"],
        transitions=transitions,
        quiz_keys=tuple(data["quiz_keys"]),
        question_outcomes=tuple(data["question_outcomes"]),
        correct_write_steps=tuple(data["correct_write_steps"]),
        schema_version=data["schema_version"],
    )
    validate_trace(trace)
    return trace


def identity_rewards(trace: EpisodeTrace) -> Sequence[Transition]:
    """Default training callback for unmodified terminal rewards."""
    return trace.transitions


def validate_reward_transform(trace: EpisodeTrace, transformed: Sequence[Transition]) -> None:
    """Catch integration errors without implementing the hindsight-credit method."""
    validate_trace(trace)
    if len(transformed) != len(trace.transitions):
        raise ValueError("Reward transforms must preserve episode length")
    for original, updated in zip(trace.transitions, transformed):
        if (
            original.observation,
            original.action,
            original.next_observation,
            original.terminated,
        ) != (updated.observation, updated.action, updated.next_observation, updated.terminated):
            raise ValueError("Reward transforms may change only rewards")
        if not isinstance(updated.reward, (int, float)) or not math.isfinite(updated.reward):
            raise ValueError("Transformed rewards must be finite")
    if not math.isclose(
        sum(row.reward for row in transformed),
        sum(row.reward for row in trace.transitions),
        abs_tol=1e-12,
    ):
        raise ValueError("Reward transforms must conserve episode return")
