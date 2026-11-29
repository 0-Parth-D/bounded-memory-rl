"""Sparse tabular Q-learning with chronological, complete-episode updates.

This module consumes public observations and rewards only. It has no dependency
on an environment, quiz metadata, or a particular reward-redistribution method.
"""

import json
import math
from pathlib import Path
import random
from typing import Dict, Optional, Sequence, Tuple, Union

from bounded_memory.contracts import Observation, Transition


def _probability(name: str, value: float, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    if not math.isfinite(value) or not 0 <= value <= 1 or (positive and value == 0):
        raise ValueError(f"{name} must be in {'(0, 1]' if positive else '[0, 1]'}")
    return float(value)


def _observation(value: Observation) -> None:
    if not isinstance(value, tuple) or not value or any(type(item) is not int for item in value):
        raise ValueError("Observations must be nonempty tuples of integers")


class QLearningAgent:
    """Three-action learner; unvisited observations have zero action values.

    Alpha and epsilon are required choices, not tuned defaults. Gamma defaults
    to the project's undiscounted objective. Exploration schedules are managed
    by the caller through ``epsilon``. Training breaks greedy ties randomly;
    evaluation uses the lowest action index and consumes no RNG state.
    """

    def __init__(self, *, alpha: float, epsilon: float, gamma: float = 1.0,
                 seed: Optional[int] = None, rng: Optional[random.Random] = None):
        if seed is not None and rng is not None:
            raise ValueError("Supply either seed or rng, not both")
        self._alpha = _probability("alpha", alpha, positive=True)
        self._gamma = _probability("gamma", gamma)
        self.epsilon = epsilon
        self._rng = rng if rng is not None else random.Random(seed)
        self._q_table: Dict[Observation, list] = {}

    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def gamma(self) -> float:
        return self._gamma

    @property
    def epsilon(self) -> float:
        return self._epsilon

    @epsilon.setter
    def epsilon(self, value: float) -> None:
        self._epsilon = _probability("epsilon", value)

    @property
    def table_size(self) -> int:
        return len(self._q_table)

    def q_values(self, observation: Observation) -> Tuple[float, ...]:
        """Return an immutable snapshot without inserting an unvisited state."""
        _observation(observation)
        return tuple(self._q_table.get(observation, (0.0, 0.0, 0.0)))

    def act(self, observation: Observation, explore: bool = True) -> int:
        values = self.q_values(observation)
        if explore and self._rng.random() < self.epsilon:
            return self._rng.randrange(3)
        best = max(values)
        candidates = [action for action, value in enumerate(values) if value == best]
        return self._rng.choice(candidates) if explore else candidates[0]

    def update_episode(self, transitions: Sequence[Transition]) -> None:
        """Validate then apply one forward pass over a complete episode.

        Rewards may be terminal or redistributed. Do not validate these as an
        original EpisodeTrace: hindsight legitimately changes reward timing.
        """
        if not transitions:
            raise ValueError("Expected a nonempty complete episode")
        for index, row in enumerate(transitions):
            _observation(row.observation)
            _observation(row.next_observation)
            if type(row.action) is not int or row.action not in (0, 1, 2):
                raise ValueError("Action must be 0, 1, or 2")
            if isinstance(row.reward, bool) or not isinstance(row.reward, (int, float)) or not math.isfinite(row.reward):
                raise ValueError("Rewards must be finite numbers")
            final = index == len(transitions) - 1
            if type(row.terminated) is not bool or row.terminated != final:
                raise ValueError("Only the last transition must terminate")
            if not final and row.next_observation != transitions[index + 1].observation:
                raise ValueError("Transitions must form a continuous episode")
        for row in transitions:
            bootstrap = 0.0 if row.terminated else self.gamma * max(self.q_values(row.next_observation))
            values = self._q_table.setdefault(row.observation, [0.0, 0.0, 0.0])
            values[row.action] += self.alpha * (row.reward + bootstrap - values[row.action])

    def save(self, path: Union[str, Path]) -> None:
        """Save values, learning settings, and action RNG state as JSON."""
        payload = {
            "format_version": 1, "alpha": self.alpha, "epsilon": self.epsilon,
            "gamma": self.gamma, "rng_state": self._rng.getstate(),
            "q_table": [{"observation": key, "values": values}
                        for key, values in sorted(self._q_table.items())],
        }
        Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "QLearningAgent":
        """Restore a JSON checkpoint, including reproducible training actions."""
        payload = json.loads(Path(path).read_text())
        if payload["format_version"] != 1:
            raise ValueError("Unsupported Q-learning checkpoint version")
        agent = cls(alpha=payload["alpha"], epsilon=payload["epsilon"], gamma=payload["gamma"])
        for entry in payload["q_table"]:
            observation = tuple(entry["observation"])
            _observation(observation)
            values = entry["values"]
            if len(values) != 3 or any(isinstance(value, bool) or not isinstance(value, (int, float))
                                       or not math.isfinite(value) for value in values):
                raise ValueError("Checkpoint action values must be three finite numbers")
            if observation in agent._q_table:
                raise ValueError("Duplicate observation in checkpoint")
            agent._q_table[observation] = [float(value) for value in values]
        state = payload["rng_state"]
        agent._rng.setstate((state[0], tuple(state[1]), state[2]))
        return agent
