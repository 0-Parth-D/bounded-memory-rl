"""Exploratory TD/Monte Carlo control with per-action learning-rate decay.

Action selection is identical to QLearningAgent. Monte Carlo uses complete
sampled returns under the exploratory behavior policy, without bootstrapping.
It is every-visit, on-policy Monte Carlo control, not a new Q-learning rule.
"""

import json
import math
from pathlib import Path
from typing import Dict, Sequence, Tuple

from bounded_memory.contracts import Observation, Transition
from bounded_memory.q_learning import QLearningAgent
from bounded_memory.validation import validate_learning_episode, validate_observation_key


class EpisodicControlAgent(QLearningAgent):
    def __init__(self, *, target: str, step_decay: float, **kwargs):
        super().__init__(**kwargs)
        if target not in ("td", "mc"):
            raise ValueError("target must be td or mc")
        if (
            isinstance(step_decay, bool)
            or not isinstance(step_decay, (int, float))
            or not math.isfinite(step_decay)
            or not 0 <= step_decay <= 1
        ):
            raise ValueError("step_decay must be a finite number in [0, 1]")
        self.target = target
        self.step_decay = float(step_decay)
        self._visits: Dict[Observation, list] = {}

    def visit_counts(self, observation: Observation) -> Tuple[int, ...]:
        validate_observation_key(observation)
        return tuple(self._visits.get(observation, (0, 0, 0)))

    def update_episode(self, transitions: Sequence[Transition]) -> None:
        validate_learning_episode(transitions)
        returns = [0.0] * len(transitions)
        total = 0.0
        if self.target == "mc":
            for index in reversed(range(len(transitions))):
                total = transitions[index].reward + self.gamma * total
                returns[index] = total
        for index, row in enumerate(transitions):
            values = self._q_table.setdefault(row.observation, [0.0, 0.0, 0.0])
            visits = self._visits.setdefault(row.observation, [0, 0, 0])
            visits[row.action] += 1
            rate = self.alpha / visits[row.action] ** self.step_decay
            if self.target == "mc":
                target = returns[index]
            else:
                target = row.reward + (
                    0 if row.terminated else self.gamma * max(self.q_values(row.next_observation))
                )
            values[row.action] += rate * (target - values[row.action])

    def save(self, path) -> None:
        payload = {
            "format_version": 2,
            "algorithm": "episodic_control",
            "target": self.target,
            "step_decay": self.step_decay,
            "alpha": self.alpha,
            "epsilon": self.epsilon,
            "gamma": self.gamma,
            "rng_state": self._rng.getstate(),
            "q_table": [
                {"observation": key, "values": values, "visits": self._visits[key]}
                for key, values in sorted(self._q_table.items())
            ],
        }
        Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text())
        if payload.get("format_version") != 2 or payload.get("algorithm") != "episodic_control":
            raise ValueError("Not an episodic-control checkpoint")
        agent = cls(
            target=payload["target"],
            step_decay=payload["step_decay"],
            alpha=payload["alpha"],
            epsilon=payload["epsilon"],
            gamma=payload["gamma"],
        )
        for row in payload["q_table"]:
            key, values, visits = tuple(row["observation"]), row["values"], row["visits"]
            validate_observation_key(key)
            if key in agent._q_table or len(values) != 3 or len(visits) != 3:
                raise ValueError("Invalid or duplicate checkpoint row")
            if any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                for v in values
            ):
                raise ValueError("Invalid action values")
            if any(type(v) is not int or v < 0 for v in visits):
                raise ValueError("Invalid visit counters")
            agent._q_table[key], agent._visits[key] = list(values), list(visits)
        state = payload["rng_state"]
        agent._rng.setstate((state[0], tuple(state[1]), state[2]))
        return agent
