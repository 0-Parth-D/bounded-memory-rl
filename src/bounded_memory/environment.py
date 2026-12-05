"""Gymnasium `MemoryEnv` combining seeded fact streams with memory operations and scoring.

One episode = `stream_length` (8) decisions, one per incoming fact. Reward is 0
until the last decision, then quiz accuracy. No truncation. The stream and quiz
come from `generate_episode(config, seed=...)` before any action is taken, so
they never depend on the agent's actions or exploration RNG.

Only the public observation tuple is returned from reset/step. The completed
`EpisodeTrace` (quiz, outcomes, write provenance) is placed in
`info["episode_trace"]` at termination for post-episode code only.
"""

from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from bounded_memory.config import EnvironmentConfig
from bounded_memory.contracts import EpisodeTrace, Observation, Transition, validate_trace
from bounded_memory.memory import (
    EMPTY,
    EMPTY_SLOTS,
    Slots,
    accuracy,
    apply_action,
    score_quiz,
    slots_observation_part,
)
from bounded_memory.stream import QUERYABLE_KEYS, GeneratedEpisode, generate_episode


class MemoryEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: Optional[EnvironmentConfig] = None) -> None:
        self.config = EnvironmentConfig() if config is None else config
        if self.config.memory_slots != 2:
            raise ValueError("MemoryEnv implements the agreed two-slot contract")
        self.context = self.config.setting == "context"
        cap = self.config.count_cap
        key_version = [spaces.Discrete(5, start=-1), spaces.Discrete(3, start=-1)]
        parts = key_version * 3 + [spaces.Discrete(self.config.stream_length + 1)]
        if self.context:
            parts += [spaces.Discrete(cap + 1)] * 3
        self.observation_space = spaces.Tuple(parts)
        self.action_space = spaces.Discrete(3)
        self._episode: Optional[GeneratedEpisode] = None

    # -- helpers -----------------------------------------------------------
    def _count_fact(self, index: int) -> None:
        key = self._episode.facts[index].key
        if key in QUERYABLE_KEYS:
            self._counts[key] = min(self._counts[key] + 1, self.config.count_cap)

    def _observation(self) -> Observation:
        length = self.config.stream_length
        if self._index < length:
            fact = self._episode.facts[self._index]
            incoming: Tuple[int, ...] = (fact.key, fact.version)
        else:
            incoming = (EMPTY, EMPTY)
        observation = incoming + slots_observation_part(self._slots) + (length - self._index,)
        if self.context:
            observation += tuple(self._counts)
        return observation

    # -- gymnasium API -----------------------------------------------------
    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Observation, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is None:  # still reproducible from gymnasium's own seeding
            seed = int(self.np_random.integers(0, 2**63 - 1))
        self._episode = generate_episode(self.config, seed=seed)
        self._index = 0
        self._slots: Slots = EMPTY_SLOTS
        self._counts: List[int] = [0, 0, 0]
        self._rows: List[Transition] = []
        self._count_fact(0)
        return self._observation(), {}

    def step(self, action: int) -> Tuple[Observation, float, bool, bool, Dict[str, Any]]:
        if self._episode is None or self._index >= self.config.stream_length:
            raise RuntimeError("Call reset() before step(); the episode has terminated")
        if isinstance(action, np.integer):
            action = int(action)
        observation = self._observation()
        fact = self._episode.facts[self._index]
        self._slots = apply_action(self._slots, fact, action, self._index)
        self._index += 1
        terminated = self._index == self.config.stream_length
        if not terminated:
            self._count_fact(self._index)
        info: Dict[str, Any] = {}
        reward = 0.0
        if terminated:
            latest = {f.key: (f.version, f.value) for f in self._episode.ground_truth}
            outcomes, steps = score_quiz(self._slots, latest, self._episode.quiz_keys)
            reward = accuracy(outcomes)
        next_observation = self._observation()
        self._rows.append(Transition(observation, action, reward, next_observation, terminated))
        if terminated:
            trace = EpisodeTrace(
                self.config.setting, tuple(self._rows), self._episode.quiz_keys, outcomes, steps
            )
            validate_trace(trace)
            info["episode_trace"] = trace
        return next_observation, reward, terminated, False, info


def make_environment(config: EnvironmentConfig) -> MemoryEnv:
    """Factory for the runner: `--environment-factory bounded_memory.environment:make_environment`."""
    return MemoryEnv(config)
