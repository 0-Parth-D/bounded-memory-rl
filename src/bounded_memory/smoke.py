"""Tiny fake environment for runner checks, NOT the project memory domain.

Every fact is A/version 0; every question asks A. This deliberately omits the
proposal's stream distribution, updates, and priority inference. Its outcomes
must never be used as project results.
"""

from bounded_memory.config import EnvironmentConfig
from bounded_memory.contracts import EpisodeTrace, Transition


class SmokeEnvironment:
    def __init__(self, config: EnvironmentConfig):
        self.config = config

    def _observation(self):
        terminal = self.index == self.config.stream_length
        observation = (
            -1 if terminal else 0,
            -1 if terminal else 0,
            *self.slots,
            self.config.stream_length - self.index,
        )
        if self.config.setting == "context":
            observation += (min(self.index + (not terminal), 2), 0, 0)
        return observation

    def reset(self, *, seed=None):
        self.index = 0
        self.slots = [-1, -1, -1, -1]
        self.writers = [None, None]
        self.rows = []
        return self._observation(), {}

    def step(self, action):
        if self.index >= self.config.stream_length:
            raise ValueError("Smoke episode has already terminated")
        if type(action) is not int or action not in (0, 1, 2):
            raise ValueError("Invalid smoke action")
        observation = self._observation()
        if action:
            slot, other = action - 1, 2 - action
            self.slots[2 * other : 2 * other + 2] = [-1, -1]
            self.writers[other] = None
            self.slots[2 * slot : 2 * slot + 2] = [0, 0]
            self.writers[slot] = self.index
        self.index += 1
        terminated = self.index == self.config.stream_length
        successful_write = next((writer for writer in self.writers if writer is not None), None)
        reward = float(terminated and successful_write is not None)
        next_observation = self._observation()
        self.rows.append(Transition(observation, action, reward, next_observation, terminated))
        info = {}
        if terminated:
            count = self.config.quiz_questions
            info["episode_trace"] = EpisodeTrace(
                self.config.setting,
                tuple(self.rows),
                (0,) * count,
                ("correct" if successful_write is not None else "missing",) * count,
                (successful_write,) * count,
            )
        return next_observation, reward, terminated, False, info


def make_smoke_environment(config: EnvironmentConfig) -> SmokeEnvironment:
    return SmokeEnvironment(config)
