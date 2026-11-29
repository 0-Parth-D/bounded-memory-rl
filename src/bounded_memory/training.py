"""Complete-episode collection, reward transformation, and greedy evaluation.

Factories and shared protocols keep this independent of the real environment
and hindsight implementation. Factories return a fresh environment per episode.
"""

from dataclasses import dataclass
from typing import Callable, Iterable, Tuple

from bounded_memory.contracts import (
    Environment, EpisodeTrace, Learner, RewardTransform, Transition,
    identity_rewards, validate_reward_transform, validate_trace,
)

EnvironmentFactory = Callable[[], Environment]


@dataclass(frozen=True)
class EpisodeMetrics:
    seed: int
    steps: int
    episode_return: float
    accuracy: float
    missing_rate: float
    stale_rate: float


def _seed(seed: int) -> None:
    if type(seed) is not int or seed < 0:
        raise ValueError("Episode seeds must be nonnegative integers")


def _step_limit(max_steps: int) -> None:
    if type(max_steps) is not int or max_steps <= 0:
        raise ValueError("max_steps must be a positive integer")


def collect_episode(environment: Environment, agent: Learner, *, seed: int,
                    explore: bool, max_steps: int = 1000) -> EpisodeTrace:
    """Collect and validate an original terminal-reward episode; never learn.

    Only observations reach action selection. Terminal info must contain an
    EpisodeTrace whose transitions exactly match what the collector observed.
    A truncated or incomplete episode is rejected, not trained on as terminal.
    The caller owns the passed environment and is responsible for closing it.
    """
    _seed(seed)
    _step_limit(max_steps)
    observation, _ = environment.reset(seed=seed)
    collected = []
    for _ in range(max_steps):
        action = agent.act(observation, explore=explore)
        next_observation, reward, terminated, truncated, info = environment.step(action)
        if type(terminated) is not bool or type(truncated) is not bool:
            raise ValueError("Environment termination flags must be booleans")
        if truncated:
            raise ValueError("Truncated episodes cannot be used as complete episodes")
        collected.append(Transition(observation, action, reward, next_observation, terminated))
        if terminated:
            trace = info.get("episode_trace")
            if not isinstance(trace, EpisodeTrace):
                raise ValueError('Terminal info must contain EpisodeTrace at "episode_trace"')
            validate_trace(trace)
            if trace.transitions != tuple(collected):
                raise ValueError("Exported trace differs from the collected transitions")
            return trace
        observation = next_observation
    raise ValueError("Episode did not terminate within max_steps")


def _metrics(trace: EpisodeTrace, seed: int) -> EpisodeMetrics:
    count = len(trace.quiz_keys)
    return EpisodeMetrics(
        seed=seed, steps=len(trace.transitions),
        episode_return=float(sum(row.reward for row in trace.transitions)),
        accuracy=trace.question_outcomes.count("correct") / count,
        missing_rate=trace.question_outcomes.count("missing") / count,
        stale_rate=trace.question_outcomes.count("stale") / count,
    )


def _collect(environment_factory: EnvironmentFactory, agent: Learner, *, seed: int,
             explore: bool, max_steps: int) -> EpisodeTrace:
    environment = environment_factory()
    try:
        return collect_episode(environment, agent, seed=seed, explore=explore, max_steps=max_steps)
    finally:
        close = getattr(environment, "close", None)
        if close is not None:
            close()


def train(agent: Learner, environment_factory: EnvironmentFactory,
          episode_seeds: Iterable[int], *, reward_transform: RewardTransform = identity_rewards,
          max_steps: int = 1000) -> Tuple[EpisodeMetrics, ...]:
    """Collect -> transform -> validate -> update once for each complete episode.

    Metrics always use original quiz outcomes and terminal reward. The callback
    receives post-episode metadata; the learner receives only transitions.
    Earlier completed episodes remain learned if a later episode fails.
    """
    _step_limit(max_steps)
    results = []
    for seed in episode_seeds:
        _seed(seed)
        trace = _collect(environment_factory, agent, seed=seed, explore=True, max_steps=max_steps)
        transformed = tuple(reward_transform(trace))
        validate_reward_transform(trace, transformed)
        agent.update_episode(transformed)
        results.append(_metrics(trace, seed))
    return tuple(results)


def evaluate(agent: Learner, environment_factory: EnvironmentFactory,
             episode_seeds: Iterable[int], *, max_steps: int = 1000) -> Tuple[EpisodeMetrics, ...]:
    """Greedy rollouts with no reward transform, update, or epsilon changes.

    Use held-out seeds supplied by the caller. With QLearningAgent, these
    rollouts also leave the Q-table and action RNG state unchanged.
    """
    _step_limit(max_steps)
    results = []
    for seed in episode_seeds:
        _seed(seed)
        trace = _collect(environment_factory, agent, seed=seed, explore=False, max_steps=max_steps)
        results.append(_metrics(trace, seed))
    return tuple(results)
