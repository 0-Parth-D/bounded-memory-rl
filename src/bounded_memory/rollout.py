"""Roll out observation-only baseline policies in any Gymnasium-style environment.

Does not import Q-learning. Only the observation reaches `policy.act()`; the
terminal `info["episode_trace"]` is read after the episode ends, for metrics.
"""

from typing import Callable, Iterable, Tuple

from bounded_memory.contracts import (
    Environment, EpisodeTrace, Policy, Transition, validate_trace,
)
from bounded_memory.training import EpisodeMetrics

EnvironmentFactory = Callable[[], Environment]


def run_policy_episode(environment: Environment, policy: Policy, *, seed: int,
                       max_steps: int = 1000) -> EpisodeTrace:
    """Reset the policy and environment, act until termination, return the trace.

    Rejects truncation, a missing/invalid terminal trace, or a trace that differs
    from the transitions actually observed. The caller owns `environment`.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if type(max_steps) is not int or max_steps <= 0:
        raise ValueError("max_steps must be a positive integer")
    policy.reset()
    observation, _ = environment.reset(seed=seed)
    collected = []
    for _ in range(max_steps):
        action = policy.act(observation)
        next_observation, reward, terminated, truncated, info = environment.step(action)
        if truncated:
            raise ValueError("Truncated episodes are not complete episodes")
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


def episode_metrics(trace: EpisodeTrace, seed: int) -> EpisodeMetrics:
    """Same per-episode metric record the learner's evaluation produces."""
    count = len(trace.quiz_keys)
    return EpisodeMetrics(
        seed=seed, steps=len(trace.transitions),
        episode_return=float(sum(row.reward for row in trace.transitions)),
        accuracy=trace.question_outcomes.count("correct") / count,
        missing_rate=trace.question_outcomes.count("missing") / count,
        stale_rate=trace.question_outcomes.count("stale") / count,
    )


def evaluate_policy(environment_factory: EnvironmentFactory, policy: Policy,
                    episode_seeds: Iterable[int], *, max_steps: int = 1000
                    ) -> Tuple[EpisodeMetrics, ...]:
    """One fresh environment per seed, closed afterwards; returns per-episode metrics."""
    results = []
    for seed in episode_seeds:
        environment = environment_factory()
        try:
            trace = run_policy_episode(environment, policy, seed=seed, max_steps=max_steps)
        finally:
            close = getattr(environment, "close", None)
            if close is not None:
                close()
        results.append(episode_metrics(trace, seed))
    return tuple(results)
