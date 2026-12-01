"""Original-objective episode metrics shared by learners and baselines."""

from dataclasses import dataclass

from bounded_memory.contracts import EpisodeTrace


@dataclass(frozen=True)
class EpisodeMetrics:
    seed: int
    steps: int
    episode_return: float
    accuracy: float
    missing_rate: float
    stale_rate: float


def episode_metrics(trace: EpisodeTrace, seed: int) -> EpisodeMetrics:
    count = len(trace.quiz_keys)
    return EpisodeMetrics(
        seed=seed,
        steps=len(trace.transitions),
        episode_return=float(sum(row.reward for row in trace.transitions)),
        accuracy=trace.question_outcomes.count("correct") / count,
        missing_rate=trace.question_outcomes.count("missing") / count,
        stale_rate=trace.question_outcomes.count("stale") / count,
    )
