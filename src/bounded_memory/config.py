"""Starting environment settings taken from the team's project proposal."""

import math
from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class EnvironmentConfig:
    setting: str = "fixed"
    memory_slots: int = 2
    stream_length: int = 8
    quiz_questions: int = 4
    values_per_key: int = 3
    distractor_probability: float = 0.3
    update_probability: float = 0.3
    repetition_probability: float = 0.4
    fixed_query_probabilities: Tuple[float, float, float] = (0.6, 0.3, 0.1)
    hot_key_probability: float = 0.6
    other_key_probability: float = 0.2
    count_cap: int = 2

    def __post_init__(self) -> None:
        if self.setting not in ("fixed", "context"):
            raise ValueError("setting must be 'fixed' or 'context'")
        for name, minimum in (
            ("memory_slots", 1),
            ("stream_length", 3),
            ("quiz_questions", 1),
            ("values_per_key", 2),
            ("count_cap", 1),
        ):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if (
            not isinstance(self.fixed_query_probabilities, tuple)
            or len(self.fixed_query_probabilities) != 3
        ):
            raise ValueError("fixed_query_probabilities must be a three-element tuple")
        groups = (
            (self.distractor_probability, self.update_probability, self.repetition_probability),
            self.fixed_query_probabilities,
            (self.hot_key_probability, self.other_key_probability, self.other_key_probability),
        )
        for probabilities in groups:
            if any(
                isinstance(p, bool)
                or not isinstance(p, (int, float))
                or not math.isfinite(p)
                or not 0 <= p <= 1
                for p in probabilities
            ):
                raise ValueError("Probabilities must be finite numbers in [0, 1]")
            if not math.isclose(sum(probabilities), 1, rel_tol=0, abs_tol=1e-12):
                raise ValueError("Each probability distribution must sum to one")
