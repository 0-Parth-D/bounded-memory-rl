"""Starting environment settings taken from the team's project proposal."""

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
