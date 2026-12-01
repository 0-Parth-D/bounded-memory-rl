"""Action-independent, seeded synthetic episode generation.

GeneratedEpisode contains privileged simulator data, not a policy observation.
The fact, quiz, and hot-key RNGs are private and separate from agent exploration.
"""

import random
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple

from bounded_memory.config import EnvironmentConfig

QUERYABLE_KEYS = (0, 1, 2)
DISTRACTOR_KEY = 3
GENERATOR_VERSION = 1


@dataclass(frozen=True)
class Fact:
    key: int
    value: int
    version: int


@dataclass(frozen=True)
class GeneratedEpisode:
    seed: int
    config: EnvironmentConfig
    facts: Tuple[Fact, ...]
    event_types: Tuple[str, ...]
    quiz_keys: Tuple[int, ...]
    ground_truth: Tuple[Fact, ...]
    query_probabilities: Tuple[float, ...]
    hot_key: Optional[int]
    generator_version: int = GENERATOR_VERSION

    def to_dict(self) -> Dict[str, Any]:
        """JSON-compatible metadata for a saved episode; includes hidden data."""
        return asdict(self)


def generate_episode(config: EnvironmentConfig, *, seed: int) -> GeneratedEpisode:
    """Sample the entire stream and final quiz before any memory decisions.

    A/B/C are 0/1/2; D is 3. Ground truth is ordered A, B, C. Each queryable
    key has at most one value-changing update. When no key can be updated, an
    update draw falls back to the same repetition rule as a repetition draw.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    root_rng = random.Random(seed)
    fact_rng = random.Random(root_rng.getrandbits(128))
    quiz_rng = random.Random(root_rng.getrandbits(128))
    context_rng = random.Random(root_rng.getrandbits(128))
    hot_key = context_rng.choice(QUERYABLE_KEYS) if config.setting == "context" else None
    query_probabilities = (
        config.fixed_query_probabilities
        if hot_key is None
        else tuple(
            config.hot_key_probability if key == hot_key else config.other_key_probability
            for key in QUERYABLE_KEYS
        )
    )
    repetition_probabilities = (1 / 3, 1 / 3, 1 / 3) if hot_key is None else query_probabilities
    latest: Dict[int, Fact] = {}
    facts = []
    event_types = []
    for key in fact_rng.sample(QUERYABLE_KEYS, k=3):
        fact = Fact(key=key, value=fact_rng.randrange(config.values_per_key), version=0)
        latest[key] = fact
        facts.append(fact)
        event_types.append("introduction")
    for _ in range(config.stream_length - 3):
        draw = fact_rng.random()
        eligible = [key for key in QUERYABLE_KEYS if latest[key].version == 0]
        if draw < config.distractor_probability:
            fact = Fact(DISTRACTOR_KEY, fact_rng.randrange(config.values_per_key), 0)
            event_type = "distractor"
        elif draw < config.distractor_probability + config.update_probability and eligible:
            key = fact_rng.choice(eligible)
            previous = latest[key]
            value = fact_rng.randrange(config.values_per_key - 1)
            if value >= previous.value:
                value += 1
            fact = Fact(key, value, 1)
            latest[key] = fact
            event_type = "update"
        else:
            key = fact_rng.choices(QUERYABLE_KEYS, weights=repetition_probabilities, k=1)[0]
            fact = latest[key]
            event_type = "repetition"
        facts.append(fact)
        event_types.append(event_type)
    quiz_keys = tuple(
        quiz_rng.choices(QUERYABLE_KEYS, weights=query_probabilities, k=config.quiz_questions)
    )
    return GeneratedEpisode(
        seed=seed,
        config=config,
        facts=tuple(facts),
        event_types=tuple(event_types),
        quiz_keys=quiz_keys,
        ground_truth=tuple(latest[key] for key in QUERYABLE_KEYS),
        query_probabilities=query_probabilities,
        hot_key=hot_key,
    )
