"""Hand-written memory replacement baselines.

Every policy implements the shared `Policy` protocol: `reset()` then
`act(observation) -> int`. It sees only the public observation tuple. It never
receives the quiz, hidden hot key, future facts, or write provenance. Policies
may keep bookkeeping derived from their own past observations and actions
(insertion order, write ages), which `reset()` clears every episode.

Shared rules (docs/implementation_contract.md, "Baseline conventions"):
1. If the incoming key is already stored, write to that slot (update in place).
2. Otherwise prefer the lowest-index empty slot before evicting anything.
3. Deterministic ties: key order A, B, C, D, then lowest slot index. The only
   exception is random replacement's eviction choice.

Decisions on ambiguous points are recorded in docs/baseline_decisions.md.
These are operational policy baselines, not the learner's internal representation.
"""

from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from bounded_memory.contracts import Observation

EMPTY = -1
SKIP = 0
QUERYABLE_KEYS = (0, 1, 2)
DISTRACTOR_KEY = 3


def _parse(observation: Observation) -> Tuple[int, Tuple[int, int]]:
    """Incoming key and the two stored keys (-1 for empty)."""
    if not isinstance(observation, tuple) or len(observation) not in (7, 10):
        raise ValueError("Observation must be a 7- or 10-integer tuple")
    return observation[0], (observation[2], observation[4])


def _matching_slot(incoming: int, stored: Tuple[int, int]) -> Optional[int]:
    for slot in (0, 1):
        if stored[slot] == incoming:
            return slot
    return None


def _empty_slot(stored: Tuple[int, int]) -> Optional[int]:
    for slot in (0, 1):
        if stored[slot] == EMPTY:
            return slot
    return None


class _AlwaysStore:
    """Store every incoming fact; subclasses choose which full slot to evict."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._time = 0

    def act(self, observation: Observation) -> int:
        incoming, stored = _parse(observation)
        if incoming == EMPTY:  # terminal observation: nothing to store
            return SKIP
        matched = _matching_slot(incoming, stored)
        if matched is not None:
            slot, inserted = matched, False
        else:
            empty = _empty_slot(stored)
            slot, inserted = (empty, True) if empty is not None else (self._evict(), True)
        self._record(slot, inserted)
        self._time += 1
        return slot + 1

    def _evict(self) -> int:
        raise NotImplementedError

    def _record(self, slot: int, inserted: bool) -> None:
        pass


class RandomReplacement(_AlwaysStore):
    """Always store; when memory is full, overwrite a uniformly random slot.

    Takes its own seeded `numpy.random.Generator`; record its seed with results.
    `reset()` does not reseed it, so successive episodes draw fresh randomness.
    """

    def __init__(self, rng: np.random.Generator) -> None:
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        self._rng = rng
        super().__init__()

    def _evict(self) -> int:
        return int(self._rng.integers(2))


class FIFO(_AlwaysStore):
    """Always store; when full, evict the earliest inserted entry.

    Updates in place do not refresh insertion age.
    """

    def reset(self) -> None:
        super().reset()
        self._inserted: List[int] = [-1, -1]

    def _evict(self) -> int:
        return 0 if self._inserted[0] <= self._inserted[1] else 1

    def _record(self, slot: int, inserted: bool) -> None:
        if inserted:
            self._inserted[slot] = self._time


class UpdateAwareRecency(_AlwaysStore):
    """Always store; when full, evict the least recently written or updated entry.

    Every write, including an in-place update or an identical repetition,
    refreshes that slot's age.
    """

    def reset(self) -> None:
        super().reset()
        self._written: List[int] = [-1, -1]

    def _evict(self) -> int:
        return 0 if self._written[0] <= self._written[1] else 1

    def _record(self, slot: int, inserted: bool) -> None:
        self._written[slot] = self._time


class _PriorityRule:
    """Update in place; fill empty slots only with positive-priority keys; when
    full, replace the lowest-priority stored key only for strictly higher priority.

    Among stored keys with equal priority, the later key in A, B, C, D order is
    treated as lower, so it is the one evicted.
    """

    def reset(self) -> None:
        pass

    def _priority(self, key: int, observation: Observation) -> float:
        raise NotImplementedError

    def act(self, observation: Observation) -> int:
        incoming, stored = _parse(observation)
        if incoming == EMPTY:
            return SKIP
        matched = _matching_slot(incoming, stored)
        if matched is not None:
            return matched + 1
        incoming_priority = self._priority(incoming, observation)
        if incoming_priority <= 0:
            return SKIP
        empty = _empty_slot(stored)
        if empty is not None:
            return empty + 1
        victim = min(
            (0, 1), key=lambda slot: (self._priority(stored[slot], observation), -stored[slot])
        )
        if incoming_priority > self._priority(stored[victim], observation):
            return victim + 1
        return SKIP


class EstimatedQueryPriority(_PriorityRule):
    """Priority = A/B/C query frequency estimated once from training quizzes; D = 0.

    Call `fit(training_quizzes)` exactly once, on training data only, before
    evaluation. Estimates are frozen afterwards.
    """

    def __init__(self) -> None:
        self._priorities: Optional[Tuple[float, float, float, float]] = None
        self.training_questions = 0

    def fit(self, training_quizzes: Iterable[Sequence[int]]) -> "EstimatedQueryPriority":
        if self._priorities is not None:
            raise RuntimeError("Priority estimates are frozen after the first fit")
        counts = [0, 0, 0]
        for quiz in training_quizzes:
            for key in quiz:
                if type(key) is not int or key not in QUERYABLE_KEYS:
                    raise ValueError("Training quiz keys must be A, B, or C")
                counts[key] += 1
        total = sum(counts)
        if total == 0:
            raise ValueError("fit needs at least one training question")
        self._priorities = (counts[0] / total, counts[1] / total, counts[2] / total, 0.0)
        self.training_questions = total
        return self

    @property
    def priorities(self) -> Optional[Tuple[float, float, float, float]]:
        return self._priorities

    def _priority(self, key: int, observation: Observation) -> float:
        if self._priorities is None:
            raise RuntimeError("Call fit() on training quizzes before acting")
        return self._priorities[key]


class SeenCount(_PriorityRule):
    """Context setting only. Priority = capped appearance count of A/B/C taken
    from observation positions 7..9 (includes the current fact); D = 0, so it is
    always lowest and never fills an empty slot.
    """

    def _priority(self, key: int, observation: Observation) -> float:
        if len(observation) != 10:
            raise ValueError("SeenCount needs context observations with appearance counts")
        return 0 if key == DISTRACTOR_KEY else observation[7 + key]
