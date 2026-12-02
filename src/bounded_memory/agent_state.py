"""Agent-maintained state for observation-only learners (exploratory extension).

The public observation caps key-appearance counts at 2 and mixes updates with
repetitions. Only repetitions carry evidence about the hidden hot key (updates
pick uniformly among not-yet-updated keys). This wrapper lets a learner keep its
own episode bookkeeping, derived solely from the observations it has received,
as the contract already allows for baselines:

- repetition counts per key (arrivals after introduction that are not the
  key's first version-1 arrival), capped at `repetition_cap`;
- which keys have been updated (first version-1 arrival seen).

mode="raw": the key is `observation[:7] + reps + updated` (the public capped
counts are replaced by these features).

mode="rank": keys are relabelled by repetition rank (most repeated first, ties
by key order A, B, C). A priori the keys are exchangeable in the context
setting (the hot key is uniform), so one table entry then serves all key
permutations: the information of "raw" in a table about as small as the public
one. D and empty (-1) keep their codes. Features are listed in rank order.

mode="rank_seen": like "rank", but ties are broken by order of first
appearance instead of key name, so the state is fully invariant to relabelling
A, B, C (also during the introductions, when no key has repeated yet).

The wrapped learner is unchanged; quiz/provenance data still only reach reward
transforms. Actions still refer to physical slots, so slot order is kept.
"""

from dataclasses import replace
from typing import List, Sequence, Tuple

from bounded_memory.contracts import Observation, Transition

KEYS = (0, 1, 2)


class EpisodeTracker:
    def __init__(self, stream_length: int, repetition_cap: int):
        self.stream_length = stream_length
        self.repetition_cap = repetition_cap
        self.reset()

    def reset(self) -> None:
        self.reps = [0, 0, 0]
        self.updated = [0, 0, 0]
        self.first_seen: List[int] = []

    def observe(self, observation: Observation) -> None:
        """Account for the incoming fact; call exactly once per decision."""
        key, version, remaining = observation[0], observation[1], observation[6]
        if key not in KEYS:
            return
        if key not in self.first_seen:
            self.first_seen.append(key)
        step = self.stream_length - remaining
        if step < 3:  # introductions
            return
        if version == 1 and not self.updated[key]:
            self.updated[key] = 1
        else:
            self.reps[key] += 1

    def features(self) -> Tuple[int, ...]:
        return tuple(min(r, self.repetition_cap) for r in self.reps) + tuple(self.updated)

    def order(self, by_appearance: bool = False) -> Tuple[int, ...]:
        """Keys by repetition count (descending); ties by key order or first appearance."""
        if not by_appearance:
            return tuple(sorted(KEYS, key=lambda k: (-self.reps[k], k)))
        seen = self.first_seen + [k for k in KEYS if k not in self.first_seen]
        return tuple(sorted(KEYS, key=lambda k: (-self.reps[k], seen.index(k))))


class AgentStateLearner:
    """Wrap any `Learner` so its table keys include agent-tracked features."""

    def __init__(
        self, learner, *, stream_length: int = 8, repetition_cap: int = 2, mode: str = "raw"
    ):
        if mode not in ("raw", "rank", "rank_seen"):
            raise ValueError("mode must be 'raw', 'rank', or 'rank_seen'")
        self.mode = mode
        self.learner = learner
        self.stream_length = stream_length
        self.repetition_cap = repetition_cap
        self._tracker = EpisodeTracker(stream_length, repetition_cap)

    def __getattr__(self, name):  # epsilon, table_size, save, ...
        return getattr(self.learner, name)

    def __setattr__(self, name, value):
        if name == "epsilon":
            self.learner.epsilon = value
        else:
            object.__setattr__(self, name, value)

    def _augment(self, observation: Observation, tracker: EpisodeTracker) -> Observation:
        if self.mode == "raw":
            return tuple(observation[:7]) + tracker.features()
        order = tracker.order(by_appearance=self.mode == "rank_seen")
        rank = {key: index for index, key in enumerate(order)}
        relabel = lambda key: rank.get(key, key)  # D (3) and empty (-1) unchanged
        base = (
            relabel(observation[0]),
            observation[1],
            relabel(observation[2]),
            observation[3],
            relabel(observation[4]),
            observation[5],
            observation[6],
        )
        reps = tuple(min(tracker.reps[k], tracker.repetition_cap) for k in order)
        return base + reps + tuple(tracker.updated[k] for k in order)

    def act(self, observation: Observation, explore: bool = True) -> int:
        if observation[6] == self.stream_length:
            self._tracker.reset()
        if observation[0] != -1:
            self._tracker.observe(observation)
        return self.learner.act(self._augment(observation, self._tracker), explore=explore)

    def augment_episode(self, transitions: Sequence[Transition]) -> List[Transition]:
        tracker = EpisodeTracker(self.stream_length, self.repetition_cap)
        keys: List[Observation] = []
        for row in transitions:
            tracker.observe(row.observation)
            keys.append(self._augment(row.observation, tracker))
        final = transitions[-1].next_observation
        keys.append(self._augment(final, tracker))
        return [
            replace(row, observation=keys[i], next_observation=keys[i + 1])
            for i, row in enumerate(transitions)
        ]

    def update_episode(self, transitions: Sequence[Transition]) -> None:
        self.learner.update_episode(self.augment_episode(transitions))
