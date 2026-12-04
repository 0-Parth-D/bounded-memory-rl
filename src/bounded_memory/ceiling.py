"""Exact Bayes-optimal attainable accuracy, and a planner policy that attains it.

Dynamic programming over the generator's known probabilities (stream.py,
config.py). The state is (decision step, memory contents as key/version pairs,
which keys have been updated, repetition counts per key, introduced keys). In
the context setting the hidden hot key enters only through a Bayesian belief
built from repetition counts: each repetition of key k multiplies the odds that
k is hot by hot/other (0.6/0.2 = 3). Updates, distractors, and introduction
order carry no hot-key information. Values are irrelevant: an entry is correct
iff it holds the key's final version.

Every public observation is a function of the history this DP conditions on,
so its value upper-bounds every non-privileged policy on our observations
(memoryless Q-learning on observation tuples and all baselines), and it is the
exact optimum for history-based policies. `BayesOptimalPolicy` plays the DP
policy using only its own observations; it is a model-based planner that knows
the generator's probabilities, not a learner.
"""

from functools import lru_cache
from typing import Dict, FrozenSet, List, Optional, Tuple

from bounded_memory.config import EnvironmentConfig

KEYS = (0, 1, 2)
DISTRACTOR = 3
Entry = Tuple[int, int]  # (key, version)
Memory = FrozenSet[Entry]


def _store_options(memory: Memory, fact: Entry, slots: int) -> List[Memory]:
    """Distinct memories reachable by writing `fact`; slot identity is irrelevant."""
    same = [entry for entry in memory if entry[0] == fact[0]]
    if same:
        return [memory - frozenset(same) | {fact}]
    if len(memory) < slots:
        return [memory | {fact}]
    return [memory - {victim} | {fact} for victim in sorted(memory)]


class BayesPlanner:
    def __init__(self, config: Optional[EnvironmentConfig] = None):
        self.config = EnvironmentConfig() if config is None else config
        self.context = self.config.setting == "context"
        self.value = lru_cache(maxsize=None)(self._value)

    def key_probs(self, reps: Tuple[int, int, int]) -> Tuple[float, ...]:
        """Posterior-predictive probability of each key, for quiz and repetition draws."""
        config = self.config
        if not self.context:
            return config.fixed_query_probabilities
        ratio = config.hot_key_probability / config.other_key_probability
        weights = [ratio**r for r in reps]
        belief = [w / sum(weights) for w in weights]
        return tuple(
            sum(
                belief[h] * (config.hot_key_probability if k == h else config.other_key_probability)
                for h in KEYS
            )
            for k in KEYS
        )

    def outcomes(self, step, versions, reps, introduced):
        """(probability, fact, versions', reps', introduced') for the fact at `step`."""
        config = self.config
        if step < 3:
            remaining = [k for k in KEYS if k not in introduced]
            return [
                (1 / len(remaining), (k, 0), versions, reps, introduced | {k}) for k in remaining
            ]
        result = [(config.distractor_probability, (DISTRACTOR, 0), versions, reps, introduced)]
        eligible = [k for k in KEYS if versions[k] == 0]
        repeat_mass = config.repetition_probability
        if eligible:
            for k in eligible:
                updated = tuple(1 if i == k else versions[i] for i in KEYS)
                result.append(
                    (config.update_probability / len(eligible), (k, 1), updated, reps, introduced)
                )
        else:
            repeat_mass += config.update_probability
        repetition = (1 / 3, 1 / 3, 1 / 3) if not self.context else self.key_probs(reps)
        for k, p in zip(KEYS, repetition):
            counted = tuple(r + (i == k) for i, r in enumerate(reps))
            result.append((repeat_mass * p, (k, versions[k]), versions, counted, introduced))
        return result

    def _value(self, step, memory, versions, reps, introduced) -> float:
        if step == self.config.stream_length:
            q = self.key_probs(reps)
            return sum(q[k] for k in KEYS if (k, versions[k]) in memory)
        total = 0.0
        for probability, fact, versions2, reps2, intro2 in self.outcomes(
            step, versions, reps, introduced
        ):
            if probability:
                total += probability * max(
                    self.choice_values(step, memory, fact, versions2, reps2, intro2)
                )
        return total

    def choice_values(self, step, memory, fact, versions, reps, introduced) -> List[float]:
        """Values of [skip, store option 1, ...] after observing `fact` at `step`."""
        options = [memory] + _store_options(memory, fact, self.config.memory_slots)
        return [self.value(step + 1, m, versions, reps, introduced) for m in options]

    def optimal(self) -> float:
        return self.value(0, frozenset(), (0, 0, 0), (0, 0, 0), frozenset())


def bayes_optimal(config: Optional[EnvironmentConfig] = None) -> Dict[str, float]:
    planner = BayesPlanner(config)
    return {"setting": planner.config.setting, "optimal_expected_accuracy": planner.optimal()}


class BayesOptimalPolicy:
    """Plays the DP policy (Policy protocol) from its own observations only.

    It reconstructs update status and repetition counts from incoming facts: a
    key's first version-1 arrival is its update, every later queryable arrival
    after introduction is a repetition. Ties prefer skip, then the earliest option.
    """

    def __init__(self, config: Optional[EnvironmentConfig] = None):
        self.planner = BayesPlanner(config)
        self.reset()

    def reset(self) -> None:
        self._versions, self._reps, self._introduced = (0, 0, 0), (0, 0, 0), frozenset()

    def act(self, observation) -> int:
        key, version = observation[0], observation[1]
        if key == -1:
            return 0
        step = self.planner.config.stream_length - observation[6]
        if step < 3:
            self._introduced = self._introduced | {key}
        elif key in KEYS:
            if version == 1 and self._versions[key] == 0:
                self._versions = tuple(1 if i == key else v for i, v in enumerate(self._versions))
            else:
                self._reps = tuple(r + (i == key) for i, r in enumerate(self._reps))
        slots = [(observation[2], observation[3]), (observation[4], observation[5])]
        memory = frozenset(entry for entry in slots if entry[0] != -1)
        fact = (key, version)
        values = self.planner.choice_values(
            step, memory, fact, self._versions, self._reps, self._introduced
        )
        best = max(range(len(values)), key=lambda i: (values[i], -i))
        if best == 0:
            return 0
        target = _store_options(memory, fact, self.planner.config.memory_slots)[best - 1]
        for slot, entry in enumerate(slots):  # update in place
            if entry[0] == key:
                return slot + 1
        for slot, entry in enumerate(slots):  # fill the lowest empty slot
            if entry[0] == -1:
                return slot + 1
        for slot, entry in enumerate(slots):  # evict the entry the plan drops
            if entry not in target:
                return slot + 1
        raise RuntimeError("Planner chose an unreachable memory")


if __name__ == "__main__":
    for setting in ("fixed", "context"):
        print(bayes_optimal(EnvironmentConfig(setting=setting)))
