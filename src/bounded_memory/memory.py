"""Bounded memory slots, write actions, exact quiz scoring, and write provenance.

Pure functions on explicit data. No stream generator, learner, or environment
imports. Values live in slot entries for scoring only; the policy-facing part
(`slots_observation_part`) exposes keys and versions, never values.

Encodings follow the shared contract: keys A=0, B=1, C=2, D=3; -1 means empty;
actions 0=skip, 1=write slot 0, 2=write slot 1.
"""

from dataclasses import dataclass
from typing import Mapping, Optional, Protocol, Sequence, Tuple

EMPTY = -1
SKIP = 0
ACTIONS = (0, 1, 2)
OUTCOMES = ("correct", "missing", "stale")


class FactLike(Protocol):
    """Anything with key/version/value, e.g. `bounded_memory.stream.Fact`."""
    key: int
    version: int
    value: int


@dataclass(frozen=True)
class SlotEntry:
    key: int
    version: int
    value: int
    write_step: int  # zero-based decision index of the write that stored it


Slot = Optional[SlotEntry]
Slots = Tuple[Slot, Slot]
EMPTY_SLOTS: Slots = (None, None)


def apply_action(slots: Slots, fact: FactLike, action: int, step: int) -> Slots:
    """Return the slots after taking `action` on incoming `fact` at decision `step`.

    Skip leaves memory unchanged. A write replaces the chosen slot; if the other
    slot holds the same key, that copy is cleared so a key is stored at most once.
    Rewriting an identical fact still records the new `write_step`.
    """
    if type(action) is not int or action not in ACTIONS:
        raise ValueError("action must be 0 (skip), 1 (slot 0), or 2 (slot 1)")
    if type(step) is not int or step < 0:
        raise ValueError("step must be a nonnegative integer")
    if len(slots) != 2:
        raise ValueError("memory has exactly two slots")
    if action == SKIP:
        return slots
    destination = action - 1
    other = 1 - destination
    updated = list(slots)
    if updated[other] is not None and updated[other].key == fact.key:
        updated[other] = None
    updated[destination] = SlotEntry(key=fact.key, version=fact.version,
                                     value=fact.value, write_step=step)
    return (updated[0], updated[1])


def slots_observation_part(slots: Slots) -> Tuple[int, int, int, int]:
    """Policy-visible `(slot0_key, slot0_version, slot1_key, slot1_version)`."""
    parts = []
    for entry in slots:
        parts.extend((EMPTY, EMPTY) if entry is None else (entry.key, entry.version))
    return (parts[0], parts[1], parts[2], parts[3])


def find_entry(slots: Slots, key: int) -> Slot:
    """Stored entry for `key`, or None. Duplicate clearing keeps it unique."""
    for entry in slots:
        if entry is not None and entry.key == key:
            return entry
    return None


def score_quiz(final_slots: Slots, latest_facts: Mapping[int, Tuple[int, int]],
               quiz_keys: Sequence[int]) -> Tuple[Tuple[str, ...], Tuple[Optional[int], ...]]:
    """Answer each question by exact lookup in final memory.

    `latest_facts[key]` is the true final `(version, value)` of each queryable key.
    Returns per-question outcomes (`correct`, `missing`, `stale`) and, for each
    question, the surviving entry's write step if correct, else None. Repeated
    questions about one key credit the same write.
    """
    outcomes = []
    write_steps = []
    for key in quiz_keys:
        if key not in latest_facts:
            raise ValueError("Every quiz key needs a latest (version, value)")
        latest_version, latest_value = latest_facts[key]
        entry = find_entry(final_slots, key)
        if entry is None:
            outcomes.append("missing")
            write_steps.append(None)
        elif entry.version == latest_version:
            if entry.value != latest_value:
                raise ValueError("Stored value disagrees with ground truth for the same version")
            outcomes.append("correct")
            write_steps.append(entry.write_step)
        else:
            outcomes.append("stale")
            write_steps.append(None)
    return tuple(outcomes), tuple(write_steps)


def accuracy(outcomes: Sequence[str]) -> float:
    """Fraction of questions answered correctly (the terminal reward)."""
    if not outcomes:
        raise ValueError("A quiz needs at least one question")
    return outcomes.count("correct") / len(outcomes)
