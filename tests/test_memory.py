import unittest
from pathlib import Path

from bounded_memory.contracts import load_trace
from bounded_memory.memory import (
    EMPTY_SLOTS,
    SlotEntry,
    accuracy,
    apply_action,
    find_entry,
    score_quiz,
    slots_observation_part,
)
from bounded_memory.stream import Fact

A, B, C, D = 0, 1, 2, 3
FIXTURE = Path(__file__).parent / "fixtures" / "episode_trace.json"


class ApplyActionTests(unittest.TestCase):
    def test_skip_changes_nothing(self):
        slots = (SlotEntry(A, 0, 1, 0), None)
        self.assertIs(apply_action(slots, Fact(B, 2, 0), 0, 1), slots)
        self.assertEqual(apply_action(EMPTY_SLOTS, Fact(A, 0, 0), 0, 0), EMPTY_SLOTS)

    def test_write_to_empty_slot(self):
        slots = apply_action(EMPTY_SLOTS, Fact(A, 2, 0), 2, 3)
        self.assertEqual(slots, (None, SlotEntry(A, 0, 2, 3)))

    def test_overwrite_replaces_chosen_slot(self):
        slots = (SlotEntry(A, 0, 1, 0), SlotEntry(B, 0, 0, 1))
        result = apply_action(slots, Fact(C, 2, 0), 1, 2)
        self.assertEqual(result, (SlotEntry(C, 0, 2, 2), SlotEntry(B, 0, 0, 1)))

    def test_duplicate_in_other_slot_is_cleared(self):
        slots = (SlotEntry(A, 0, 1, 0), SlotEntry(B, 0, 0, 1))
        result = apply_action(slots, Fact(A, 2, 1), 2, 4)
        self.assertEqual(result, (None, SlotEntry(A, 1, 2, 4)))

    def test_update_existing_key_in_place(self):
        slots = (SlotEntry(A, 0, 1, 0), None)
        result = apply_action(slots, Fact(A, 0, 1), 1, 5)
        self.assertEqual(result, (SlotEntry(A, 1, 0, 5), None))

    def test_repeated_write_of_same_fact_refreshes_write_step(self):
        slots = apply_action(EMPTY_SLOTS, Fact(B, 1, 0), 1, 1)
        slots = apply_action(slots, Fact(B, 1, 0), 1, 6)
        self.assertEqual(slots[0].write_step, 6)

    def test_input_is_not_mutated_and_bad_inputs_rejected(self):
        slots = (SlotEntry(A, 0, 1, 0), None)
        apply_action(slots, Fact(B, 0, 0), 2, 1)
        self.assertEqual(slots, (SlotEntry(A, 0, 1, 0), None))
        for action in (-1, 3, True):
            with self.assertRaises(ValueError):
                apply_action(slots, Fact(B, 0, 0), action, 1)
        with self.assertRaises(ValueError):
            apply_action(slots, Fact(B, 0, 0), 1, -1)

    def test_observation_part_hides_values(self):
        slots = (None, SlotEntry(C, 1, 2, 3))
        self.assertEqual(slots_observation_part(slots), (-1, -1, C, 1))
        self.assertEqual(slots_observation_part(EMPTY_SLOTS), (-1, -1, -1, -1))
        self.assertEqual(find_entry(slots, C), SlotEntry(C, 1, 2, 3))
        self.assertIsNone(find_entry(slots, A))


class ScoreQuizTests(unittest.TestCase):
    latest = {A: (1, 2), B: (0, 0), C: (0, 1)}

    def test_correct_missing_and_stale(self):
        slots = (SlotEntry(A, 0, 1, 0), SlotEntry(B, 0, 0, 3))
        outcomes, steps = score_quiz(slots, self.latest, (A, B, C))
        self.assertEqual(outcomes, ("stale", "correct", "missing"))
        self.assertEqual(steps, (None, 3, None))
        self.assertEqual(accuracy(outcomes), 1 / 3)

    def test_repeated_keys_credit_same_write(self):
        slots = (SlotEntry(A, 1, 2, 5), None)
        outcomes, steps = score_quiz(slots, self.latest, (A, A, B, A))
        self.assertEqual(outcomes, ("correct", "correct", "missing", "correct"))
        self.assertEqual(steps, (5, 5, None, 5))

    def test_inconsistent_ground_truth_is_rejected(self):
        slots = (SlotEntry(B, 0, 2, 0), None)
        with self.assertRaises(ValueError):
            score_quiz(slots, self.latest, (B,))
        with self.assertRaises(ValueError):
            score_quiz(slots, {A: (0, 0)}, (B,))


class FixtureReplayTests(unittest.TestCase):
    def test_replaying_fixture_reproduces_slots_and_scores(self):
        trace = load_trace(FIXTURE)
        # The fixture omits values; it states all facts are version 0 and A/B stay current.
        slots = EMPTY_SLOTS
        for step, transition in enumerate(trace.transitions):
            fact = Fact(key=transition.observation[0], value=0, version=transition.observation[1])
            slots = apply_action(slots, fact, transition.action, step)
            self.assertEqual(slots_observation_part(slots), transition.next_observation[2:6])
        latest = {A: (0, 0), B: (0, 0), C: (0, 0)}
        outcomes, steps = score_quiz(slots, latest, trace.quiz_keys)
        self.assertEqual(outcomes, trace.question_outcomes)
        self.assertEqual(steps, trace.correct_write_steps)
        self.assertEqual(accuracy(outcomes), trace.transitions[-1].reward)


if __name__ == "__main__":
    unittest.main()
