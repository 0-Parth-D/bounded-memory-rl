import copy
from pathlib import Path
import unittest

from bounded_memory.contracts import (
    EpisodeTrace, Transition, load_trace, validate_reward_transform, validate_trace,
)
from bounded_memory.credit import redistribute_credit, redistribute_credit_with_loss

A, B, C, D = 0, 1, 2, 3
FIXTURE = Path(__file__).parent / "fixtures" / "episode_trace.json"


def build_trace(facts, actions, quiz_keys, latest_versions):
    """Handcraft a valid fixed-setting trace from (key, version) facts and actions.

    Test-only helper so these tests do not depend on memory.py or the environment.
    """
    count = len(facts)
    slots = [(-1, -1), (-1, -1)]
    writers = [None, None]
    observations = []
    for step, ((key, version), action) in enumerate(zip(facts, actions)):
        observations.append((key, version) + slots[0] + slots[1] + (count - step,))
        if action:
            slot, other = action - 1, 2 - action
            if slots[other][0] == key:
                slots[other], writers[other] = (-1, -1), None
            slots[slot], writers[slot] = (key, version), step
    observations.append((-1, -1) + slots[0] + slots[1] + (0,))
    outcomes, steps = [], []
    for key in quiz_keys:
        held = [slot for slot in (0, 1) if slots[slot][0] == key]
        if not held:
            outcomes.append("missing"); steps.append(None)
        elif slots[held[0]][1] == latest_versions[key]:
            outcomes.append("correct"); steps.append(writers[held[0]])
        else:
            outcomes.append("stale"); steps.append(None)
    accuracy = outcomes.count("correct") / len(quiz_keys)
    transitions = tuple(Transition(
        observation=observations[i], action=actions[i],
        reward=accuracy if i == count - 1 else 0.0,
        next_observation=observations[i + 1], terminated=i == count - 1,
    ) for i in range(count))
    trace = EpisodeTrace("fixed", transitions, tuple(quiz_keys), tuple(outcomes), tuple(steps))
    validate_trace(trace)
    return trace


def rewards(transitions):
    return [row.reward for row in transitions]


class RedistributeCreditTests(unittest.TestCase):
    def check(self, trace, expected):
        result = redistribute_credit(trace)
        validate_reward_transform(trace, result)
        self.assertEqual(rewards(result), expected)
        return result

    def test_shared_fixture(self):
        trace = load_trace(FIXTURE)
        self.check(trace, [0.5, 0.25, 0, 0, 0, 0, 0, 0])
        self.assertEqual(trace.transitions[-1].reward, 0.75)

    def test_all_incorrect_quiz_gives_all_zero(self):
        facts = [(A, 0), (B, 0), (C, 0), (A, 1)] + [(D, 0)] * 4
        actions = [1, 0, 0, 0, 0, 0, 0, 0]  # stores A v0, which goes stale
        trace = build_trace(facts, actions, (A, B, C, A), {A: 1, B: 0, C: 0})
        self.assertEqual(trace.question_outcomes, ("stale", "missing", "missing", "stale"))
        self.check(trace, [0.0] * 8)

    def test_repeated_questions_credit_same_write(self):
        facts = [(A, 0), (B, 0), (C, 0)] + [(D, 0)] * 5
        trace = build_trace(facts, [2] + [0] * 7, (A, A, A, A), {A: 0, B: 0, C: 0})
        self.check(trace, [1.0] + [0.0] * 7)

    def test_credit_on_final_step(self):
        facts = [(B, 0), (C, 0), (A, 0)] + [(D, 0)] * 4 + [(A, 0)]
        actions = [1, 0, 0, 0, 0, 0, 0, 2]  # B at step 0, A only at the last decision
        trace = build_trace(facts, actions, (A, B, C, A), {A: 0, B: 0, C: 0})
        self.check(trace, [0.25, 0, 0, 0, 0, 0, 0, 0.5])

    def test_overwritten_then_rewritten_entry_credits_later_write(self):
        facts = [(A, 0), (B, 0), (C, 0), (D, 0), (A, 0), (D, 0), (D, 0), (D, 0)]
        actions = [1, 2, 1, 0, 1, 0, 0, 0]  # A@0, B@1, C overwrites A@2, A rewritten @4
        trace = build_trace(facts, actions, (A, B, C, C), {A: 0, B: 0, C: 0})
        self.assertEqual(trace.correct_write_steps, (4, 1, None, None))
        self.check(trace, [0, 0.25, 0, 0, 0.25, 0, 0, 0])

    def test_update_moved_to_other_slot_credits_surviving_write(self):
        facts = [(A, 0), (B, 0), (C, 0), (A, 1)] + [(D, 0)] * 4
        actions = [1, 0, 0, 2, 0, 0, 0, 0]  # update to slot 1 clears old A in slot 0
        trace = build_trace(facts, actions, (A, B, A, A), {A: 1, B: 0, C: 0})
        self.check(trace, [0, 0, 0, 0.75, 0, 0, 0, 0])

    def test_input_trace_is_unchanged_and_other_fields_copied(self):
        trace = load_trace(FIXTURE)
        before = copy.deepcopy(trace)
        result = redistribute_credit(trace)
        self.assertEqual(trace, before)
        self.assertIsInstance(result, tuple)
        for original, updated in zip(trace.transitions, result):
            self.assertIsInstance(updated, Transition)
            self.assertEqual((original.observation, original.action, original.next_observation,
                              original.terminated),
                             (updated.observation, updated.action, updated.next_observation,
                              updated.terminated))


class LossDebitTests(unittest.TestCase):
    def check(self, trace, expected):
        result = redistribute_credit_with_loss(trace)
        validate_reward_transform(trace, result)
        self.assertEqual(rewards(result), expected)

    def test_no_loss_matches_plain_credit(self):
        trace = load_trace(FIXTURE)
        self.check(trace, rewards(redistribute_credit(trace)))

    def test_overwriting_useful_entry_is_debited(self):
        facts = [(A, 0), (B, 0), (C, 0)] + [(D, 0)] * 5
        actions = [1, 2, 1, 0, 0, 0, 0, 0]  # C overwrites A at step 2
        trace = build_trace(facts, actions, (A, A, B, C), {A: 0, B: 0, C: 0})
        # A's two questions: +0.5 to step 0, -0.5 to step 2; B and C get plain credit.
        self.check(trace, [0.5, 0.25, -0.25, 0, 0, 0, 0, 0])

    def test_loss_then_rewrite_conserves_return(self):
        facts = [(A, 0), (B, 0), (C, 0), (D, 0), (A, 0), (D, 0), (D, 0), (D, 0)]
        actions = [1, 2, 1, 0, 1, 0, 0, 0]
        trace = build_trace(facts, actions, (A, B, C, C), {A: 0, B: 0, C: 0})
        # C destroys A at 2 (A asked once); C itself destroyed at 4 (asked twice).
        self.check(trace, [0.25, 0.25, 0.25, 0, -0.25, 0, 0, 0])

    def test_losing_stale_entry_or_repeating_is_free(self):
        facts = [(A, 0), (B, 0), (C, 0), (A, 1), (A, 1)] + [(D, 0)] * 3
        actions = [1, 2, 0, 1, 1, 0, 0, 0]  # update replaces stale A, then rewrite in place
        trace = build_trace(facts, actions, (A, B, A, A), {A: 1, B: 0, C: 0})
        self.check(trace, [0, 0.25, 0, 0, 0.75, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
