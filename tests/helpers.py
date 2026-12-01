"""Handcrafted episode fixtures independent of the simulator."""

from bounded_memory.contracts import EpisodeTrace, Transition, validate_trace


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
            outcomes.append("missing")
            steps.append(None)
        elif slots[held[0]][1] == latest_versions[key]:
            outcomes.append("correct")
            steps.append(writers[held[0]])
        else:
            outcomes.append("stale")
            steps.append(None)
    accuracy = outcomes.count("correct") / len(quiz_keys)
    transitions = tuple(
        Transition(
            observation=observations[i],
            action=actions[i],
            reward=accuracy if i == count - 1 else 0.0,
            next_observation=observations[i + 1],
            terminated=i == count - 1,
        )
        for i in range(count)
    )
    trace = EpisodeTrace("fixed", transitions, tuple(quiz_keys), tuple(outcomes), tuple(steps))
    validate_trace(trace)
    return trace
