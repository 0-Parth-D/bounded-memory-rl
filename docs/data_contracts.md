# Data records and interfaces

`bounded_memory.contracts` defines frozen `Transition` and `EpisodeTrace` dataclasses and the `Policy`, `Learner`, `Environment`, and `RewardTransform` protocols. The [environment specification](implementation_contract.md) defines their scientific behavior. The handcrafted fixture in `tests/fixtures/episode_trace.json` checks interfaces and is not an experimental result.

## Reward transforms

A reward transform takes an `EpisodeTrace` and returns a sequence of `Transition` records. It changes rewards only, preserving observations, actions, termination flags, transition order, and total episode return.

```python
from bounded_memory.contracts import load_trace, validate_reward_transform
from bounded_memory.credit import redistribute_credit
from bounded_memory.q_learning import QLearningAgent

trace = load_trace("tests/fixtures/episode_trace.json")
transitions = redistribute_credit(trace)
validate_reward_transform(trace, transitions)
agent = QLearningAgent(alpha=0.5, epsilon=0.1, seed=42)
agent.update_episode(transitions)
```

The example learning settings illustrate the API rather than validation-selected parameters. Quiz outcomes and write provenance are available only after the episode for reward construction and analysis. Action selection receives the public observation and the policy's own state.

The environment exposes the completed trace in terminal `info["episode_trace"]`. Stateful policies reset before each rollout. `validate_trace()` checks original traces at export/load boundaries, and `validate_reward_transform()` checks transformed transitions before learner updates. Structural validation does not by itself establish scoring correctness, information boundaries, or learning performance.

## Record format

Encode keys as A=0, B=1, C=2, D=3; use -1 for an empty slot/key/version. Versions are 0 or 1. Actions are 0=skip, 1=write slot 0, 2=write slot 1.

A fixed-setting observation is a seven-integer tuple:

```python
(incoming_key, incoming_version,
 slot0_key, slot0_version, slot1_key, slot1_version,
 remaining_decisions)
```

Context observations append three integers `(count_A, count_B, count_C)`. Counts include the current fact, capped at 2. At termination use incoming key/version -1/-1 and remaining decisions 0; preserve final slots and context counts. JSON uses arrays; convert them to tuples before using Q-table keys.

Each transition has these fields:

```python
{
    "observation": [...],
    "action": 0,
    "reward": 0.0,
    "next_observation": [...],
    "terminated": False,
}
```

Each episode trace has `schema_version` (currently 1), `setting`, `transitions`, `quiz_keys`, `question_outcomes`, and `correct_write_steps`. Outcomes are `correct`, `missing`, or `stale`. The write-step list has one item per quiz question: zero-based producing-write index for a correct answer; null for an incorrect answer. Repeated questions may credit the same write. Only post-episode training/evaluation code receives quiz fields and write provenance.

The fixture's final reward is 0.75; hindsight credit is `[0.5, 0.25, 0, 0, 0, 0, 0, 0]`. Original observations/actions must remain unchanged by relabeling.
