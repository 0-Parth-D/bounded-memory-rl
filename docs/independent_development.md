# Independent development agreement

Use this document as the precise boundary between the two tracks. The detailed scientific behavior is in [implementation_contract.md](implementation_contract.md). The shared fixture is `tests/fixtures/episode_trace.json`; it is handcrafted development data, not an experimental result.

## Implemented shared interfaces

Import the shared definitions from `bounded_memory.contracts`; do not create competing transition classes in your own modules. `Transition` and `EpisodeTrace` are frozen dataclasses with tuple observations/collections. The JSON interchange format below stays the same.

```python
from bounded_memory.contracts import (
    EpisodeTrace, Transition, load_trace,
    identity_rewards, validate_trace, validate_reward_transform,
)

trace = load_trace("tests/fixtures/episode_trace.json")
transitions = identity_rewards(trace)  # Parth's default training callback
validate_reward_transform(trace, transitions)
# agent.update_episode(transitions)  # Parth implements the agent
# transitions = redistribute_credit(trace)  # Pranav implements this callback
```

Parth's loop takes a `RewardTransform`: `EpisodeTrace -> Sequence[Transition]`. Pranav's function uses dataclass attributes (`trace.correct_write_steps`, `transition.reward`), not dictionary subscripts; construct updated records with `dataclasses.replace`. Quiz/provenance fields stay in the post-episode callback and never enter `act()` or the learner update. Both methods share one learner implementation.

`Policy`, `Learner`, `Environment`, and `RewardTransform` protocols describe callable boundaries; they are type contracts, not working agents or an environment. The Gymnasium adapter should expose the completed `EpisodeTrace` as `info["episode_trace"]` only at termination. Its observation is always the public tuple. Call `policy.reset()` for stateful baselines before a rollout. The collector must not forward privileged `info` to action selection.

Use `validate_trace()` at export/load boundaries for original terminal-reward traces and `validate_reward_transform()` before learner updates to catch changed actions, observations, episode lengths, or total returns. These structural checks cannot establish ground-truth answer correctness, absence of all information leakage, or learning quality; those need module and integration tests.

Run the shared checks without installing scientific dependencies:

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -p test_contracts.py -v
```

After installing the package, `python -m pytest -q` runs the same tests. GitHub Actions runs them on pushes and pull requests. Both members should start from the same pushed scaffold revision, then work on separate branches. Changes to `contracts.py` or schema version require both members' review; never silently change observation order or action numbering.

## Shared record format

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

## Parth can implement without Pranav

Current status: the Q-learning agent, training/evaluation loop, seeded stream generator, experiment configuration/schedule, seed manifests, run logging, and [executable runner](runner.md) are implemented and tested. The runner is independently verified with a fake environment, including scheduled multi-seed execution and saved-model evaluation. The live environment and both hindsight transforms are integrated, and the experiments have been independently regenerated; see [the evidence](../results/reproduction-001/README.md). See [stream.md](stream.md) for generated-data records and [experiments.md](experiments.md) for configuration/logging integration.

- Build `QLearningAgent.act(observation, explore=True) -> int`, `update_episode(transitions)`, and save/load. Pass learning settings and RNG explicitly at construction; do not hardcode claimed tuned values.
- Build a training loop that accepts an environment factory and optional `reward_transform(trace) -> transitions`. The default transform returns the original transitions. Use a fake environment for collector tests until the real one is available.
- Use handwritten transitions with known Q-values to verify update arithmetic, chronological order, and terminal masking. Use the shared fixture as an input example; it is not proof of learning performance.
- Build experiment configuration, logging, seed-manifest helpers, and CLI options independently of the environment implementation. The learner receives only transitions, not quiz/provenance fields.
- For the shared environment, lead `stream.py`: generate facts and quizzes from an explicit configuration and seed, with no imports of memory logic or baselines. Test generation rules directly.

## Pranav can implement without Parth

- Build a pure `redistribute_credit(trace) -> transitions` function that returns new transitions with hindsight rewards. The trace schema contains everything needed; no learner or environment import is necessary. Its signature plugs directly into Parth's reward-transform argument later.
- Use the fixture for reward conservation and indexing tests. Add multiple handcrafted traces, including all-incorrect quizzes, repeated questions, overwritten writes, and a correct final-step write. Do not mutate the original trace.
- Build all replacement baselines, each with `reset()` and `act(observation) -> int`, plus its own internal bookkeeping/RNG. A training-only fit method for estimated priority can accept a list of quiz keys. Test decisions with scripted observation sequences.
- Build a standalone baseline rollout adapter against the standard reset/step interface, tested with a fake environment. It does not import Q-learning.
- For the shared environment, lead `memory.py`: accept explicit facts, slot contents, write indices, and quiz/ground-truth data for writes and scoring. Test with handwritten inputs; no seeded generator or learner is required. Keep privileged scoring inputs separate from policy observations.

## Shared evaluation work

Either member can independently build pure functions that consume per-run/per-checkpoint metric records and produce aggregates/figures. Suggested fields: `method`, `setting`, `training_seed`, `training_episode`, `accuracy`, `missing_rate`, `stale_rate`. Claim a file before editing it and use clearly labeled mock records for development. This work and the interpretation of actual results belong to both members.

The Gymnasium adapter and trace exporter connect stream generation to memory operations and produce the schema above. Decide who implements this thin integration layer when the supporting modules are ready; neither member must wait for it to begin their own modules.

Updates over handcrafted saved trajectories test the learner mechanics; they do not substitute for epsilon-greedy interaction or establish experimental performance.

## Shared integration when both tracks are available

Wire the live environment into the learner's episode collector, run both feedback variants on the agreed budgets, and use the standalone baselines on the same held-out episodes. Select hyperparameters using validation only, then produce ten-seed scientific results and inspect failure cases together. This integration has real dependencies; the tasks above minimize waiting by keeping both implementations independently testable.

Treat the record format as stable until both members agree to change it. JSON is the interchange contract; internal classes and arrays can differ. There is no required schedule or dated checkpoint.
