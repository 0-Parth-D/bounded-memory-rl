# Tabular Q-learning agent

`bounded_memory.q_learning.QLearningAgent` implements the three actions from the shared contract. The sparse table uses complete observation tuples as keys, preserving slot order and context counts. Unvisited observations have three zero values. The implementation uses the Python standard library and can be tested without installing scientific dependencies.

## Using a saved trajectory

Run after installing the package, or with `PYTHONPATH=src` from the repository root:

```python
from bounded_memory.contracts import load_trace
from bounded_memory.q_learning import QLearningAgent

trace = load_trace("tests/fixtures/episode_trace.json")
agent = QLearningAgent(alpha=0.5, epsilon=0.1, seed=42)
agent.update_episode(trace.transitions)
action = agent.act(trace.transitions[0].observation, explore=False)
print(action, agent.table_size)
```

The example alpha and epsilon are illustrative API inputs, not validated experimental settings. There are no default values for these choices. Gamma defaults to 1. Select learning rate and exploration settings on validation episodes before final experiments.

## API and behavior

- `act(observation, explore=True)`: epsilon-greedy training action. Exploration samples all three actions uniformly; exploitation breaks maximum-value ties randomly using the same seeded RNG.
- `act(observation, explore=False)`: greedy evaluation action, with the lowest action index winning ties. This ignores epsilon, does not consume RNG state, and does not insert table entries.
- `update_episode(transitions)`: validate a nonempty, continuous, complete episode and apply Q-learning updates in chronological order. The last transition must terminate and earlier transitions must not. Terminal targets contain only reward. This is the same learner for original and hindsight rewards.
- `q_values(observation)`: immutable three-value snapshot; querying an unvisited observation does not create a table entry.
- `table_size`: number of observations with a learned table entry. This is not a fraction of all possible observations or a complete state-action coverage metric.
- `epsilon`: validated mutable property for a caller-managed exploration schedule. Alpha and gamma are fixed after construction.
- `save(path)` / `QLearningAgent.load(path)`: JSON persistence for Q-values, alpha, gamma, current epsilon, and the action RNG state. The destination directory must already exist. This does not checkpoint environment state, training episode index, seed manifests, or other future runner state.

Optionally pass an explicit `random.Random` instance as `rng` instead of `seed`. Keep this RNG separate from episode generation. Evaluation callers must not call `update_episode`; action selection alone never updates values.

The forward update is `Q(o,a) += alpha * (reward + gamma * max Q(next_o) - Q(o,a))`, with a zero bootstrap on termination. With zero initialization and terminal-only reward, one forward pass need not propagate feedback to all earlier states. Tests explicitly distinguish chronological from reverse updates.

The learner checks integer tuple observations but does not enforce the environment's seven/ten-field schema; use shared trace validation at the environment/export boundary. It accepts finite intermediate rewards so the same API works with hindsight redistribution. Validate transformed episodes with `validate_reward_transform` before training on them.

## Current verification

Tests cover hand-computed targets and discounting, terminal masking, forward propagation across passes, observation-key separation, seeded exploration, tie behavior, evaluation without mutation, original/redistributed fixture inputs, invalid-episode rejection before updates, and checkpoint continuation. These establish learner mechanics, not convergence or experiment performance.
