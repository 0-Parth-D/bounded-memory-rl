# Training and evaluation loop

`bounded_memory.training` connects an injected environment to the shared learner interface. It does not import the real memory environment or a hindsight-credit implementation. Unit tests use scripted environments, while the study pipeline runs the real memory environment.

## Available functions

- `collect_episode(environment, agent, seed=..., explore=...)` resets the environment, takes actions until termination, and returns its validated original `EpisodeTrace`. It never updates the agent. The caller owns this environment's lifecycle.
- `train(agent, environment_factory, episode_seeds, reward_transform=identity_rewards)` collects complete episodes, transforms rewards, validates transformed transitions, and calls `agent.update_episode()` once per episode.
- `evaluate(agent, environment_factory, episode_seeds)` uses `explore=False`, original rewards, and no updates or reward transformation. With the implemented Q-learning agent, Q-values, table size, epsilon, and action RNG state remain unchanged.

Train/evaluate create a fresh environment for each episode and call `close()` if available, including when collection fails. Seeds are passed explicitly to `reset(seed=...)` in the supplied order; the runner never reseeds the learner's RNG. Reuse the same held-out seeds and environment configuration for matched evaluation.

Each function accepts `max_steps` (default 1000), a guard against an environment that fails to terminate. This is not the episode length or a tuned experimental parameter; the actual episode length comes from the environment. Truncation, missing terminal metadata, malformed traces, or a reached step limit raise an error. No learner update is made for that failed episode. Completed earlier training episodes are not rolled back.

## Environment integration requirements

The factory takes no arguments and returns an object with the shared Gymnasium-style `reset`/`step` methods. Capture configuration in a factory closure. Reset and step observations must be the shared integer tuples, not info dictionaries.

At termination, `info["episode_trace"]` must contain an `EpisodeTrace` dataclass with original terminal rewards and the complete quiz outcomes/provenance. Its transitions must exactly match the observations, actions, rewards, and termination flags that were returned during collection. Training/evaluation reject disagreement rather than silently trust a different exported trajectory. Nonterminal and reset info are not sent to action selection.

Only `act(observation, explore=...)` is invoked during a rollout. No quiz or provenance metadata goes into the policy or Q-table. The reward transform receives metadata only after collection has finished.

## Reward-transform integration

The default `identity_rewards` returns the original transitions. The hindsight callback must accept an `EpisodeTrace` and return a sequence of shared `Transition` records. It can change rewards only; it must preserve the number/order of transitions, observations, actions, termination flags, and total undiscounted reward.

The training loop materializes the result as a tuple and validates it before calling the learner. The validation checks compatibility and return conservation; it does not prove that a callback implements the intended attribution rule. That needs the callback's own tests.

## Usage

The following runs the real environment with illustrative learning settings:

```python
from bounded_memory.config import EnvironmentConfig
from bounded_memory.credit import redistribute_credit
from bounded_memory.environment import make_environment
from bounded_memory.q_learning import QLearningAgent
from bounded_memory.training import train, evaluate

# Illustrative settings only; select experimental values on validation data.
config = EnvironmentConfig(setting="context")
environment_factory = lambda: make_environment(config)
agent = QLearningAgent(alpha=0.5, epsilon=0.1, seed=42)
training_metrics = train(agent, environment_factory, episode_seeds=range(100))
evaluation_metrics = evaluate(agent, environment_factory, episode_seeds=range(1000, 1100))

# For a separate hindsight run, create a fresh agent and pass the callback:
other = QLearningAgent(alpha=0.5, epsilon=0.1, seed=42)
hindsight_metrics = train(other, environment_factory, range(100),
                          reward_transform=redistribute_credit)
```

Do not continue an already-trained terminal agent to produce a supposedly independent hindsight comparison. Use the same initial settings and budgets with fresh agents. A complete comparison also needs held-out manifests, ten training seeds, validation selection, and baseline runs.

## Metrics and experiment integration

Both train/evaluate return a tuple of `EpisodeMetrics`, containing seed, steps, original episode return, accuracy, missing-answer rate, and stale-answer rate. These are per-episode records; they are not confidence intervals or cross-seed aggregates. Quiz outcomes, not redistributed rewards, determine metrics. Long-lived jobs may call the functions in batches rather than retain records for an entire run.

The [experiment configuration/logging layer](experiments.md) provides an exploration schedule, seed manifests, provenance snapshots, and metric/trial recording. The [runner](runner.md) applies the schedule through `agent.epsilon` and handles multi-seed execution, periodic validation, checkpoints, and saved-model evaluation. The live MemoryEnv and validation-selected study pipeline are now integrated; independently regenerated project results are preserved in [the evidence](../results/reproduction-001/README.md).

Run all current checks with:

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
