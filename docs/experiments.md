# Experiment configuration and run logging

This layer prepares reproducible settings and records. The [executable runner](runner.md) connects these APIs to scheduled training, periodic validation, model saving, and completion/failure tracking, tested with a fake environment. The live memory environment, hindsight methods, baselines, and study pipeline are integrated; [independently regenerated evidence](../results/reproduction-001/README.md) is available.

## Prepare a run

From the repository root after installation:

```sh
bounded-memory --experiment-config configs/smoke.json --prepare-run runs/smoke-001
```

Without installation:

```sh
PYTHONPATH=src python3 -m bounded_memory --experiment-config configs/smoke.json --prepare-run runs/smoke-001
```

This creates a new directory with:

- `config.json`: fully resolved environment and learning settings, budgets, evaluation interval, purpose, and parameter-selection explanation.
- `seeds.json`: explicit per-run agent/training-episode seeds and shared validation/test episode seeds.
- `provenance.json`: UTC timestamp, Python/platform, installed dependency versions, git revision/dirty flag, source-file SHA-256 hashes, and generator version.
- `status.json`: initially `prepared`, with no results available. Preparation does not create metrics or claim an experiment ran.

An existing destination is rejected to prevent overwriting an earlier run. Output directories under `runs/` are ignored by git. Save the files with report artifacts when reproducibility matters. Source hashes identify uncommitted changes but do not replace preserving their actual code; commit the final implementation and archive the exact code used. Missing installed dependencies are recorded as null rather than silently claimed present.

Set the environment setting inside the experiment JSON. `--setting` is reserved for configuration/episode inspection and cannot be combined with `--prepare-run`, avoiding a silently ignored override.

## Settings and exploration

`ExperimentConfig` separates `environment` from `learning`. Learning settings include alpha, gamma=1, and `ExplorationSchedule(initial, minimum, decay)`. At zero-based training episode e:

```python
epsilon = max(minimum, initial * decay ** e)
```

The schedule is caller-managed: set `agent.epsilon` before collecting that training episode. Evaluation calls do not increment e or change epsilon. `config.evaluation_episodes` contains completed-training-episode counts at 0, each configured interval, and the final budget even when it is not an exact multiple of the interval. These are evaluation points, not team deadlines.

`configs/smoke.json` uses two runs of 100 episodes only to check integration/runtime. Its alpha and exploration values are illustrative and have not been tuned. It is not a final experiment specification. Final configurations require at least ten training runs. A runtime pilot and separate validation trials must inform the final training budget and learning settings. Record the actual selection process in `parameter_selection` rather than inventing tuning history.

## Seed manifests

`make_seed_manifest(config)` uses a private RNG and generates globally unique nonnegative seeds for every agent, training episode, validation episode, and test episode. Agent randomness is separate from episode randomness. Validation/test lists are shared across training runs so methods see matched held-out data.

Use the same saved manifest for terminal and hindsight methods, and for hyperparameter candidates with the same allocation sizes/master seed. The method name is logged separately from the config. A changed learning rate alone produces the same manifest. Changing split sizes or training budgets can change the generated allocation; explicitly preserve shared held-out lists when comparing such configurations, and validate their consistency before running. Loading checks split sizes, budget, version, and seed overlaps.

## Connect to training

The following illustrates the callable API once `make_environment` exists. It runs one training seed; repeat with a fresh agent for each run and learning method. Supply an explicitly chosen experiment config and a new run directory.

```python
from time import perf_counter
from bounded_memory.experiments import ExperimentConfig
from bounded_memory.q_learning import QLearningAgent
from bounded_memory.run_logging import RunLogger
from bounded_memory.training import train, evaluate

config = ExperimentConfig.load("configs/smoke.json")
logger = RunLogger.create("runs/example-001", config, project_root=".")
run_index = 0
seeds = logger.manifest.training[run_index]
agent = QLearningAgent(alpha=config.learning.alpha,
                       gamma=config.learning.gamma,
                       epsilon=config.learning.exploration.initial,
                       seed=seeds.agent_seed)
started = perf_counter()

def record(metric, split, completed):
    logger.log_metrics(metric, method="terminal", split=split,
                       run_index=run_index, training_episode=completed,
                       epsilon=agent.epsilon, table_size=agent.table_size,
                       elapsed_seconds=perf_counter() - started)

for metric in evaluate(agent, make_environment, logger.manifest.validation):
    record(metric, "validation", 0)
for e, episode_seed in enumerate(seeds.episode_seeds):
    agent.epsilon = config.learning.exploration.value(e)
    metric = train(agent, make_environment, [episode_seed])[0]
    record(metric, "training", e + 1)
    if e + 1 in config.evaluation_episodes:
        for metric in evaluate(agent, make_environment, logger.manifest.validation):
            record(metric, "validation", e + 1)
```

`make_environment` must construct the adapter using `config.environment`; it is deliberately not implemented by this layer. For hindsight, create a fresh agent and pass `reward_transform=redistribute_credit` to `train`, logging method `hindsight`. Validation/test evaluation always uses original rewards and greedy behavior. Do not evaluate the test list for every tuning candidate. Final test evaluation is done after selection is frozen and the full training budget is completed; log those records with split `test`.

## Recorded metrics and tuning history

`RunLogger.log_metrics` appends one JSON object per original episode to `metrics.jsonl`. Records include method, setting, purpose, split, run index, training seed, completed training episodes, episode seed, original return, accuracy, missing/stale rates, epsilon, table size, and elapsed seconds. Raw per-episode records support later aggregation across training seeds; table size is not a complete coverage measure. Validation calls use the current training epsilon in metadata even though evaluation ignores it.

The logger checks that the episode seed belongs to its claimed split, training episode counts fit the budget, original reward agrees with accuracy, outcome rates sum to one, and step counts match configured stream length. Test records are rejected before the final training budget. These checks cannot know whether parameter selection was genuinely frozen; the experiment procedure must enforce that.

The first metric changes status to `running` with records available. The runner verifies the expected metric count across methods/runs/evaluations before recording completion, and records failed/interrupted executions. Standalone logger calls do not automatically establish full experiment completion. The logger is for a single writing process and does not implement concurrent writers or resuming an interrupted run. Use separate directories for independent processes. Runner records include `data_kind` to distinguish project data from software-test data.

After a real validation trial, call `log_validation_trial(trial_id=..., candidate=..., mean_accuracy=..., notes=...)` to append its candidate settings, validation score, and explanation to `validation_trials.jsonl`. This is a record of actual attempts; it does not perform hyperparameter search or count fictitious trials. Retain trial-level per-seed metrics as supporting evidence.

Statistical intervals, learning-curve area, validation selection, baseline fitting, and live integration are implemented in `study.py`; the independently regenerated evidence is ready for report writing. Preparation and software test records are not scientific results.
