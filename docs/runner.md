# Executable experiment runner

The runner connects configuration, seed manifests, exploration schedules, training, validation, model saving, and metric logging. It can be fully exercised before the live memory environment is ready. The built-in smoke environment is deliberately fake: all incoming facts and questions concern A. Its outputs verify software behavior and must not be used as project results.

## Run a software smoke check

From the repository root, without installing dependencies:

```sh
PYTHONPATH=src python3 -m bounded_memory \
  --run-experiment runs/runner-smoke-001 \
  --experiment-config configs/smoke.json \
  --smoke
```

After installation, replace `PYTHONPATH=src python3 -m bounded_memory` with `bounded-memory`. Use a new output directory each time; existing paths are rejected. `--smoke` requires a configuration with `purpose: smoke`, and marks execution metadata, status, and metric records as `data_kind: software_test`.

The smoke config runs two independent agents for 100 training episodes each. It validates at completed-episode counts 0, 25, 50, 75, and 100 on the same 20 held-out validation seeds. The expected output is 400 per-episode metric records and ten model checkpoints. The test seed list remains unused by default.

## Evaluate a saved model

```sh
PYTHONPATH=src python3 -m bounded_memory \
  --evaluate-model runs/runner-smoke-001/checkpoints/terminal/run-000/episode-000100.json \
  --evaluation-output runs/runner-smoke-eval-001 \
  --smoke
```

The default split is validation. This reuses the original configuration and held-out seed manifest, loads the saved learner, and writes metrics/provenance into a new directory. It does not rewrite the source checkpoint or train the loaded agent. Model/config/manifest hashes are checked before evaluation, and the factory/data kind must match the original run.

Keep the entire original run directory intact. Each model relies on its adjacent `.meta.json` file plus `config.json`, `seeds.json`, and `execution.json` at the original relative locations. Arbitrary standalone Q-learning checkpoints from `agent.save()` do not have the runner metadata needed by this command. Saved action RNG state supports learner continuation, but the runner does not implement resuming an interrupted experiment.

Test evaluation is explicit: add `--include-test` to a training command for final-policy test rollouts, or `--split test` to saved-model evaluation. Test evaluation is rejected for checkpoints before the full training budget. Freeze parameter selection before using real test results; the runner cannot establish that this scientific decision has been made.

## Attach the live modules

Provide an importable callable with signature `make_environment(config: EnvironmentConfig) -> Environment`, then use:

```sh
bounded-memory --run-experiment runs/live-001 \
  --experiment-config configs/selected.json \
  --environment-factory your_module:make_environment
```

`your_module` and `configs/selected.json` illustrate the injection boundary. The actual factory is now `bounded_memory.environment:make_environment`; `study.py` constructs complete final-run configs from the selected-setting summaries. Those summary JSON files are not directly loadable as `--experiment-config`. The callable receives the resolved environment configuration. It must return the shared reset/step interface with terminal `EpisodeTrace` metadata. The runner supplies explicit seeds; each episode gets a fresh environment, which is closed if it exposes `close()`.

For a matched comparison once hindsight is implemented:

```sh
bounded-memory --run-experiment runs/comparison-001 \
  --experiment-config configs/selected.json \
  --environment-factory your_module:make_environment \
  --methods terminal hindsight \
  --reward-transform bounded_memory.credit:redistribute_credit
```

The runner requires an explicit callback for hindsight; no placeholder algorithm is silently substituted. Both methods get fresh agents with matched agent seeds, training episode seeds, evaluation seeds, budgets, schedules, and update order. Validation/test always use original rewards and no learning. Baseline fitting and rollout integration remain separate work.

Use `--seed-manifest previous-run/seeds.json` to reuse an explicitly saved manifest. Configuration budget/split sizes and master seed must match. Custom CLI callable references use `module:function` and must be importable in the current Python environment.

## Output and execution semantics

- `config.json`, `seeds.json`, `provenance.json`: resolved inputs and code/runtime provenance.
- `execution.json`: requested methods, factory/callback identity, data kind, and test-evaluation choice.
- `metrics.jsonl`: original per-episode metrics for training and periodic held-out validation, plus optional final test records.
- `checkpoints/METHOD/run-NNN/episode-NNNNNN.json`: learner state at each validation point, including initial and final states.
- Adjacent `.meta.json`: method/run/training count and integrity hashes for the model, configuration, and manifest.
- `status.json`: running, completed, failed, or interrupted, with progress/error details as appropriate.

Epsilon is set from the zero-based training episode index before each episode. Validation calls do not advance the schedule or consume the Q-learning action RNG. Checkpoints are saved immediately before validation; evaluation leaves those learner values/RNG unchanged. The runner checks the number of logged records against the requested experiment before marking completion. `completed` means the requested workflow finished, not that its hypothesis succeeded or that all submission work is done.

On collection, callback, logging, or checkpoint failure, the runner records `failed` and rethrows the error; keyboard interruption records `interrupted`. Already written metrics/models remain as partial artifacts. Existing run directories are never appended or overwritten by a new invocation. Use a separate new directory to restart. Elapsed times and provenance timestamps naturally differ between repeated runs; deterministic model states and non-timing metrics should match for deterministic factories with the same configuration and manifest.

The configured stream length is also the per-episode collection limit, so an adapter that does not terminate on time fails rather than silently produce incomplete training data. Long-stream configurations are not limited by the low-level collector's default guard.

## Verification

Tests exercise multi-seed execution, initial/periodic/final validation, scheduled exploration, fresh matched agents across methods, deterministic models/metrics, failure and interruption records, saved-model evaluation, checkpoint integrity, frozen action RNG/Q-table, CLI commands, and context-shaped observations. A stub identity callback is used only to test the two-method plumbing; it is not a hindsight-credit implementation.

The live environment, hindsight methods, baselines, and study pipeline are now integrated. Both final studies, the complete validation grid, and supplementary checks have been independently regenerated; see [the evidence](../results/reproduction-001/README.md). The report, video, and final submission work remain.
