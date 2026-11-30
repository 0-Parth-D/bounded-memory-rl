# Q-Learning for Bounded Memory Management

A reinforcement learning project studying how an agent learns to retain useful facts in a bounded memory when rewards arrive after a sequence of storage decisions. The project compares terminal-reward tabular Q-learning with hindsight write credit and simple memory replacement baselines.

## Problem setup

Each episode presents eight facts involving three queryable keys and one distractor key. The agent has two memory slots and chooses whether to skip each fact or write it to either slot. Facts can introduce, repeat, or update information. After the final decision, four quiz questions are answered using the stored facts; missing or outdated entries are incorrect.

The policy observes incoming and stored key/version pairs and the remaining number of decisions. Values are retained for answering but omitted from policy input. Context episodes also expose capped key-appearance counts. Future facts, quiz questions, and hidden query priorities remain unavailable to the policy.

Two settings are planned:

- **Fixed priority:** query probabilities are 0.6, 0.3, and 0.1. Retaining the latest versions of the two highest-priority keys achieves an expected accuracy of 0.9.
- **Hidden hot key:** each episode favors a different key, with query and repetition probabilities of 0.6 for that key and 0.2 for each other key. Appearance counts provide indirect evidence of priority. The known-hot-key upper reference is 0.8; it is not a guaranteed attainable score from the available observations.

## Methods and evaluation

- **Terminal-reward Q-learning:** intermediate rewards are zero; the final reward is quiz accuracy.
- **Hindsight write credit:** after an episode, each correct answer credits the earlier write that supplied its surviving memory entry. These rewards replace terminal reward while preserving total episode return.
- **Hindsight write credit with loss debit (added after pilot runs):** the same write credit, plus a return-conserving correction: a step that destroys an entry still holding the latest version of a quizzed key gives that answer's credit back to the original write (−1/N at the destroying step, +1/N at the write). Plain write credit never penalises such overwrites. See `redistribute_credit_with_loss` in `src/bounded_memory/credit.py`.
- **Baselines:** random replacement, FIFO, update-aware recency, estimated query priority, and a seen-count rule for the context setting ([decisions](docs/baseline_decisions.md)).

Both learning variants use the same observations, Q-learning implementation, training budget, and chronological update order. Planned evaluation uses matched held-out episodes and ten training seeds, reporting accuracy, learning curves, seed-level uncertainty, missing/stale answer rates, and Q-table coverage. Hindsight credit may help or hurt learning; no improvement is assumed. Compressed observations can be partially observable, so standard fully observable Q-learning convergence guarantees are not claimed.

## Status

All core code is implemented and tested (118 tests), and the final 10-seed experiments have been run. Results are in [docs/results.md](docs/results.md). Generated runs and figures live in `runs/` and `artifacts/` (git-ignored) and can be regenerated with the commands below.

### What has been done

**Shared foundation (Parth and Pranav)**
- Project proposal (Oct 3) and literature survey (Nov 9) that define the scope.
- Repository scaffold, shared contracts (`contracts.py`: `Transition`, `EpisodeTrace`, validators), configuration defaults, CI checks, and the handcrafted sample trajectory.

**Parth Deshmukh**
- `stream.py`: seeded, action-independent generation of the 8-fact stream, quiz, and ground truth for both settings.
- `q_learning.py`: tabular Q-learning agent (epsilon-greedy, chronological complete-episode updates, gamma = 1, save/load).
- `training.py`: episode collection, training with a pluggable reward transform, and greedy evaluation.
- `experiments.py`, `run_logging.py`: validated experiment configs, epsilon schedules, disjoint train/validation/test seed manifests, provenance (git commit, dependency versions), metric logging.
- `runner.py`, `__main__.py`, `smoke.py`: multi-seed runner with periodic validation, checkpoints, saved-model evaluation, and a CLI.

**Pranav Daware**
- `memory.py`: two-slot memory, skip/write with duplicate clearing, exact quiz scoring (correct / missing / stale), and write provenance.
- `credit.py`: hindsight write credit (`redistribute_credit`) and the loss-debit variant (`redistribute_credit_with_loss`), both return-conserving reward transforms.
- `baselines.py`: random replacement, FIFO, update-aware recency, estimated query priority, and seen-count; choices documented in [docs/baseline_decisions.md](docs/baseline_decisions.md).
- `rollout.py`: observation-only rollout and evaluation of baselines in any reset/step environment.

**Integration and experiments (built on both tracks)**
- `environment.py`: Gymnasium `MemoryEnv` joining the stream generator with the memory/scoring module.
- `study.py`: validation grid search (72 logged trials), final runs (10 training seeds × 3 methods × 2 settings on one shared seed manifest), baselines on the same held-out episodes, grid-boundary and training-budget checks, learning-curve figure, and results table with 95% intervals across seeds.
- Selected settings in `configs/selected/`; results, analysis, improvement ideas, and limitations in [docs/results.md](docs/results.md).

**Headline result (test accuracy, 95% interval across 10 seeds):** loss-debit credit is the best learner (0.883 ± 0.012 fixed, 0.686 ± 0.006 context), ahead of terminal reward (0.759 ± 0.023, 0.617 ± 0.006). Plain write credit performs worse than terminal reward (0.448 ± 0.017, 0.516 ± 0.011). No learner beats the best hand-written rule (priority 0.899 fixed, seen-count 0.718 context).

### Remaining

- Conference-style LaTeX report (10+ references, error bars, parameter selection, attribution).
- Five-minute unlisted video, linked near the start of the report.
- Final clean-checkout check, project ZIP, and individual contribution PDFs.

## Local setup

From the repository root on macOS, using Python 3.9 or newer:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
bounded-memory --setting fixed --show-config
bounded-memory --setting context --show-config
bounded-memory --setting context --generate-episode 42
bounded-memory --experiment-config configs/smoke.json --prepare-run runs/smoke-001
```

Run `python -m pytest -q` for the unit tests. Without installing dependencies, run `PYTHONPATH=src python3 -m unittest discover -s tests -v`. GitHub Actions checks package installation, configuration output, and the tests.

## Reproduce the experiments

From the repository root after the local setup above (about 25 minutes on a laptop CPU in total; no GPU):

```sh
python -m pytest -q                                          # all tests
python -m bounded_memory.study tune  --setting fixed         # validation grid search, ~10 min
python -m bounded_memory.study tune  --setting context
python -m bounded_memory.study final --setting fixed         # 10 seeds x 3 methods + baselines
python -m bounded_memory.study final --setting context
python -m bounded_memory.study report                        # artifacts/learning_curves.png, results_table.md, summary.json
```

`tune` writes every trial to `runs/tune-SETTING/trials.jsonl` and the chosen settings to `configs/selected/SETTING.json` (committed). `final` reads those files, so it can be rerun without tuning again. Each method's run directory (`runs/final-SETTING/METHOD/`) holds the runner's config, seed manifest, provenance (git commit, dependency versions), per-episode metrics and checkpoints. All methods share one seed manifest. Baseline metrics on the same validation and test episodes are in `runs/final-SETTING/baselines.jsonl`. `tune` and `final` refuse to overwrite existing directories, so move or delete old `runs/` output first.

The Gymnasium environment can also be used directly with the runner:

```sh
bounded-memory --run-experiment runs/live-001 --experiment-config configs/smoke.json \
  --environment-factory bounded_memory.environment:make_environment
```

(`configs/smoke.json` has purpose `smoke`; it is fine for wiring checks but its values are not tuned.)

## Run the software smoke workflow

```sh
bounded-memory --run-experiment runs/runner-smoke-001 \
  --experiment-config configs/smoke.json --smoke

bounded-memory \
  --evaluate-model runs/runner-smoke-001/checkpoints/terminal/run-000/episode-000100.json \
  --evaluation-output runs/runner-smoke-eval-001 --smoke
```

Use new output directories for each invocation. The fake environment verifies execution and produces labeled software-test records, not project results. See [runner commands and live integration](docs/runner.md) for custom environment factories, hindsight callbacks, checkpoint layout, and final test evaluation.

## Q-learning agent

The learner consumes shared `Transition` records and has no dependency on the environment or hindsight implementation. See [agent usage and behavior](docs/q_learning.md) for examples, tie-breaking rules, and persistence details.

The [training and evaluation API](docs/training.md) accepts an environment factory and an optional post-episode reward transform. It is tested with fake environments, so learner and callback development can proceed independently of the live environment.

The [stream generator](docs/stream.md) produces immutable facts, quizzes, and ground truth without depending on actions or memory logic. The `--generate-episode SEED` command prints simulator data as JSON; it does not run a policy or produce experimental results.

The [experiment configuration and logging layer](docs/experiments.md) saves resolved settings, separate seed splits, code/dependency provenance, and structured metric/trial records. `--prepare-run` only prepares a new directory; it does not train. The smoke configuration is illustrative and has not been tuned.

## Project structure

```text
src/bounded_memory/       Configuration, shared contracts, learner, training, and generation
configs/                 Versioned experiment inputs
tests/                   Unit/integration tests and sample episode data
docs/                    Implementation specifications and background documentation
.github/workflows/       Automated package and test checks
```

The [implementation specification](docs/implementation_contract.md) defines environment behavior and evaluation rules. Shared records and callable protocols live in `src/bounded_memory/contracts.py`. The sample trajectory in `tests/fixtures/episode_trace.json` is handcrafted development data, not an experimental result.

Generated runs belong in `runs/` and artifacts in `artifacts/`; both directories are ignored by git. Preserve configurations, seeds, dependency versions, code revisions, and raw metrics needed to reproduce reported results.

## Attribution

The project design builds on an earlier proposal and literature survey. Sources, adapted code, licenses, and modifications are tracked in [the attribution log](docs/attribution.md). External ideas and implementations must be credited in project documentation and reports.
