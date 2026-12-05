# Learning What to Remember: Bounded Memory Reinforcement Learning

A controlled reinforcement learning study of which facts to retain when only two fit in memory and feedback arrives at the end. The project compares tabular Q-learning, hindsight reward credit, Monte Carlo control, history-derived agent state, and replacement rules.

## Quick start

Use Python 3.9 or newer. From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
bounded-memory --setting context --show-config
```

Run a small experiment with the real environment:

```sh
bounded-memory --run-experiment runs/live-001 \
  --experiment-config configs/smoke.json \
  --environment-factory bounded_memory.environment:make_environment
```

Each run requires a fresh output directory. The smoke configuration checks execution and does not produce scientific comparison results.

## Task

Each episode presents eight facts involving three queryable keys and one distractor. Facts may repeat or update earlier values. The agent skips a fact or writes it into either memory slot. Four final quiz questions score the surviving memory. Missing facts and outdated versions are incorrect.

- **Fixed priority:** query probabilities are 0.6, 0.3, and 0.1. Retaining the latest versions of the two highest-priority keys gives expected accuracy 90%.
- **Hidden hot key:** one key receives 60% of queries and repetitions, while each other key receives 20%. The policy must infer priorities from observed arrivals.

Policies cannot see future facts, quiz questions, or the hidden key. The two-slot budget limits stored answer facts; agent-state counters and baseline bookkeeping use additional controller memory. The [environment specification](docs/implementation_contract.md) defines the full observation and action semantics.

## Findings

Plain surviving-write credit underperforms terminal-reward Q-learning. Loss debit and marginal credit improve selected learner comparisons, but the early studies remain below strong replacement rules.

The final context study trains each learner for 500,000 episodes across ten seeds and evaluates on 5,000 shared test episodes:

- Monte Carlo with symmetric agent state: **73.80% ± 0.15 percentage points**.
- Seen-count rule: **72.41%**.
- Public-state Monte Carlo: **72.96% ± 0.21 percentage points**.
- Bayes planner: **74.125%** on the same test bank.

The paired gain over seen-count is **1.39 ± 0.15 percentage points**. Intervals are 95% seed-level intervals conditional on the shared test bank. The known-generator, full-history expected optimum is approximately **74.135%**. The original and marginal-credit studies use different test banks and smaller training budgets, so their scores are analyzed separately.

See the [original analysis](docs/results.md), [marginal-credit study](docs/learning_extension.md), and [agent-state study](docs/agent_state_extension.md) for protocols, negative results, and limitations.

## Results dashboard

```sh
bounded-memory-dashboard
```

Open [localhost:8765](http://127.0.0.1:8765) to explore saved results, learning curves, paired comparisons, and answer errors. Episode replays demonstrate the planner and replacement rules; the final study did not save trained Monte Carlo checkpoints.

Export figures in PDF, SVG, and PNG with captions and source hashes:

```sh
bounded-memory-dashboard --study agent-state --export-report artifacts/figures-001
```

The [dashboard guide](docs/dashboard.md) covers controls and exports. No frontend build or additional runtime dependencies are required.

## Reproducibility and checks

The [reproduction guide](docs/reproduction.md) provides commands for all three studies and the raw-record audit. Saved evidence works without ignored local run folders. The [independent confirmation archive](results/agent-state-reproduction-001/README.md) includes raw records, dependency pins, source provenance, and numerical verification.

```sh
python -m pytest -q
ruff check src scripts tests
ruff format --check src scripts tests
```

GitHub Actions runs checks on Python 3.9 and 3.12.

## Documentation

- [Data records and interfaces](docs/data_contracts.md).
- [Learner API](docs/q_learning.md) and [training API](docs/training.md).
- [Experiment runner](docs/runner.md) and [configuration and logging](docs/experiments.md).
- [Stream generation](docs/stream.md) and [baseline conventions](docs/baseline_decisions.md).
- [Attribution and prior work](docs/attribution.md).

Source code is in `src/bounded_memory/`, experiment helpers in `scripts/`, configurations in `configs/`, and tests in `tests/`. Preserved scientific evidence and executed-source snapshots are in `results/`. Generated runs and exported artifacts stay in ignored `runs/` and `artifacts/` directories.
