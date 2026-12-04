# Q-Learning for Bounded Memory Management

A reinforcement learning project studying how an agent retains useful facts in two memory slots when rewards arrive after a sequence of storage decisions. It compares Q-learning, hindsight credit methods, Monte Carlo control, agent-maintained state, and memory replacement rules.

## Problem

Each episode presents eight facts involving three queryable keys and one distractor. The agent can skip a fact or write it to either slot. Facts may repeat or update earlier information. After the final decision, four quiz questions are answered from memory; missing or outdated entries are incorrect.

The policy observes incoming and stored key/version pairs and the number of remaining decisions. Values are retained for answering but omitted from policy input. Future facts, quiz questions, and hidden priorities are unavailable to the policy.

- **Fixed priority:** query probabilities are 0.6, 0.3, and 0.1. Keeping the latest versions of the two highest-priority keys has expected accuracy 0.9.
- **Hidden hot key:** each episode favors a different key, with query and repetition probabilities 0.6 for that key and 0.2 for each other key. Capped appearance counts provide indirect evidence of priority. The known-hot-key upper reference is 0.8; the exact attainable history-based optimum is approximately 0.7414.

The [environment specification](docs/implementation_contract.md) defines observations, actions, and scoring precisely. Compressed observations can be partially observable; fully observable Q-learning convergence guarantees are not claimed.

## Methods and findings

The original study compares terminal reward, hindsight credit to surviving writes, and hindsight credit with a loss debit for destructive overwrites. All preserve the episode return. Baselines include random replacement, FIFO, update-aware recency, estimated query priority, and a seen-count rule. Each learner receives the same training budget and a separate validation search over the same parameter grid.

A subsequent exploratory extension credits changes in useful memory, including zero immediate gain for identical rewrites. After two validation pilots, a frozen ten-seed confirmation on 4,000 fresh test episodes reached **89.5% fixed** and **71.3% context**, compared with **88.7%** and **68.9%** for the matched loss-debit learner. The strongest rules reached **89.8%** and **72.2%**. Marginal credit improves on the matched learner without establishing superiority over those rules.

A later agent-state extension combines terminal-return Monte Carlo control with observation-derived history and symmetric key relabelling. At a matched 500,000-episode budget, it reaches **73.80% context**, versus **72.41%** for seen-count, **72.96%** for public-state Monte Carlo, and **69.43%** for marginal-credit TD. The paired gain over seen-count is **1.39 ± 0.15 percentage points** (95% interval across ten seeds, conditional on 5,000 shared test episodes). The Bayes planner scores 74.12%; the exact optimum is 74.14%. Fixed-setting Monte Carlo reaches 90.09%, close to the optimal priority rule.

The cohorts and tuning budgets differ between the studies; the agent-state extension uses about 17 times the earlier training budget. Report each cohort separately. Detailed protocols, seed-level uncertainty, negative results, and limitations are preserved in:

- [Original study analysis](docs/results.md) and [reproduced evidence](results/reproduction-001/README.md).
- [Extension protocol and analysis](docs/learning_extension.md) and [extension evidence](results/learning-extension-001/README.md).
- [Agent-state protocol and analysis](docs/agent_state_extension.md) and [confirmation results](results/agent-state-extension-001/results_table.md).
- [Independent full rerun and raw-record audit](results/agent-state-reproduction-001/README.md).
- [Attribution and sources](docs/attribution.md).

## Setup and checks

Use Python 3.9 or newer, from the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
bounded-memory --setting context --show-config
python -m pytest -q
ruff check src scripts tests
ruff format --check src scripts tests
```

GitHub Actions runs these checks on Python 3.9 and 3.12. To format edited Python files, use `ruff format src scripts tests`.

For a small run using the real environment:

```sh
bounded-memory --run-experiment runs/live-001 \
  --experiment-config configs/smoke.json \
  --environment-factory bounded_memory.environment:make_environment
```

Use a fresh output directory each time. Smoke settings verify execution; their values are not tuned for scientific comparisons.

## Results dashboard

Explore the saved studies, paired seed comparisons, learning curves, answer errors, and a seeded memory-decision replay in a local graphical interface:

```sh
bounded-memory-dashboard
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). If the command is unavailable after updating the repo, reinstall with `python -m pip install -e '.[dev]'`. The dashboard keeps cohorts separate and uses labelled planner/baseline replays rather than claiming to load unsaved Monte Carlo models.

Download figures from the interface, or export six figures in PDF/SVG/PNG with captions and LaTeX snippets:

```sh
bounded-memory-dashboard --study agent-state --export-report artifacts/report-figures-001
```

See [the dashboard guide](docs/dashboard.md). No additional runtime dependencies or frontend build are required.

## Reproduction and APIs

[Reproduction commands](docs/reproduction.md) cover the original study, evidence regeneration, and software smoke workflow. The [extension guide](docs/learning_extension.md) describes its separate pilot and confirmation sequence. The same guide includes the full agent-state rerun, its numerical audit, and portable marginal-credit inputs. Full studies take substantially longer than smoke runs.

- [Learner API](docs/q_learning.md): action selection, updates, and persistence.
- [Training API](docs/training.md): environment factories and post-episode reward transforms.
- [Runner](docs/runner.md): CLI, checkpoints, and held-out evaluation.
- [Experiment configuration](docs/experiments.md): settings, disjoint seeds, provenance, and logs.
- [Stream generator](docs/stream.md) and [baseline decisions](docs/baseline_decisions.md).

## Repository layout

```text
src/bounded_memory/  Environment, learners, reward transforms, shared utilities
scripts/             Reproduction, exploratory experiments, and figure exports
configs/             Versioned experiment inputs and selected settings
tests/               Unit and integration checks with handcrafted fixtures
docs/                Specifications, protocols, and analyses
results/             Preserved compact evidence and executed-source snapshots
runs/                Generated raw records and checkpoints (ignored by Git)
artifacts/           Generated figures and evidence bundles (ignored by Git)
```

Saved evidence includes code snapshots and provenance from the executed experiments. Preserve these historical records when editing current source. The project builds on an earlier proposal and literature survey; external ideas and implementations are credited in the attribution log.
