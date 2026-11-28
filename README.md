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
- **Baselines:** random replacement, FIFO, update-aware recency, estimated query priority, and a seen-count rule for the context setting.

Both learning variants use the same observations, Q-learning implementation, training budget, and chronological update order. Planned evaluation uses matched held-out episodes and ten training seeds, reporting accuracy, learning curves, seed-level uncertainty, missing/stale answer rates, and Q-table coverage. Hindsight credit may help or hurt learning; no improvement is assumed. Compressed observations can be partially observable, so standard fully observable Q-learning convergence guarantees are not claimed.

## Status

This repository currently contains a Python package scaffold, initial environment configuration, typed shared interfaces, a sample episode trajectory, contract tests, and a GitHub Actions workflow. The environment, agents, experiments, and results are **not implemented yet**. The configuration command below works; it does not train a policy. The core experiment requires no LLM or GPU.

## Local setup

From the repository root on macOS, using Python 3.9 or newer:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
bounded-memory --setting fixed --show-config
bounded-memory --setting context --show-config
```

Run `python -m pytest -q` for the shared contract tests. Without installing dependencies, run `PYTHONPATH=src python3 -m unittest discover -s tests -v`. GitHub Actions checks package installation, configuration output, and the tests. Training and evaluation commands will be documented when implemented.

## Project structure

```text
src/bounded_memory/       Package entry point, configuration, and shared contracts
tests/                   Contract tests and sample episode data
docs/                    Implementation specifications and background documentation
.github/workflows/       Automated package and test checks
```

The [implementation specification](docs/implementation_contract.md) defines environment behavior and evaluation rules. Shared records and callable protocols live in `src/bounded_memory/contracts.py`. The sample trajectory in `tests/fixtures/episode_trace.json` is handcrafted development data, not an experimental result.

Generated runs belong in `runs/` and artifacts in `artifacts/`; both directories are ignored by git. Preserve configurations, seeds, dependency versions, code revisions, and raw metrics needed to reproduce reported results.

## Attribution

The project design builds on an earlier proposal and literature survey. Sources, adapted code, licenses, and modifications are tracked in [the attribution log](docs/attribution.md). External ideas and implementations must be credited in project documentation and reports.
