# Q-Learning for Bounded Memory Management

CSCE 642 course project by Parth Deshmukh and Pranav Daware.

We study terminal-reward tabular Q-learning and hindsight write credit for retaining useful facts in a two-slot memory. Experiments will use the fixed-priority and hidden-hot-key settings from our proposal, alongside simple replacement baselines.

## Status

This repository currently contains a Python package scaffold, proposal defaults, typed shared interfaces with contract tests, a work split, and a GitHub Actions workflow. The environment, agents, experiments, and results are **not implemented yet**. The configuration command below works; it does not train a policy.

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

## Collaboration

Parth leads Q-learning and the shared training loop; Pranav leads hindsight-credit relabeling and baselines. Environment support is split into independently testable generation (Parth) and memory/scoring (Pranav) modules. Evaluation, plots, integration, and interpretation are shared. Both tracks can start from the committed fixture without waiting for the other's implementation.

- [Equal work assignments with flexible timing](docs/work_plan.md)
- [Partner context and scientific motivation](docs/partner_context.md)
- [Independent development and shared sample trajectory](docs/independent_development.md)
- [Shared interfaces and experiment rules](docs/implementation_contract.md)

Use one feature branch per task, open a pull request, and ask the other teammate to review before merging. Keep generated runs in `runs/` and artifacts in `artifacts/`; both are ignored. Commit configurations and small curated results needed to reproduce report figures. Never commit credentials or API keys.

## Attribution and submission

The scientific design comes from our previously submitted proposal and literature survey; these are prior coursework, not new implementation results. Record any reused external code, its source URL, license, and modifications in `docs/attribution.md`. The initial scaffold contains no copied third-party algorithm implementation. Track and disclose AI assistance according to course policy.

The final package still needs an executable training/evaluation workflow, reproducible results with uncertainty, a report with at least ten references, the unlisted five-minute video URL, and separate individual contribution PDFs. The report and LaTeX setup are deferred. Each teammate should keep an accurate record of their own work.

A private repository may not be accessible to the grader. Under the supplied assignment instructions, prepare a project ZIP if the repository stays private, and include the required links in the report. Do not assume the GitHub URL alone grants access.
