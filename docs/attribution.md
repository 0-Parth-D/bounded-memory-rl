# Attribution log

The December 1 exploratory extension (`episodic_control.py`, `marginal_credit.py`, associated tests, and pilot/final helpers) was prepared with Codex assistance. Monte Carlo control and visit-based step sizes are established methods; potential-difference motivation is attributed to Sutton/Barto and Ng/Harada/Russell in `docs/learning_extension.md`. These are post-hoc extensions, not claimed as novel general RL algorithms. Original study outputs are preserved.

Independent evidence regeneration, the non-overwriting tuning option, reproduction/plotting helpers, numeric verification, and sampled-coverage correction were prepared with Codex assistance on November 30, 2026. Selected settings were held fixed for final-run reproduction; rerunning the same test manifests is a reproducibility check, not additional independent test evidence.

The executable multi-seed runner, labeled fake smoke environment, model/metadata integrity checks, CLI commands, integration tests, and documentation were prepared with Codex assistance on November 28, 2026. Smoke outputs verify software execution only; they are not results for the proposed memory-management task. No actual hindsight algorithm was substituted by the runner.

Experiment configuration, exploration scheduling, disjoint seed manifests, run provenance/metric/trial logging, the run-preparation CLI, tests, and documentation were prepared with Codex assistance on November 28, 2026. The smoke configuration is illustrative, not selected by validation; no tuning trials or experimental performance are claimed.

The memory and baseline modules (`memory.py`, `credit.py`, `baselines.py`, `rollout.py`, their tests, and `docs/baseline_decisions.md`) were written with the help of an AI coding assistant on November 30, 2026, implementing the team's contract. Pranav Daware reviewed the code and tests. The hindsight-credit rule is the team's own simple provenance heuristic motivated by RUDDER and Memory-R1/Mem-T, not a reimplementation of those methods. FIFO, recency, and priority replacement rules are standard cache-replacement ideas; no third-party code was copied.

Integration work (`environment.py`, `study.py`, `redistribute_credit_with_loss` in `credit.py`, their tests, `docs/results.md`, README reproduction commands) was written with the help of an AI coding assistant on November 30, 2026, and reviewed by Pranav Daware. The environment joins `stream.py` with `memory.py`; learning runs use the shared runner and Q-learning implementation unchanged. The loss-debit credit variant was added after pilot runs showed plain write credit failing; it is the team's own heuristic, related in spirit to return decomposition in RUDDER, not a reimplementation of it.

The design is based on Parth Deshmukh and Pranav Daware's CSCE 642 project proposal (October 3, 2026) and literature survey (November 9, 2026). These are prior coursework, not newly completed experiments.

Initial package scaffold, configuration defaults, collaboration plan, and draft implementation contract were prepared with Codex assistance on November 28, 2026.

Shared contracts and tabular Q-learning implementation, tests, and usage documentation were also prepared with Codex assistance on November 28, 2026. The learner implements the standard Q-learning update discussed in the proposal/survey; this is not a newly proposed learning algorithm. No third-party algorithm source was copied into this implementation.

The complete-episode training/evaluation loop, fake-environment integration tests, and associated documentation were prepared with Codex assistance on November 28, 2026. Fake-environment outcomes are software checks, not measured project results.

Seeded fact/quiz generation, configuration validation, CLI export, generator tests, and documentation were prepared with Codex assistance on November 28, 2026, implementing the team's prior proposal. Distribution checks are software verification, not policy-performance experiments.

No third-party algorithm source code has been incorporated at scaffold creation. NumPy, Gymnasium, Matplotlib, and pytest are declared dependencies; executed dependency versions and source snapshots are recorded with the preserved evidence. Dependency declarations alone do not establish reproducibility.
