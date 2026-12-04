# Project work plan and progress checklist

Both members work independently on their own schedules, review each other's changes, and jointly test the integrated project. There are no dated checkpoints or required working hours. Ownership identifies the lead, not exclusive authorship. Rebalance supporting tasks if actual effort differs.

Checked items are implemented and verified locally, or explicitly confirmed in the conversation. Unchecked items remain to do or need confirmation. Partner progress outside this checkout is unknown; unchecked partner tasks do not imply no work has been done elsewhere. Software checks and mock data are not scientific experiment results.

All core modules are integrated and the current suite has 155 passing tests. The original study, marginal-credit extension, and [agent-state extension](agent_state_extension.md) are complete.

## Parth

- [x] Implement and test tabular Q-learning: exploration, chronological updates, terminal handling, frozen evaluation, and model save/load.
- [x] Implement and test complete-episode training/evaluation with an injectable environment and reward-transform callback for hindsight credit.
- [x] Implement and test seeded stream/quiz generation for both fixed and hidden-hot-key settings.
- [x] Implement validated experiment configuration, epsilon scheduling, evaluation points, and disjoint training/validation/test seed manifests.
- [x] Implement reproducibility metadata and structured metric/trial logging, with a run-preparation command.
- [x] Build the executable experiment runner: fresh agents per method/seed, scheduled exploration, periodic validation, model saving, metric logging, and accurate completion/failure status.
- [x] Verify the full runner independently with a fake environment: reproducible runs, matched manifests, frozen evaluation, and executable run/saved-model evaluation commands. Real modules are connected through the integrated MemoryEnv.

- [x] Evaluate full-return/step-size controls and marginal memory credit, then confirm validation-selected rewards on ten fresh training seeds and new test episodes; preserve both studies and limitations.

## Pranav

- [x] Implement `credit.py`: pure `redistribute_credit(trace)` returning new shared transitions with surviving-write credit, preserving total return and all nonreward fields.
- [x] Test repeated questions, all-incorrect quizzes, final-step writes, overwritten entries, provenance indexing, and reward conservation.
- [x] Implement `baselines.py`: random replacement, FIFO, update-aware recency, estimated query priority, and the context seen-count rule.
- [x] Test update/eviction rules, deterministic ties, bookkeeping reset, and training-only fitting/frozen evaluation for estimated priority.
- [x] Provide a standalone baseline rollout adapter, tested with scripted inputs or a fake environment; it must not import Q-learning.
- [x] Implement `memory.py`: slot writes, duplicate clearing, exact scoring, and write provenance using explicit facts/ground truth; no dependency on the random generator or learner is required.
- [x] Test memory capacity, missing versus stale answers, repeated writes, and surviving-write provenance.
- [x] Implement the exact Bayes ceiling and observation-derived symmetric state; complete the frozen ten-seed Monte Carlo confirmation and preserve its results.

Pranav's memory, hindsight-credit, baseline, and rollout modules were merged through PR #5; the agent-state extension was reviewed and merged through PR #6. Ambiguous baseline choices are listed in [baseline_decisions.md](baseline_decisions.md).

Independent endpoint: the reward-transform, baseline, and memory/scoring modules are independently tested against the documented records. The original reward comparisons use the same Q-learning implementation; the later agent-state study separately evaluates Monte Carlo control at a larger budget.

## Shared

Integration, tuning, final runs, and analysis have been merged into `main`; see [results.md](results.md). Independent local regeneration is complete: all 72 tuning trials, both ten-seed final studies, and supplementary checks are preserved in [results/reproduction-001](../results/reproduction-001/README.md). The [fresh-test learning extension](learning_extension.md) and [agent-state confirmation](agent_state_extension.md) are also complete.


- [x] Set up the repository, Python scaffold, shared interfaces, sample trajectory, and contract tests.
- [x] Integrate the environment, learner, hindsight credit, and baselines; verify correct behavior and no hidden-information leakage.
- [x] Select settings on validation data, then run both settings across ten training seeds with matched test episodes and reproducible outputs.
- [x] Produce plots and statistical comparisons; analyze accuracy, learning speed, missing/stale errors, and failure cases.
- [x] Independently reproduce and audit the full agent-state confirmation (40 learner runs); archive raw records and verify installation, tests, and executable workflows from a clean source package. See [reproduction and submission checks](../results/agent-state-reproduction-001/README.md).
- [x] Add a read-only results dashboard, labelled episode demonstrations, and figure exports with captions and LaTeX snippets.

Detailed interfaces and experiment rules remain in the other project docs.
