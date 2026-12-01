# Project work plan and progress checklist

Both members work independently on their own schedules, review each other's changes, and jointly test the integrated project. There are no dated checkpoints or required working hours. Ownership identifies the lead, not exclusive authorship. Rebalance supporting tasks if actual effort differs.

Checked items are implemented and verified locally, or explicitly confirmed in the conversation. Unchecked items remain to do or need confirmation. Partner progress outside this checkout is unknown; unchecked partner tasks do not imply no work has been done elsewhere. Software checks and mock data are not scientific experiment results.

All core modules are integrated and the local suite has 130 passing tests. Experimental results are documented in [results.md](results.md); the report, video, and final submission checks remain.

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

Pranav's memory, hindsight-credit, baseline, and rollout modules have been reviewed and merged into `main` through PR #5. Ambiguous baseline choices are listed in [baseline_decisions.md](baseline_decisions.md).

Independent endpoint: the reward-transform, baseline, and memory/scoring modules are independently tested against the documented records. The same Q-learning implementation is used for both feedback methods.

## Shared

Integration, tuning, final runs, and analysis have been merged into `main`; see [results.md](results.md). Independent local regeneration is complete: all 72 tuning trials, both ten-seed final studies, and supplementary checks are preserved in [results/reproduction-001](../results/reproduction-001/README.md). The report and video remain. The [fresh-test learning extension](learning_extension.md) is also complete.


- [x] Set up the repository, Python scaffold, shared interfaces, sample trajectory, and contract tests.
- [x] Integrate the environment, learner, hindsight credit, and baselines; verify correct behavior and no hidden-information leakage.
- [x] Select settings on validation data, then run both settings across ten training seeds with matched test episodes and reproducible outputs.
- [x] Produce plots and statistical comparisons; analyze accuracy, learning speed, missing/stale errors, and failure cases.
- [ ] Write and proofread the LaTeX report with at least ten citations, parameter-selection details, attribution, limitations, and required author information/links.
- [ ] Create the five-minute unlisted video and verify the final code/package runs from a clean checkout; submit the report/package and separate individual contribution PDFs.

Report setup remains deferred. The assignment deadline is December 4 at 11:59 p.m.; confirm the Canvas timezone. Detailed interfaces and experiment rules remain in the other project docs.
