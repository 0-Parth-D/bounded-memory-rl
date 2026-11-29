# Project context for Pranav

## What we are investigating

Our CSCE 642 practice project is **Q-Learning for Bounded Memory Management**. It is a small controlled study inspired by memory management in LLM agents. The core implementation uses symbolic facts, not an LLM. It needs Python and CPU compute, not a GPU or paid API.

The research questions are whether tabular Q-learning can learn useful retention policies under delayed feedback, how it compares with simple replacement rules, and whether assigning successful answers to earlier writes improves learning speed or introduces failure cases. An improvement is a hypothesis, not a promised result.

The agreed scope comes from our October 3 proposal and November 9 literature survey. No scope changes have been agreed. The repository currently has validated configuration, a package entry point, documentation, a shared sample trajectory, typed shared records/protocols, a tested tabular Q-learning agent, training/evaluation functions, seeded stream generation, and CI scaffolding. Memory/scoring, the live environment adapter, baselines, hindsight-credit function, and full experiments are not implemented. There are no measured project results yet. See [agent usage](q_learning.md), [training integration](training.md), and [generation API](stream.md) for the implemented APIs. The training callback already accepts your future hindsight function.

The [experiment configuration/logging layer](experiments.md) also provides a validated learning configuration and exploration schedule, disjoint manifests, run provenance, metric records, and validation-trial logging. The [runner](runner.md) now executes multiple training seeds, periodic validation, model saving, and saved-model evaluation through an injected factory. Both CLI commands have been verified with the labeled fake environment. The preparation command still creates input/provenance files only. Smoke defaults have not been tuned; no scientific run is claimed. Your live environment factory and hindsight callback can be attached without changing the runner.

## What one episode does

The agent sees eight facts one at a time but can keep only two. A fact has a key, value, and version. A/B/C can be queried later; D is a distractor. Initially, A/B/C appear in random order. The remaining five positions are distractors, updates, or repetitions with probabilities 0.3/0.3/0.4. Each queryable key can be updated once to a different value. Repetitions show its current version.

For every incoming fact, the agent chooses skip or write to one of the two memory slots. Writing replaces the selected slot; an existing copy of that key in another slot is cleared. At the end, four questions query keys independently with replacement. Exact lookup answers from final memory; absent or stale entries are wrong. Earlier writes matter because later decisions can preserve or destroy the only usable answer.

The observation contains incoming key/version, the two stored key/version pairs, and time remaining. Values stay in memory for scoring but do not enter the Q-table. The context setting also exposes capped appearance counts. Future facts, final questions, true latest values for discarded keys, and hidden hot-key identity are unavailable to the policy. These compressed observations need not be Markov, so do not claim standard Q-learning convergence guarantees apply directly.

## Two agreed settings

- **Fixed:** quiz probabilities for A/B/C are 0.6/0.3/0.1. Keeping latest A and B gives an attainable expected-score ceiling of 0.9. Here the question is learning speed and robustness relative to a priority baseline, not exceeding that ceiling in expectation.
- **Context:** each episode has a uniformly chosen hidden hot key. Its quiz and repetition probability is 0.6; each other key has probability 0.2. Capped appearance counts provide imperfect evidence. The known-hot-key reference is 0.8; a fixed two-key priority rule averages about 0.667. The 0.8 reference assumes privileged knowledge and is not a guaranteed attainable learner score.

These are expected accuracies. A particular four-question quiz can score 1.0 even when its policy's expected accuracy is below 1.0.

## The learning comparison

Both methods collect complete episodes, then process transitions in chronological order with the same tabular Q-learning rule and gamma=1. The terminal bootstrap is zero. Exploration is epsilon-greedy; final evaluation is greedy with learning disabled. Learning rate and exploration settings are not yet selected: use separate validation data and record how many configurations were tried.

In the terminal-reward method, rewards are zero until the final action, then equal quiz accuracy. In hindsight write credit, each correct question contributes 1/N to the write that produced its surviving entry. The relabeled rewards replace original rewards and sum to the same terminal accuracy. Provenance is available to reward construction during training, never action selection.

Example: write A at step 0, write B at step 1, then skip everything else. If the quiz is A/B/A/C and final A/B are current, terminal accuracy is 0.75. Hindsight rewards are 0.5 at step 0, 0.25 at step 1, and zero later. This exact example is committed as the shared fixture.

The heuristic can fail: later skips preserve useful memory but receive no direct write credit, and harmful overwrites receive no explicit penalty. Moving reward earlier removes that reward from some later actions' return-to-go. Equal episode totals do not establish equivalent Q-learning behavior. Negative results remain useful if analyzed carefully.

## Your independent work and Parth's work

You own **hindsight-credit relabeling and the five baseline policies**, with their tests. Implement `redistribute_credit(trace)` as a pure function accepting the shared `EpisodeTrace` dataclass and returning new `Transition` records. Import these types from `bounded_memory.contracts`; use `load_trace()` to load the JSON fixture. You can build and test it immediately with the committed trajectory and additional handcrafted cases, without Parth's learner or a working environment. The baselines use scripted observations for independent tests. The policies are random replacement, FIFO, update-aware recency, estimated query priority, and the context seen-count rule.

Parth owns **standard Q-learning, the shared training loop, configuration, and learner tests**. His loop accepts a reward-transform callback: identity for terminal reward, your function for hindsight. Both feedback methods use this same learner, exploration rules, and update order. Your function changes rewards only; you do not need to implement another Q-learning agent.

The environment, evaluation, plots, and interpretation are shared. For independently testable environment support, Parth leads seeded stream/quiz generation in `stream.py`; you lead memory actions, exact scoring, and write provenance in `memory.py`, tested on explicit input data. Integrate these with a thin Gymnasium adapter when ready, agreeing who edits it. Evaluation/plotting tasks can be claimed by either member and developed with clearly labeled mock metrics, which must never be presented as experimental results.

See [the independent development guide](independent_development.md) for exact interfaces and [the work split](work_plan.md) for responsibilities. Neither member has dated checkpoints or needs the other's unfinished modules to begin building and unit-testing their own. Make interface changes together. Full experiments require integration of both tracks and the environment; fixture-only tests are not a substitute for scientific results.

## What makes the final result credible

Compare methods on matched held-out streams and quizzes, across ten training seeds, with uncertainty across seeds. Keep validation/test seeds distinct, learning disabled during evaluation, and training budgets/update order matched. Save configurations, raw metrics, dependency versions, and code revision. Report final accuracy, learning curves/area, missing versus stale errors, and table coverage. Log hyperparameter choices honestly.

Our contribution is our implementation and controlled analysis. Memory-R1, Mem-T, RUDDER, and other literature motivate the study; our simple provenance heuristic is not a reimplementation of those full methods. Use the existing survey as the starting bibliography, verify references when writing the report, and credit all reused code and ideas.

## Collaboration and submission context

Parth has created a private GitHub repository and will push the scaffold himself. Use branches and review each other's changes. Run the README setup locally after cloning. Keep generated runs out of git and record your actual contributions as you work. The report will use LaTeX, but report setup is deferred.

The supplied assignment asks for source code and runnable instructions, a conference-style report with at least ten full references, experiment results with statistical uncertainty, a five-minute unlisted video linked near the start of the report, and individual contribution PDFs submitted separately. If the repository remains private, prepare the project ZIP required by the assignment. Submission is due December 4 at 11:59 p.m.; verify Canvas timezone. Optional LoCoMo/LLM/DQN work stays deferred until the core is complete.
