# Exploratory learning extension

This December 1 extension is separate from the original reproduced study. Original outputs and selected settings remain unchanged. All extension choices are validation-driven; the final confirmation uses a new seed manifest. No improvement or baseline superiority is assumed before confirmation.

## First pilot: return targets and step sizes

Every-visit on-policy Monte Carlo control uses a complete sampled return for each action, rather than a bootstrapped one-step target. It shares the original action-selection implementation. The optional learning rate is alpha / N(o,a)^p, where p=0 gives a fixed step and p=0.6 gives visit decay. TD at p=0 is regression-tested against the original Q-learning agent.

This is standard Monte Carlo control, not a novel algorithm; see Sutton and Barto, Reinforcement Learning: An Introduction, Chapter 5 ([author textbook draft](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)). The project contribution is the controlled comparison in this memory task.

The first pilot predeclared alpha in {0.1, 0.5}, fixed/decaying TD and MC, and the original write-credit/loss-debit controls. All used 30,000 episodes, three training seeds, the same epsilon schedule, and 1,000 fresh validation episodes. Master seed 20261201 was checked for overlap with earlier study manifests. Test episodes were not evaluated.

Full-return learning improved over matched terminal TD on validation (selected MC: 0.855 fixed, 0.645 context; selected TD: 0.770 fixed, 0.627 context), but did not beat the loss-debit control. Preserve this negative outcome rather than presenting only the successful follow-up. Raw pilot records and checkpoints are under `runs/learning-extension-001/pilot/`.

## Second pilot: marginal memory credit

Define C_t as the fraction of the episode's quiz questions that memory after the first t decisions could answer correctly, using the final latest versions. Empty initial memory has C_0=0. The new marginal reward is the difference C_after - C_before at each step. These differences telescope to the original final quiz reward.

The rule credits useful insertion/update, debits destruction of correct information, and assigns zero immediate gain to an identical rewrite. The old loss-debit rule can place positive credit on the last redundant rewrite of a continuously retained fact; marginal credit attributes the gain when it first becomes answerable. Both use the same post-episode trace information and never expose it to action selection.

A mixed variant uses (1-beta) times original terminal rewards plus beta times marginal rewards. The pilot compares beta=0 (terminal), beta=0.5 (mixed), beta=1 (pure marginal), and the original loss-debit reference, all at alpha in {0.05, 0.1, 0.5}. The schedule and 30,000-episode budget are identical. Each configuration uses three training seeds and 1,000 validation episodes, under fresh master seed 20261203. This separate pilot was registered after inspecting the first pilot; it is exploratory. Its test split was never evaluated.

The construction is related to [Ng, Harada, and Russell (ICML 1999)](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf). On the full presampled simulator, use the quiz-memory score as a nonterminal potential and zero terminal potential: adding the potential difference to original rewards gives these marginal rewards. The potential is privileged/future-dependent relative to the compressed policy observation. Return conservation is verified per trajectory; no convergence or local Bellman equivalence is claimed for the partially observable learner.

## Frozen final confirmation protocol

The second pilot passed its predeclared gate: a marginal candidate improved mean validation accuracy over the loss-debit reference by at least 0.005 in a setting. The following settings were frozen before any confirmation test evaluation:

- Fixed: terminal alpha 0.5; loss debit alpha 0.05; mixed marginal beta=0.5, alpha 0.1.
- Context: terminal alpha 0.5; loss debit alpha 0.05; pure marginal beta=1, alpha 0.05.

All use the unchanged original QLearningAgent, gamma=1, and epsilon decaying from 1 to 0.05 by 90% of 30,000 training episodes. Each method has ten independent training seeds. Estimated query priority is fitted independently per run on its 30,000 training quizzes (120,000 questions), then frozen. Methods and baselines share 4,000 new test episodes; 1,000 separate validation episodes support learning curves every 5,000 training episodes. Master seed 20261204 was checked against the previous pilots and original study manifests. The new method selects between six weight/alpha configurations, versus three alpha configurations for each reference; disclose this difference and retain the matched per-alpha pilot results.

The primary comparisons are marginal versus loss debit, terminal TD, and the strongest baseline (priority fixed, seen-count context), paired across training seeds. Intervals are 95% Student-t across seeds, conditional on the shared held-out episodes. The repeated original test set is not used here. No further tuning will follow this final evaluation. Final confirmation is complete. Pilot gains are kept separate from the following fresh-test results.

## Fresh-test results

All ten training seeds completed for every learner in both settings, with 4,000 matched new test episodes. Mean quiz accuracy and 95% seed-level interval half-widths:

- Fixed: terminal 78.48% ± 2.49 points; loss debit 88.75% ± 0.58; marginal (selected mix) 89.54% ± 0.43; priority baseline 89.84%.
- Context: terminal 62.88% ± 0.60 points; loss debit 68.94% ± 0.38; pure marginal 71.28% ± 0.25; seen-count baseline 72.20%.

Paired marginal-minus-loss improvements are +0.79 ± 0.67 percentage points in fixed and +2.34 ± 0.31 in context. Both intervals exclude zero in this exploratory comparison. The fixed marginal-minus-priority interval includes zero (-0.30 ± 0.43 points), which is not proof of equivalence or superiority. Context marginal remains below seen-count by 0.92 ± 0.25 points.

The new reward rule closes about 72% of the loss-debit-to-strong-baseline gap in each setting of this cohort. It approaches the fixed-setting retention bound and substantially improves context accuracy, without a demonstrated win over the strongest baselines. Do not compare raw values across the original and new cohorts as paired observations; seeds and selected settings differ.

Exploratory behavior diagnostics use the first 300 test episodes per training seed. Redundant in-place writes fall from 16.47% to 8.41% of decisions in fixed and from 15.08% to 6.75% in context. Redundant moves also decrease, but negative marginal-score changes are not universally lower. This supports a rewrite-credit interpretation, not a complete causal proof. Full diagnostic rates and per-seed values are retained in the summary.

See [verified extension evidence](../results/learning-extension-001/README.md), [complete numerical results](../results/learning-extension-001/results_table.md), and [report figure](../results/learning-extension-001/extension_results.pdf). The original study remains preserved separately. No further settings were tuned after the confirmation test evaluation.
