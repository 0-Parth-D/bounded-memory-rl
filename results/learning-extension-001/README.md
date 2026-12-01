# Fresh-test learning extension evidence

The original study is preserved in `results/reproduction-001`. This extension investigates direct returns/step sizes and a targeted marginal retention reward, then confirms frozen choices on fresh data. No settings were changed after confirmation test evaluation.

## Outcome

Marginal credit improves over the matched loss-debit reference in both settings: +0.79 percentage points fixed and +2.34 points context, with paired 95% seed-level intervals excluding zero. Its test accuracy is 89.54% fixed and 71.28% context. Strongest baselines remain 89.84% and 72.20%. There is no demonstrated baseline superiority or formal equivalence claim.

See [the numerical table](results_table.md), [per-seed values and paired intervals](summary.json), [PNG figure](extension_results.png), and [vector PDF figure](extension_results.pdf).

## Protocol and selection

- First pilot: 24 configurations comparing TD/MC targets, fixed/visit-decayed steps, and original reward controls. Three training seeds and 1,000 new validation episodes per configuration; no test evaluation. Direct returns helped terminal reward but did not beat loss debit.
- Second pilot: 24 configurations comparing terminal, loss debit, pure marginal, and half-marginal rewards at three learning rates. Separate master seed; no test evaluation. Its prespecified validation improvement gate passed.
- Final confirmation: original unmodified QLearningAgent, 30,000 episodes, ten training seeds, 1,000 validation episodes, and 4,000 new test episodes. Methods/baselines use identical final data manifests. Master seed 20261204 is disjoint from the checked original/pilot manifests.
- Fixed selected marginal uses beta=0.5/alpha=0.1; context uses beta=1/alpha=0.05. Settings were frozen before scoring the confirmation tests.

`protocol.json` and `selected-final.json` preserve final choices. The pilot protocol/results/selection/status JSON files preserve all 48 pilot configurations and the unsuccessful alternatives. The marginal candidate has a larger selection space (six weight/alpha choices) than either reference (three alpha choices); disclose this and retain the matched per-alpha pilot comparisons.

## Diagnostics and limits

The summary includes behavior diagnostics on the first 300 test episodes per training seed. Redundant in-place writes are roughly halved; net negative memory-score changes are not uniformly lower. These are descriptive diagnostics, not proof of the entire learning mechanism.

Intervals summarize training-seed variability conditional on the common held-out episodes. Zero deterministic-baseline intervals do not remove population sampling uncertainty. Privileged quiz/final-version information builds training rewards only; action selection receives exactly the original public observations. The potential-difference motivation is standard and does not prove Q-learning convergence over compressed observations.

See [method details and source attribution](../../docs/learning_extension.md). Full raw records, seed manifests, checkpoints, and worker outputs remain in `runs/learning-extension-001/` (git-ignored). New scripts reproduce the pilots, frozen confirmation, and report figure. This is an exploratory follow-up, not a replacement of the original experiment or a new general RL algorithm.
