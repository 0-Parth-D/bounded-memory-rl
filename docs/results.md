# Original study results (final runs, November 30, 2026)

Real project results from `MemoryEnv`, not mock or smoke data. The independently regenerated final-run summaries and figures are preserved in [results/reproduction-001](../results/reproduction-001/README.md); full local raw records are under `runs/reproduction-001/`. Regenerate with the commands in the README. Raw per-episode metrics are in `runs/final-SETTING/` and the figure, table, and `summary.json` are in `artifacts/` (both git-ignored).

A separate December 1 [fresh-test extension](learning_extension.md) improves the learner with marginal memory credit. The tables below remain the original cohort; compare methods within a cohort.

## Protocol

- **Methods:** terminal-reward Q-learning, hindsight write credit, hindsight write credit with loss debit (added after pilots; see below), and five baselines. All three learners use the shared `QLearningAgent` and `runner.run_experiment` unchanged (gamma = 1, epsilon-greedy, chronological updates). Learning rates and exploration schedules are tuned separately per method using the same grid and tuning budget. These are comparisons of separately tuned methods, not an ablation that holds hyperparameters fixed while changing only rewards.
- **Budget:** 30,000 training episodes per run. Epsilon decays from 1.0 to 0.05.
- **Seeds:** 10 training seeds per method. All methods share one seed manifest (same training episodes per run index, same 500 validation and 2,000 test episodes). Test episodes were used only once, for the final policies.
- **Evaluation:** greedy, learning off, original quiz reward. Learning curves use the validation episodes every 2,000 training episodes. Final numbers use test episodes.
- **Uncertainty:** 95% Student-t interval across the 10 training seeds (each seed's mean over 2,000 test episodes is one sample). Method comparisons are paired by seed.
- **AUC:** trapezoid area under the validation curve (including the untrained point at 0) divided by the budget.
- **Baselines:** evaluated on the same validation/test episodes. Estimated priority is fitted per run on that run's 30,000 training-episode quizzes. Random uses that run's agent seed. FIFO, recency and seen-count are deterministic, so their interval is 0.

## Hyperparameter selection

Grid search on validation episodes only (separate tuning seed manifest, 3 runs per configuration, full 30,000-episode budget): alpha ∈ {0.05, 0.1, 0.2, 0.5} × epsilon reaching its minimum at {25%, 50%, 90%} of training. That is 12 configurations per method, 36 per setting, 72 in total, all logged in `runs/tune-SETTING/trials.jsonl`. Selection rule: highest mean final validation accuracy. The selections are committed in `configs/selected/`.

| setting | terminal | hindsight | hindsight + loss |
|---|---|---|---|
| fixed | α 0.5, 50% (0.772) | α 0.5, 50% (0.464) | α 0.1, 90% (0.886) |
| context | α 0.5, 90% (0.614) | α 0.05, 90% (0.524) | α 0.05, 90% (0.683) |

Terminal's best alpha was the largest in the grid, so 6 more configurations were run (alpha 0.8 and 1.0, same seeds). All were worse: best 0.698 (fixed) and 0.575 (context). The selection was not changed (`runs/boundary-SETTING/`).

## Main results (test set)

| setting | method | test accuracy | missing | stale | AUC (val) | Q-table size |
|---|---|---|---|---|---|---|
| fixed | terminal | 0.759 ± 0.023 | 0.212 ± 0.026 | 0.030 ± 0.012 | 0.682 ± 0.009 | 1330 |
| fixed | hindsight | 0.448 ± 0.017 | 0.543 ± 0.018 | 0.009 ± 0.003 | 0.422 ± 0.006 | 1336 |
| fixed | **hindsight + loss** | **0.883 ± 0.012** | 0.111 ± 0.011 | 0.007 ± 0.007 | **0.833 ± 0.004** | 1336 |
| fixed | priority baseline | 0.899 | 0.101 | 0.000 | — | — |
| fixed | random / FIFO / recency | 0.489 / 0.471 / 0.482 | ≈0.5 | 0.000 | — | — |
| context | terminal | 0.617 ± 0.006 | 0.369 ± 0.006 | 0.013 ± 0.003 | 0.546 ± 0.005 | 3336 |
| context | hindsight | 0.516 ± 0.011 | 0.483 ± 0.011 | 0.001 ± 0.000 | 0.474 ± 0.010 | 3350 |
| context | **hindsight + loss** | **0.686 ± 0.006** | 0.310 ± 0.005 | 0.004 ± 0.003 | **0.626 ± 0.005** | 3435 |
| context | seen-count baseline | 0.718 | 0.281 | 0.000 | — | — |
| context | priority baseline | 0.666 ± 0.006 | 0.334 | 0.000 | — | — |
| context | random / FIFO / recency | 0.538 / 0.537 / 0.548 | ≈0.46 | 0.000 | — | — |

Paired test-accuracy differences (mean ± 95% interval over seeds):

| comparison | fixed | context |
|---|---|---|
| hindsight − terminal | −0.310 ± 0.028 | −0.101 ± 0.011 |
| hindsight + loss − terminal | +0.124 ± 0.024 | +0.069 ± 0.007 |
| hindsight + loss − best baseline | −0.016 ± 0.012 (vs priority) | −0.032 ± 0.006 (vs seen-count) |
| terminal − best baseline | −0.140 ± 0.023 | −0.101 ± 0.006 |

Sanity checks: the priority baseline scores 0.899 in the fixed setting (theory 0.9) and 0.666 in context (theory ≈0.667). On the first 300 test episodes per run, mean greedy-state coverage ranges from 0.999958 to 1.0 across methods/settings and rounds to 1.000. Fixed-setting plain hindsight encounters one unseen observation among 24,000 sampled decisions; the other five learner/setting combinations have no unseen observations in this sample (see the [coverage audit](../results/reproduction-001/coverage-audit.json)). This does not establish coverage of all 2,000 test episodes, of alternative actions, or of the full observation space; it cannot rule out insufficient training coverage as a contributor to the performance gaps. The total runtime of the final runs was about 1–1.5 minutes per method per setting.

## What the results say

1. **Plain hindsight write credit fails.** It is worse than terminal reward in both settings and in fixed it is even below random replacement. This pattern is consistent with the known limitation: the credit for a useful entry is paid at the write, so a later step that overwrites it loses nothing in its own return-to-go, while writing anything new can still earn credit. The high missing-answer rate (0.54 in fixed) is consistent with excessive overwriting; it does not by itself establish a causal mechanism. Moving reward earlier conserves the total return but changes which actions look good.
2. **Loss debit substantially improves the separately tuned comparison.** When a step destroys an entry still holding the latest version of a quizzed key, it returns that credit (−1/N at that step, +1/N at the original write). The return still equals quiz accuracy. This is the best learner in both settings, fastest in AUC, and nearly matches the hand-written priority rule in fixed (0.883 vs 0.899). It uses only information in the trace (incoming versions and quiz keys), not anything the policy sees.
3. **Terminal reward learns, but slowly and noisily.** Across seeds it varies most (±0.023 in fixed), and it is still rising at 30,000 episodes.
4. **In the context setting no learner beats the seen-count rule (0.718),** even though the observation contains the same capped counts. Known-hot-key reference is 0.8.

## Budget check: is learning limited by training length?

Selected settings, 3 runs, validation only, separate seed manifest (`runs/budget-SETTING/`):

| setting | method | 30k | 100k | 200k |
|---|---|---|---|---|
| fixed | terminal | 0.765 ± 0.093 | 0.807 ± 0.171 | 0.845 ± 0.093 |
| fixed | hindsight + loss | 0.880 ± 0.018 | 0.852 ± 0.087 | 0.855 ± 0.108 |
| context | terminal | 0.626 ± 0.015 | 0.635 ± 0.026 | 0.652 ± 0.023 |
| context | hindsight + loss | 0.700 ± 0.013 | 0.706 ± 0.032 | 0.703 ± 0.017 |

Mean terminal-reward performance increases at longer budgets in these checks, suggesting that training budget may contribute to its gap. Loss debit shows no consistent mean improvement beyond 30k, and its fixed-setting intervals widen. These checks also change the exploration timescale and generated held-out manifest with budget; with only 3 seeds and wide intervals, they are indicative rather than a controlled proof of budget limitation or a plateau.

## Follow-up ideas from the original study

The statuses below describe the original study. Later Monte Carlo and visit-decay experiments are documented in the [marginal-credit](learning_extension.md) and [agent-state](agent_state_extension.md) extensions.

| idea | status | evidence / reasoning |
|---|---|---|
| Debit overwrites of still-correct entries (loss debit) | **tested, adopted as third method** | +0.124 (fixed) and +0.069 (context) over terminal, paired across 10 seeds |
| Longer training for terminal reward | tested (validation) | 0.765 → 0.845 in fixed at 200k; still below loss debit at 30k |
| Larger learning rate for terminal | tested (validation) | alpha 0.8 / 1.0 worse than 0.5 |
| Decaying learning rate per state-action (1/visits) | not tested | would reduce the late-training variance seen in the budget check; requires a learner change |
| Multi-step / Monte Carlo targets or eligibility traces for terminal reward | not tested | with gamma = 1 and 8 steps, one-step bootstrapping propagates the single terminal reward slowly; also a learner change |
| Mix terminal and loss-debit rewards (convex combination, still return-conserving) | not tested | could keep loss debit's speed while letting terminal reward correct its remaining bias in context |
| Credit for skips that preserve an answer | not tested | the remaining bias of loss debit: preserving skips still get no explicit credit; likely why it stops below seen-count in context |

## Limitations

- Observations are compressed and need not be Markov (the hot key is hidden), so tabular Q-learning convergence guarantees do not apply.
- Tuning used its own seed manifest (master seed 20261130). The final runs use another (master seed 642), so neither the final validation curves nor the test numbers reuse tuning episodes.
- Loss debit was designed after seeing pilot results on the same environment. It was then tuned and evaluated with the same protocol as the other methods, but it is a post-hoc method, and is analyzed as exploratory.
- The hindsight methods use privileged post-episode information (quiz and provenance) to build training rewards only; the policy never sees it.
