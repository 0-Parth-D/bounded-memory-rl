# Agent-state extension: exact ceiling, symmetric agent state, unbiased targets

Exploratory extension started December 1, 2026, after the original study and Parth's [marginal-credit extension](learning_extension.md). Earlier results and test sets are unchanged and not reused.

## 1. The attainable ceiling (exact, no learning)

`src/bounded_memory/ceiling.py` computes the best expected accuracy any policy can reach without privileged information, by dynamic programming over the generator's known probabilities. Its state is decision step, memory contents, update status, repetition counts, and introduced keys. The hidden hot key enters only through a Bayesian belief: each repetition of a key triples its odds of being hot (0.6/0.2). Every public observation is a function of this history, so the value upper-bounds every learner and baseline in the project.

| setting | exact optimum | earlier "reference" | best hand-written rule |
|---|---|---|---|
| fixed | 0.9000 | 0.9 | priority (optimal) |
| context | **0.7414** | 0.8 (needs the hidden hot key; not attainable) | seen-count ≈ 0.722 |

`BayesOptimalPolicy` plays the DP policy from its own observations. Over 20,000 simulated `MemoryEnv` episodes it scored 0.8999 ± 0.0021 (fixed) and 0.7416 ± 0.0035 (context), matching the DP. It is a model-based planner that knows the generator, not a learner; it is used as the ceiling reference.

Consequence: in the fixed setting no method can beat the priority rule in expectation. In context the real headroom above seen-count is about 2 points, not 8.

## 2. Validation pilots (context, no test data)

All pilots used fresh seeds and validation episodes only; raw records are in `runs/agent-state-pilot/` (git-ignored).

1. **Agent-tracked state.** `src/bounded_memory/agent_state.py` wraps any learner and adds bookkeeping derived only from the agent's own observations: exact repetition counts (the public count is capped at 2 and mixes in updates, which carry no hot-key evidence) and update flags. The raw version made the table 4-5x larger and did not help marginal credit (0.708 public vs 0.695 at 30k).
2. **Symmetric relabelling.** Keys are exchangeable a priori in context, so `mode="rank_seen"` relabels keys by repetition rank (ties by first appearance). One table entry then serves every key permutation. Terminal-reward TD improved from 0.641 to 0.673-0.677 at 100k. Marginal credit stayed at about 0.71 for every state and budget, which suggests a bias from its quiz-dependent potential rather than an information or data limit.
3. **Unbiased targets.** Monte Carlo control with terminal reward (Parth's `EpisodicControlAgent`, alpha 0.5, step decay 0.6), and annealing marginal credit into terminal reward. Annealing did not help (0.705 at 200k). MC kept improving with budget.
4. **Budget scaling (5,000 validation episodes, references on the same episodes).** Planner 0.7454, seen-count 0.7214. MC + public state: 0.7308 (500k), 0.7305 (1M). **MC + symmetric agent state: 0.7433 ± 0.0018 (500k)**, 0.7431 (1M); +2.2 points over seen-count. The settings were chosen from these pilots; they were not grid-tuned.

## 3. Frozen confirmation protocol (fixed before any test evaluation)

Script: `scripts/agent_state_confirmation.py`. Master seed 20261208; seeds for each run come from their own RNG stream and are checked against the held-out seeds for overlap.

- Context learners (500,000 episodes, epsilon 1 to 0.05 by 90% of training, 10 seeds each): `mc_agent_state` (primary), `mc_public` (same learner without agent state), `td_marginal_public` (pure marginal credit, alpha 0.05, matched budget; tests whether the gain is only more data).
- Fixed learner: `mc_public`. Rank relabelling does not apply because A, B, and C have different query rates.
- References on the same 5,000 fresh test episodes per setting: Bayes planner, seen-count (context), priority fitted per run on its first 30,000 training quizzes, random, FIFO, recency. Learning curves use 1,000 validation episodes every 50,000 training episodes.
- Primary comparisons: `mc_agent_state` minus seen-count, minus `mc_public`, minus `td_marginal_public`, and minus the planner, paired by training seed with 95% Student-t intervals. Test is evaluated once; no tuning afterwards.

Learners use the unchanged `QLearningAgent` / `EpisodicControlAgent`; at action time they see only observations plus their own bookkeeping. The 500,000-episode budget is about 17x the original studies; compare within this cohort.

## 4. Results (test, evaluated once)

Evidence: `results/agent-state-extension-001/` (`summary.json`, `results_table.md`, `agent_state_results.png`, `held_out_seeds.json`, `provenance.json`). 5,000 fresh test episodes per setting, shared by every method; 10 training seeds of 500,000 episodes; ± is a 95% Student-t interval across training seeds.

| setting | method | test accuracy |
|---|---|---|
| context | exact optimum (DP) | 0.7414 |
| context | Bayes planner (same episodes) | 0.7412 |
| context | **mc_agent_state** | **0.7380 ± 0.0015** |
| context | mc_public | 0.7296 ± 0.0021 |
| context | seen-count | 0.7241 |
| context | td_marginal_public | 0.6943 ± 0.0056 |
| context | priority (fitted) | 0.6667 ± 0.0043 |
| fixed | exact optimum (DP) | 0.9000 |
| fixed | priority / Bayes planner (same episodes) | 0.9011 |
| fixed | mc_public | 0.9009 ± 0.0001 |

Paired differences (context): `mc_agent_state` minus seen-count **+0.0139 ± 0.0015**, minus `mc_public` +0.0084 ± 0.0028, minus `td_marginal_public` +0.0437 ± 0.0048, minus the planner −0.0033 ± 0.0015. Fixed: `mc_public` minus priority −0.0001 ± 0.0001.

What this shows:

- **Context: the learner now beats the best hand-written rule.** `mc_agent_state` reaches 99.6% of the exact optimum and recovers about 80% of the headroom between seen-count and the optimum. The planner still wins by a small, significant 0.33 points.
- **Both ingredients matter.** Unbiased Monte Carlo targets alone (`mc_public`) beat seen-count by 0.55 points; adding the symmetric agent state adds 0.84 more.
- **More data does not rescue marginal credit.** At the same 500,000-episode budget `td_marginal_public` stays below seen-count, and its validation curve falls from 0.722 (50k) to 0.709 (500k). This is consistent with the bias hypothesis from the pilots, not with a data limit.
- **Fixed: "equal to the baseline" is the optimum.** The DP proves priority is optimal (0.9), and the learner matches it within 0.01 points. No method can beat it in expectation.

Caveats:

- On the 1,000 validation episodes in the figure, `mc_agent_state` ends at 0.758, slightly above the planner's 0.7545 on the same episodes. No policy can beat the planner in expectation, so this is sampling noise and selection on a small set; the 5,000-episode test result (−0.33 ± 0.15 points versus the planner) is the one to report.
- The gain over seen-count shrank from +2.2 points on the 5,000-episode pilot set to +1.4 on the test set. Pilot numbers were used to choose settings and are optimistic.
- The 500,000-episode budget is about 17 times the original study's budget, so these numbers are not comparable with `results/reproduction-001` or `results/learning-extension-001`.
- The planner knows the generator's probabilities. It is a ceiling reference, not a competing learner.
