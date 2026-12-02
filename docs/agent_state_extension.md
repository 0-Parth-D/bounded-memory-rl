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

## 4. Results

Pending the confirmation run.
