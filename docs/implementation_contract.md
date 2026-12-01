# Shared implementation contract

This is the integration agreement, based on the submitted proposal. Review any ambiguity together before changing behavior. Shared data records and callable protocols are implemented in `src/bounded_memory/contracts.py`; Q-learning, basic training/evaluation, and stream generation are also implemented. Memory/scoring, the live environment adapter, baselines, and both hindsight transforms are integrated and tested; measured evidence is available in [results/reproduction-001](../results/reproduction-001/README.md). See [independent_development.md](independent_development.md) for shared imports and [stream.md](stream.md) for generated-data records. Preserve schema version 1 and review changes together.

## Episode generation and action semantics

Use `EnvironmentConfig` for proposal defaults. Queryable keys are A, B, C; D is a distractor. Versions begin at 0 and increase to 1 on the single allowed update. Values are integers in 0..2 and an update must change the value.

Generate the whole stream and quiz independently of policy actions, using an episode seed. Use separate RNG streams for data generation and policy exploration so changing actions cannot change the test episode. Persist a seed manifest and configuration; explicit saved episode fixtures support cross-module checks.

The first three facts introduce A/B/C in a uniformly random order. Remaining facts follow the proposal's distractor/update/repetition mixture. Updates choose uniformly among keys not yet updated; with no eligible keys, generate a repetition. Repetitions use the current value/version. In context episodes, sample a hidden hot key uniformly; repetition and query probabilities favor it as specified in the config. Fixed-setting repetitions choose A/B/C uniformly. Quiz draws are independent with replacement.

Actions are `0=skip`, `1=write slot 0`, `2=write slot 1`. Writing clears another slot holding the same key and replaces the selected slot. Skip preserves all slots. Empty slots do not force a write. Track the zero-based decision index that produced every stored entry, including repeated writes, for hindsight attribution.

## Environment and policy boundary

Target a Gymnasium `MemoryEnv` with `reset(seed=...)` and `step(action)`, returning the standard Gymnasium tuples. All eight incoming facts receive an action; termination follows the eighth action, not an additional quiz action. There is no time-limit truncation in the base experiment. Use a consistent terminal observation without a pending incoming fact.

Use an immutable, hashable observation tuple containing incoming key/version, each slot's key/version or empty marker, remaining decisions, and capped counts in the context setting. Remaining decisions includes the current decision (8 down to 1). Count the current incoming queryable key before exposing its observation; counts include initial introductions, repeats, and updates, capped at 2. D does not affect these counts. Values remain in memory for scoring but outside the policy observation.

Policies receive the observation and their own RNG/state only. Hidden hot key, future stream, quiz, ground truth, and provenance must never enter policy action selection. Evaluation/training bookkeeping may inspect privileged metadata after the episode. Baselines may retain insertion/recency bookkeeping needed for their stated rules; the seen-count rule must use the same capped counts as Q-learning. Explicitly document that these are operational policy baselines, not identical internal representations.

Use the shared `Transition` record containing observation, action, reward, next observation, and termination. Evaluation records should also contain per-question correct/missing/stale outcomes, final surviving write indices, and the frozen episode definition. Training provenance must be separate from the observation encoder. The Gymnasium adapter exposes the completed shared `EpisodeTrace` in terminal `info["episode_trace"]`; action selection receives only the observation.

## Baseline conventions

Except for random replacement's eviction, use deterministic ties with key order A, B, C, D and lowest slot index. Update a matching key in place, then prefer empty slots before eviction. FIFO preserves insertion age on updates; recency refreshes write age on updates. Estimated priority assigns D probability zero and uses training quizzes to estimate A/B/C frequencies. Freeze estimates before evaluation; replace only for strictly higher priority. Seen-count also gives D lowest priority and uses capped counts with the agreed key tie-break. Reset baseline bookkeeping each episode.

## Reward, learning, and scoring

Original rewards are zero until termination, when reward is correct answers divided by four. Missing and stale are disjoint incorrect outcomes: absent key versus stored noncurrent version. Expected score is a diagnostic computed from final correct/latest entries and true query probabilities, not a replacement training reward.

Both Q-learning variants collect complete episodes and update transitions in chronological order. Gamma is 1; the terminal bootstrap is zero. Select learning rate and exploration schedule on validation seeds, log all trials, then freeze before final test evaluation. Do not invent tuning claims for first-choice defaults.

For hindsight, assign each correct question's 1/N credit to the transition whose write produced its surviving entry. These relabeled rewards replace all original rewards, including the terminal reward. Their sum must equal original quiz accuracy. Skips receive no direct provenance credit. Equal total return does not ensure equivalent Q-learning behavior with future-dependent labels.

## Experiment outputs

Evaluate all methods on identical held-out streams and quizzes, with greedy action selection and learning disabled. Keep training, validation, and test seed sets distinct. Use ten independent training seeds. Save complete configuration, code revision, dependencies, training seed, evaluation manifest, checkpoint episode, accuracy, missing rate, stale rate, and runtime. Preserve per-seed metrics and compute intervals across seeds, not by treating checkpoints as independent runs. Define the curve-area normalization and interval method before final reporting.

Baselines with randomness need their own recorded RNG seeds. Priority estimates use an explicitly recorded training quiz budget. Record Q-table size/coverage and training budgets so state sparsity can be analyzed. Keep any variations separate from the main result and change one factor at a time.
