# Baseline decisions

The [implementation contract](implementation_contract.md) fixes the shared baseline rules: update a matching key in place, prefer the lowest-index empty slot before evicting, break ties by key order A, B, C, D then lowest slot (except random eviction), and reset bookkeeping each episode. It leaves the points below open. These are Pranav's proposed defaults, implemented in `src/bounded_memory/baselines.py`; **Parth to confirm or change in review**.

| Question | Decision | Reason |
| --- | --- | --- |
| Do random, FIFO, and recency store D facts? | Yes. | They are naive rules that do not know D is a distractor. Storing D is part of what they cost. |
| Does rewriting the same key/version count as an update for recency? | Yes, it refreshes write age. | The policy cannot tell a repetition from a no-op write; every write refreshes. |
| Does FIFO refresh age on in-place updates? | No (contract). | Insertion age only changes when a key enters a slot. |
| Should seen-count fill an empty slot with D? | No. D has priority 0. | D can never answer a question, and the contract gives it lowest priority. |
| Estimated priority: which keys fill an empty slot? | Only keys with estimated priority above 0. | D is fixed at 0; an A/B/C key never seen in training quizzes is also 0. |
| Priority rules: which stored key is evicted when two stored keys tie? | The later key in A, B, C order. | Follows the agreed key-order tie-break (A ranks above B ranks above C). |
| Priority rules: incoming ties the lowest stored key. | Skip. | Replacement requires strictly higher priority (contract). |
| Estimated priority `fit` input. | An iterable of training quizzes (each a sequence of keys). Callable once; estimates then freeze. The number of training questions is exposed as `training_questions` so the budget can be logged. | Prevents fitting on validation/test data by accident. |
| Random replacement RNG. | Takes its own `numpy.random.Generator`; `reset()` does not reseed it. | Record the seed with results; episodes draw fresh randomness. |
| Terminal observation passed to `act`. | Returns 0 (skip). | Nothing is pending; the rollout never asks in practice. |

Seen-count uses observation positions 7..9 (capped A/B/C counts, including the current fact) and refuses 7-integer fixed-setting observations.

These are operational policy baselines. Their bookkeeping (insertion order, write ages, fitted frequencies) is derived only from their own observations and actions, or from training quizzes for `fit`. They never see the quiz, hidden hot key, future facts, or provenance during an episode.
