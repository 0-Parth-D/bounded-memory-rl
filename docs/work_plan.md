# Equal implementation work split

Both members work on their own schedules, implement independently, review each other's pull requests, and jointly test the final integrated project. These assignments are proposed defaults with comparable scope; swap whole tracks if preferred. Ownership identifies the lead, not exclusive authorship.

## Parth: Q-learning and the shared training loop

1. Implement `q_learning.py`: sparse Q-table, deterministic observation encoding, epsilon-greedy exploration, chronological episode updates, terminal masking, model save/load, and greedy evaluation with learning disabled.
2. Implement `training.py`: collect complete episodes through an injected environment interface, then optionally pass their traces through a reward-transform function before updating the same learner. Use an identity transform for terminal rewards and plug in Pranav's hindsight transform later. Do not implement a second learner for hindsight.
3. Prepare experiment configuration, training/validation/test seed manifests, and logging. Keep environment creation behind a factory so mock episodes work before integration.
4. Add learner/training tests: update arithmetic, chronological order, no terminal bootstrap, exploration behavior, frozen evaluation, and unchanged behavior under the identity reward transform.

Independent deliverable: a Q-learning package and training loop tested with handwritten transitions and a small fake environment, using the committed fixture. No import of Pranav's unfinished modules is required.

## Pranav: hindsight credit and comparison policies

1. Implement `credit.py`: a pure `redistribute_credit(trace)` function returning new transitions with surviving-write credit. Replace terminal rewards, preserve episode reward sum, and leave observations/actions unchanged. This is a reward transform used with Parth's learner, not a separate RL algorithm implementation.
2. Implement `baselines.py`: random replacement, FIFO, update-aware recency, estimated query priority, and the context seen-count rule. Fit query priority using training quizzes only, then freeze estimates.
3. Add credit/baseline tests: repeated questions, all-incorrect quizzes, final-step writes, overwritten entries, correct write-step indexing, conservation, baseline update/eviction behavior, and policy bookkeeping reset.
4. Provide a standalone baseline rollout adapter and documented examples using scripted observations or a fake environment. Baselines do not import Q-learning; credit relabeling does not import the live environment.

Independent deliverable: a pure hindsight reward transform and baseline policy package, each tested using fixtures and scripted inputs. No import of Parth's unfinished modules is required.

## Shared: environment, evaluation, and scientific analysis

The environment remains shared work. To keep this concrete without two people editing the same implementation, use separable supporting modules: Parth leads `stream.py` (seeded stream/quiz generation and both settings); Pranav leads `memory.py` (slot writes, duplicate clearing, scoring, and provenance). Each module accepts explicit data and can be tested independently. The thin Gymnasium adapter in `environment.py` combines them when ready; agree who is editing it before starting.

Both members own the evaluation design, full experiment integration, statistical aggregation, plots, failure-case analysis, and final conclusions. Claim individual files or pull requests as work becomes available rather than assigning all research analysis to one person. Test metric/plotting functions using clearly labeled mock records until measured results exist.

Full experiments require both learning components, the environment, and baselines. That is an integration dependency, not a reason to wait before building or unit-testing either track. Review and rebalance supporting tasks if actual effort differs from this initial split.

## Flexible working arrangement

There are no dated checkpoints or required working hours. Each member can work whenever available, choose tasks within their track in any useful order, and share progress through commits or pull requests. The course submission deadline remains December 4 at 11:59 p.m.; confirm the Canvas timezone.

The tracks are designed to be developed and tested independently. Use the exact shared data format and committed sample trajectory in [Independent development](independent_development.md). Neither member needs to wait for the other to implement their modules. Full live experiments need both tracks, so treat the final adapter, full experiment execution, and result interpretation as shared work rather than promising those are independent.

Keep LoCoMo, LLM integration, and DQN deferred until the agreed core is complete. Report poor or negative results honestly.

## Integration and review

Use branches such as `parth/q-learning`, `parth/training`, `pranav/hindsight-credit`, and `pranav/baselines`. Each member owns the tests for their implementation; the other reviews them. Coordinate changes to the shared contract before merging.

Before large runs, jointly verify: no quiz/hot-key/provenance leakage; identical held-out episodes across methods; equal training budgets and update order; terminal evaluation rewards; sensible fixed-priority performance near 0.9 over enough quizzes; and uncertainty computed across training seeds. A context score of 0.8 is a privileged known-hot-key reference, not an achievable score guarantee.

Keep a brief factual contribution log per person as work happens. Later report/video ownership can be balanced against actual implementation effort; both must review the complete submission.
