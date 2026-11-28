# Equal implementation work split

Both members implement independently, review each other's pull requests, and jointly test the final integrated project. These assignments are proposed defaults with comparable scope; swap whole tracks if preferred. Ownership identifies the lead, not exclusive authorship.

## Parth: environment and comparison policies

1. Implement `environment.py`: seeded stream/quiz generation, both settings, observations, actions, versioned memory, exact lookup scoring, and training-only write provenance. Follow the shared contract.
2. Implement `baselines.py`: random replacement, FIFO, update-aware recency, estimated query priority, and the context seen-count rule. Fit query priority using training quizzes only, then freeze estimates.
3. Add meaningful environment/baseline tests: determinism, updates, duplicate clearing, stale versus missing answers, capacity, counts, provenance, and expected-score bounds.
4. Produce baseline results on the shared evaluation manifests and inspect representative trajectories where memory is lost or stale.

Done when Pranav can run all policies on both settings using the documented interface, with deterministic fixtures and no hidden-state access in policy input.

## Pranav: learning and evaluation pipeline

1. Implement `q_learning.py`: sparse Q-table, deterministic observation encoding, epsilon-greedy exploration, episode collection, chronological updates, terminal masking, checkpoints, and greedy evaluation with learning disabled.
2. Implement `credit.py`: relabel a complete episode using surviving-write credits. Replace terminal rewards; preserve episode reward sum; expose no privileged data to action selection.
3. Implement `experiments.py` and `plotting.py`: configuration files, validation selection, shared held-out episode manifests, ten training seeds, learning curves, final scores, seed-level uncertainty, curve area, and missing/stale diagnostics.
4. Add learner/relabeling/evaluation tests: update arithmetic, no terminal bootstrap, credit conservation, write-step indexing, frozen evaluation, and matched episode replay.

Done when Parth can reproduce a small comparison and full experiment from documented commands, with saved settings, seeds, raw metrics, and figures.

## Shared checkpoints

- **November 28:** review the contract; set up GitHub access and both local environments; make one tiny branch/PR each to verify collaboration. Agree on experiment configuration and output schema before building the runner.
- **November 29:** merge environment fixtures and learner primitives; connect a single eight-step episode end to end.
- **November 30:** merge all baselines and both reward methods; run a small smoke comparison in both settings. Inspect preservation and overwrite failures together.
- **December 1:** select learning rate/exploration on separate validation seeds; freeze settings and run the main matched evaluation across ten training seeds. Record tuning attempts, runtime, and any failures.
- **December 2:** analyze accuracy, uncertainty, sample efficiency, and failure cases. Run one controlled variation only if core results are complete. Agree on the report narrative.
- **December 3:** prepare the report, video, executable instructions, and submission package. Reproduce from a clean checkout and verify figure provenance.
- **December 4:** proofread, check links/access, finalize the package, and independently submit contribution PDFs. Assignment deadline: 11:59 p.m.; confirm the Canvas timezone.

Treat these as checkpoints, not a requirement to finish every optional extension. Keep LoCoMo, LLM integration, and DQN deferred until the agreed core is complete. Report poor or negative results honestly.

## Integration and review

Use branches such as `parth/environment`, `parth/baselines`, `pranav/q-learning`, and `pranav/evaluation`. Each member owns the tests for their implementation; the other reviews them. Coordinate changes to the shared contract before merging.

Before large runs, jointly verify: no quiz/hot-key/provenance leakage; identical held-out episodes across methods; equal training budgets and update order; terminal evaluation rewards; sensible fixed-priority performance near 0.9 over enough quizzes; and uncertainty computed across training seeds. A context score of 0.8 is a privileged known-hot-key reference, not an achievable score guarantee.

Keep a brief factual contribution log per person as work happens. Later report/video ownership can be balanced against actual implementation effort; both must review the complete submission.
