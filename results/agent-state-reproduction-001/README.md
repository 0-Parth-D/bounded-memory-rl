# Independent agent-state confirmation reproduction

The full frozen agent-state study was independently rerun from the clean merged source at `a194968167a0a6c5a022abc15f2a48a841dc50fb`. All 40 learner runs completed: ten seeds for each of three context learners and one fixed learner, 500,000 training episodes each. Test episodes, training seeds, selected settings, and evaluation schedules were unchanged. No test-driven retuning was performed.

## Verification

- All numerical summary fields and held-out seeds match the original committed confirmation within absolute tolerance 1e-12. Only runtime fields are excluded.
- 87 raw records and 261 per-episode test outcome arrays were audited, including per-run scores, outcome conservation, validation curves, and paired intervals.
- Source hashes in the executed-source snapshot were independently checked.
- Deliberately corrupting a raw outcome causes the audit to fail.
- The full rerun took **27.4 minutes** with four workers under Python 3.9.6. See `provenance.json` and `requirements-exact.txt` for the actual runtime environment.

## Scientific results

Context agent-state Monte Carlo reaches 73.80%, versus seen-count 72.41%, public-state Monte Carlo 72.96%, and matched-budget marginal-credit TD 69.43%. The paired agent-state-minus-seen-count gain is 1.39 ± 0.15 percentage points (95% seed-level interval conditional on the shared test episodes). The Bayes planner scores 74.12%; the exact expected optimum is 74.14%. Fixed-setting Monte Carlo reaches 90.09%.

This larger-budget cohort is separate from the original and marginal-credit studies. Its 500,000-episode training budget is about 17 times their budget. A zero interval for deterministic baselines is conditional on the shared held-out episodes, not absence of population sampling uncertainty.

## Files and provenance

`records.jsonl.gz` preserves the independently regenerated per-episode test outcomes, per-run validation curves, table sizes, agent seeds, and timings. It is not the unavailable raw output of the original confirmation; those original raw records were not present in this checkout. The original committed summary and figures remain unchanged at `../agent-state-extension-001/`.

`verification.json` records the numerical audit and checksums. `held_out_seeds.json`, `summary.json`, `results_table.md`, `provenance.json`, and the figure files are direct outputs of this rerun. `executed-source.tar.gz` and `executed-source-manifest.json` preserve the exact clean source revision used for training. The script does not save trained learner checkpoints; repeating its frozen seed recipe reconstructs the learners and outcomes.

`submission-check.json` records installation, tests, executable checks, and source-package verification. `bundle-manifest.json` hashes this evidence directory. The local `artifacts/agent-state-reproduction-001/confirmation-evidence.tar.gz` also includes the original committed comparison reference.

Repeat the study and audit with the commands in [the reproduction guide](../../docs/reproduction.md). Raw records remain compressed; read them with Python's `gzip` module or a gzip-capable viewer.
