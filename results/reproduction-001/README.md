# Independently regenerated experiment evidence

All reproduction jobs completed successfully: the two ten-seed final studies, 72 validation-grid configurations, 12 learning-rate boundary configurations, and 12 training-budget checks. The six selected hyperparameter combinations and their validation scores match the committed selections. These are MemoryEnv project results, not smoke data.

## Report-ready files

- [summary.json](summary.json): per-seed test scores, aggregate intervals, paired differences, validation AUC, and sampled coverage.
- [results_table.md](results_table.md): generated final numerical table.
- [learning_curves.pdf](learning_curves.pdf) and [learning_curves.png](learning_curves.png): visually checked report figures with readable labels and 95% seed-level intervals.
- [validation-curves.json](validation-curves.json): all 960 per-seed learning-curve points, aggregated from 480,000 validation episode records.
- [report-number-verification.json](report-number-verification.json): all 98 checks against the rounded main, paired-difference, and budget tables pass.
- [coverage-audit.json](coverage-audit.json): fixed-setting plain hindsight encounters one unseen observation in 24,000 sampled decisions. Coverage rounds to 1.000 but is not literally perfect.
- [selection-verification.json](selection-verification.json): all six rebuilt selections match.
- `tuning-trials-*.jsonl`, `selected-reproduced-*.json`, `boundary-*.jsonl`, and `budget-*.jsonl`: compact trial and supplementary-check evidence.
- [final-run-audit.json](final-run-audit.json): all six final runs completed with 2,400,000 metric records in total and identical seed manifests.
- [reproduction-status.json](reproduction-status.json): job-level completion records.

## Reproducibility

`selected-inputs/` preserves the unchanged selections used for the final rerun. `requirements-exact.txt`, `runtime.json`, `source-manifest.json`, and the two helper scripts preserve runtime/source information. `seed-manifest-summary.json` includes the agent seeds and explicit held-out seeds; the full manifest is also archived locally.

Full raw records, checkpoints, manifests, provenance, and worker logs remain under `runs/reproduction-001/` and are ignored by git. The source snapshot, full seed manifest, and final model archive are under `artifacts/reproduction-001/`. This evidence folder preserves compact report assets separately from the large raw logs.

To rebuild everything, run the repository's `scripts/reproduce_evidence.py` with fresh output/artifact/evidence paths. Run `scripts/render_learning_curves.py --runs PATH --evidence PATH --output PATH` afterwards to export compact curves and render the report plot. Existing outputs are not silently overwritten by the study runner. Model evaluation requires the original configuration, manifest, execution metadata, and adjacent checkpoint metadata; preserve the full run layout.

## Interpretation limits

Selected settings stayed frozen for final-run reproduction. Repeating the same deterministic test manifests verifies reproducibility; it is not additional independent test evidence. Loss debit remains a post-hoc extension, and methods were separately tuned rather than compared at identical hyperparameters.

Intervals are conditional on the shared held-out episode set. A zero across-seed interval for a deterministic baseline does not mean its population expected accuracy is known without sampling uncertainty. The supplementary budget comparison changes the exploration timescale and generated held-out manifest with budget, so it is indicative rather than a pure controlled budget ablation. All selected learning settings, trial counts, and limitations should be explained in the report.

The report, video, and final course-submission packaging remain to be completed.

## Portable archive

The local `artifacts/reproduction-001/report-evidence.tar.gz` bundles this compact evidence, source/runtime information, and the full final-model archive with configuration, seed manifests, and adjacent checkpoint metadata. A restored checkpoint was evaluated on 500 validation episodes without changing its model file; see `archive-restore-check.json`. The much larger per-episode raw logs remain in `runs/reproduction-001/` and are not duplicated in the portable bundle.
