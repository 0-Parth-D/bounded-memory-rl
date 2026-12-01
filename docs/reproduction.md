# Reproducing experiments

Run commands from the repository root after installing `.[dev]`. Use fresh output directories.

## Original study

Independently regenerated summaries, per-seed learning curves, verified tables, and report figures are preserved in [original evidence](../results/reproduction-001/README.md). Full local raw records are under `runs/reproduction-001/`. The coverage audit corrects a rounding-based overstatement; the main numerical tables reproduce at their reported precision.

To rebuild the evidence without overwriting the committed selected settings, use new output paths:

```sh
python scripts/reproduce_evidence.py --workers 4 \
  --output runs/reproduction-002 --artifacts artifacts/reproduction-002 \
  --evidence results/reproduction-002
python scripts/render_learning_curves.py --runs runs/reproduction-002 \
  --evidence results/reproduction-002 --output artifacts/reproduction-002
```

The second command exports compact per-seed validation curves and generates `learning_curves_report.pdf`/`.png` with labels suitable for report use. These commands regenerate the final comparisons, validation grid, and supplementary checks; they can take substantially longer than a smoke run.

From the repository root after the local setup above (about 25 minutes on a laptop CPU in total; no GPU):

```sh
python -m pytest -q                                          # all tests
python -m bounded_memory.study tune  --setting fixed         # validation grid search, ~10 min
python -m bounded_memory.study tune  --setting context
python -m bounded_memory.study final --setting fixed         # 10 seeds x 3 methods + baselines
python -m bounded_memory.study final --setting context
python -m bounded_memory.study report                        # artifacts/learning_curves.png, results_table.md, summary.json
```

`tune` writes every trial to `runs/tune-SETTING/trials.jsonl` and the chosen settings to `configs/selected/SETTING.json` (committed). `final` reads those files, so it can be rerun without tuning again. Each method's run directory (`runs/final-SETTING/METHOD/`) holds the runner's config, seed manifest, provenance (git commit, dependency versions), per-episode metrics and checkpoints. All methods share one seed manifest. Baseline metrics on the same validation and test episodes are in `runs/final-SETTING/baselines.jsonl`. `tune` and `final` refuse to overwrite existing directories, so move or delete old `runs/` output first.

The Gymnasium environment can also be used directly with the runner:

```sh
bounded-memory --run-experiment runs/live-001 --experiment-config configs/smoke.json \
  --environment-factory bounded_memory.environment:make_environment
```

(`configs/smoke.json` has purpose `smoke`; it is fine for wiring checks but its values are not tuned.)

## Run the software smoke workflow

```sh
bounded-memory --run-experiment runs/runner-smoke-001 \
  --experiment-config configs/smoke.json --smoke

bounded-memory \
  --evaluate-model runs/runner-smoke-001/checkpoints/terminal/run-000/episode-000100.json \
  --evaluation-output runs/runner-smoke-eval-001 --smoke
```

Use new output directories for each invocation. The fake environment verifies execution and produces labeled software-test records, not project results. See [runner commands and live integration](runner.md) for custom environment factories, hindsight callbacks, checkpoint layout, and final test evaluation.

