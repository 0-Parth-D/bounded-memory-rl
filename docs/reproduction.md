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

`tune` writes every trial to `runs/tune-SETTING/trials.jsonl` and the chosen settings to `configs/selected/SETTING.json` (committed). `final` reads those files, so it can be rerun without tuning again. Each method's run directory (`runs/final-SETTING/METHOD/`) holds the runner's config, seed manifest, provenance (git commit, dependency versions), per-episode metrics and checkpoints. All methods share one seed manifest. Baseline metrics on the same validation and test episodes are in `runs/final-SETTING/baselines.jsonl`. `tune` and `final` refuse to overwrite existing directories, so preserve old output and choose fresh directories for subsequent runs.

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


## Agent-state confirmation

For the independently checked Python 3.9 environment, install the preserved dependency versions after the normal setup:

```sh
python -m pip install -r results/agent-state-reproduction-001/requirements-exact.txt
python -m pip install -e '.[dev]'
```

This is the latest study: ten training seeds, 500,000 episodes per learner, 5,000 held-out test episodes per setting. It runs independently of all earlier ignored raw records. Use four workers on a laptop and keep the machine awake. Runtime depends on Python version, CPU, and worker count; do not infer it from the earlier 30,000-episode studies.

```sh
python scripts/agent_state_confirmation.py --workers 4 \
  --output runs/agent-state-reproduction-002 \
  --evidence results/agent-state-reproduction-002
python scripts/verify_agent_state_reproduction.py \
  --reference results/agent-state-extension-001 \
  --reproduction results/agent-state-reproduction-002 \
  --records runs/agent-state-reproduction-002/records.jsonl.gz \
  --output results/agent-state-reproduction-002/verification.json
```

The audit compares all numerical summary fields, held-out seeds, per-run scores, paired intervals, and raw outcome totals. It excludes only runtime fields, with absolute numerical tolerance 1e-12. It rejects software smoke outputs. Dependencies and platforms can affect results; any differences must be investigated rather than hidden by reselecting seeds or settings.

The independently regenerated raw records and verification are preserved in [agent-state-reproduction-001](../results/agent-state-reproduction-001/README.md). They are a new execution of the frozen study, not the unavailable original raw records from the first confirmation. The original committed reference remains unchanged.

A quick software check can be run with `--smoke` and fresh output/evidence directories; its tiny budget is labelled `software_test` and must never be used as scientific evidence.

## Portable marginal-credit confirmation

The marginal-credit confirmation now reads the completed shaping-pilot selection, status, and compressed seed manifests from `results/learning-extension-001/` by default. It no longer needs ignored earlier run folders. Historical original-study seeds are reconstructed from the frozen seed-allocation recipes and checked for overlap. Use `--pilot PATH` only to select from a newly rerun shaping pilot; that directory must contain its complete status, selections, and seeds.

```sh
python scripts/final_learning_extension.py --workers 4 \
  --output runs/learning-extension-reproduction-002/final
python scripts/report_learning_extension.py \
  --runs runs/learning-extension-reproduction-002/final \
  --output results/learning-extension-reproduction-002
```

The report uses sibling pilot records when present and preserved pilot evidence otherwise. To repeat the validation pilots as well (not required to rerun the frozen final settings):

```sh
python scripts/pilot_learning_extension.py --workers 4 \
  --output runs/learning-extension-reproduction-002/pilot
python scripts/pilot_learning_extension.py --shaping --workers 4 \
  --output runs/learning-extension-reproduction-002/shaping-pilot
```

Historical files in `results/reproduction-001/` and `results/learning-extension-001/` include the source executed for those studies. They remain unchanged; current helper improvements only remove dependencies on local ignored folders.
