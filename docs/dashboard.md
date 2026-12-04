# Results dashboard and figure exports

The dashboard is a local, read-only viewer for the three preserved studies. It does not train models, change settings, or edit scientific evidence. It uses the existing Python dependencies and packaged HTML/CSS/JavaScript; no Node installation or frontend build is needed to run it.

## Open the dashboard

From the repository root, with the virtual environment activated:

```sh
python -m pip install -e '.[dev]'
bounded-memory-dashboard
```

Open [the local dashboard](http://127.0.0.1:8765). Keep that terminal running; stop it with Ctrl+C. Use `--port 8766` if the default port is occupied. From another working directory, supply `--project-root /path/to/bounded-memory-rl`. The equivalent module command is `python -m bounded_memory.dashboard`.

## Results overview

Choose one study and either fixed-priority or hidden-hot-key context. The original study and marginal-credit extension train for 30,000 episodes; the agent-state extension trains for 500,000. Test sets contain 2,000, 4,000, and 5,000 episodes respectively. Never treat changes across these studies as paired improvements.

The overview shows final test accuracy with 95% seed intervals, individual run scores, separate validation learning curves, paired contrasts, and missing/stale answer rates. Pairing uses the same training-run indices and shared test episodes within a cohort. Interactive comparisons are exploratory and unadjusted for multiple comparisons. For deterministic references with one recorded run, that same fixed reference score is paired with each learner run; its zero across-seed interval is not zero population sampling uncertainty.

Validation reference lines are drawn only when validation scores were preserved. The marginal-credit evidence has test baseline scores but no matching saved validation baseline scores, so those test scores are not overlaid on its validation learning curves. Source links expose the normalized data; CSV exports use explicitly labelled fractions rather than percentages.

The agent-state view prefers the independently reproduced evidence when present and otherwise falls back to the original committed confirmation. The dashboard is useful from a fresh clone even when ignored `runs/` folders are absent.

## Episode lab

The episode lab replays the Bayes planner, FIFO, update-aware recency, random replacement, or the context seen-count rule. Choose a seed, then step through eight arrivals and two physical memory slots. The terminal quiz becomes visible after the final decision. Credit charts inspect terminal, surviving-write, loss-debit, and marginal rewards after the episode, showing that their totals agree.

These are labelled planner/baseline demonstrations, not saved Monte Carlo policy replays: the latest confirmation did not save learner checkpoints. Policy action selection receives only observations. The dashboard's post-episode trace inspection does not expose future quiz information to the policy.

## Export figures

The Report exports tab downloads the selected study/setting as vector PDF, editable SVG, or 300 dpi PNG. The complete-study download bundles both settings and all formats, captions, LaTeX snippets, and source checksums into one ZIP. Prefer PDF in LaTeX. The figures include labelled axes, sample/budget context, and error bars. The paired figure focuses on other learners and the strongest rule/planner rather than weaker replacement rules; every contrast is still available interactively.

To create all six figures for both settings of one study, with all three formats, captions, and LaTeX snippets:

```sh
bounded-memory-dashboard --study agent-state \
  --export-report artifacts/report-figures-001
```

Use a fresh output folder. Other study identifiers are `original` and `marginal`. The output contains:

- Six distinct figures, each in PDF, SVG, and PNG (18 figure files).
- `captions.md`, describing the cohort, uncertainty, and limitations.
- `figures.tex`, with `figure` environments ready to adapt for a LaTeX document; it requires `\usepackage{graphicx}`.
- `manifest.json`, recording the source summary hash and every exported figure's hash.

Keep the desired PDFs beside `figures.tex` when using the generated LaTeX snippets. A useful main-results selection is the context accuracy, context learning, and context paired-contrast figures. Keep fixed-setting results and earlier exploratory studies clearly labelled, potentially in supplementary figures.

This interface supports analysis and presentation. The environment, algorithms, experimental controls, and independently verified results remain the scientific contribution; a screenshot of the interface is an optional system illustration rather than experimental evidence.
