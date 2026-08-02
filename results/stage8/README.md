# Stage 8 paper artifacts

This directory contains the reproducible synthetic evidence package generated from `cfaaff789abbb3495c59b0aef78855d843d56e33`.

## Contents

- `forecast_metrics.csv`: aggregate and per-horizon prediction metrics.
- `forecast_predictions.csv`: prediction-level targets and errors.
- `policy_metrics_raw.csv`: one row per scenario, policy, and held-out seed.
- `policy_metrics_summary.csv`: mean, standard deviation, median, and bootstrap confidence intervals.
- `paired_comparisons.csv`: paired improvements, confidence intervals, effect sizes, and sign-flip p-values.
- `paper_results.md`: English results tables and the reporting boundary.
- `tables/`: LaTeX tables ready for manuscript integration.
- `figures/`: matching 300 dpi PNG and vector SVG figures.
- `run_manifest.json`: seeds, hashes, environment, and runtime metadata.

The final run covers these scenarios: `['mixed', 'burst_stress']`.

## Reproduce

```bash
prodeploy --config config/paper.json paper-suite \
  --dataset data/paper/synthetic_train.csv \
  --output-dir results/stage8 \
  --scenarios mixed burst_stress \
  --overwrite
```

The generated results are synthetic-only and must remain separate from later live ONOS/Mininet results.
