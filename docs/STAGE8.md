# Stage 8: paper evidence package

Stage 8 converts the implementation into a reproducible synthetic evidence package for manuscript drafting. It generates one deterministic training trace, evaluates the predictor without temporal leakage, runs the controller ablations on held-out random seeds, and exports paper-ready figures and tables.

## Frozen protocol

- Configuration: `config/paper.json`
- Dataset generator seed: 42
- Dataset samples: 2,400 five-second observations
- Calibration seeds: 1001–1005, excluded from the final analysis
- Final benchmark seeds: 3101–3120
- Deployments: 30 per policy, scenario, and seed
- Policies: static, reactive, predictive path, predictive path plus delay, and full predictive control
- Scenarios: mixed workload and burst-stress workload
- Uncertainty: 10,000 bootstrap resamples and paired sign-flip resamples

All policies in a paired run receive the same random background trace and deployment sequence. The model is trained chronologically, and prediction samples are scored before any online update.

## Scenario boundary

The mixed workload tests periodic traffic, asynchronous bursts, ramps, and drift. The burst-stress workload deliberately places deployments at the beginning of short and sustained shared congestion windows. It exists to test whether the controller uses delay when waiting is actionable. Results from this scenario must be described as controlled stress-test evidence.

The controller cost is deadline-aware. Delay and parallelism reduction are penalized when their estimated added time exceeds the intent's available deadline slack. This exposes the expected safety-versus-completion-time trade-off instead of assuming that every reduction in network load is free.

## Generated artifacts

The command writes the following files to `results/stage8/`:

- `forecast_metrics.csv`: overall and per-horizon blocked and prequential metrics.
- `forecast_predictions.csv`: prediction-level targets, predictions, and errors.
- `policy_metrics_raw.csv`: one row per scenario, seed, and policy.
- `policy_metrics_summary.csv`: descriptive statistics and bootstrap intervals.
- `paired_comparisons.csv`: paired improvements, effect sizes, and sign-flip p-values.
- `paper_results.md`: English results tables plus the reporting boundary.
- `tables/*.tex`: manuscript-ready LaTeX tables.
- `figures/*.png`: 300 dpi raster figures.
- `figures/*.svg`: editable vector versions of the same figures.
- `run_manifest.json`: exact seeds, hashes, versions, commit, and runtime.
- `figure_captions.md`: suggested English captions.

The dataset directory contains the CSV, a SHA-256 manifest, and a dataset card. The manifest allows the committed dataset to be checked byte for byte.

## Reproduce

Install the analysis dependencies and run:

```bash
python3 -m pip install -e '.[analysis]'
prodeploy --config config/paper.json paper-suite \
  --dataset data/paper/synthetic_train.csv \
  --output-dir results/stage8 \
  --samples 2400 \
  --seed-start 3101 \
  --seeds 20 \
  --deployments 30 \
  --scenarios mixed burst_stress \
  --bootstrap-samples 10000 \
  --overwrite
```

## Claims that remain out of scope

The package is synthetic. It does not establish ONOS control-plane overhead, packet loss during rule changes, retransmission behavior, or external validity on a real CI/CD cluster. Those claims require the live protocol in `docs/EXPERIMENTS.md`.
