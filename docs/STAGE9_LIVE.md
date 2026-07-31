# Stage 9 live ONOS/Mininet experiment

Stage 9 keeps live testbed evidence separate from the frozen Stage 8 synthetic results. The runner creates the four-switch Mininet topology, installs background and deployment flows through ONOS, and executes paired workloads under five policies.

## Evidence package

Each case preserves:

- ONOS path telemetry in `telemetry.csv`;
- controller and online-update latency in `controller_events.csv`;
- leakage-safe live rows in `live_dataset.csv`;
- prequential predictions in `prequential.jsonl`;
- the raw iperf3 JSON response;
- ONOS and Open vSwitch flow dumps.

The suite writes paired case metrics to `live_metrics_raw.csv` and records the testbed and run parameters in `run_manifest.json`.

## Final evidence

The paper-ready live run is stored in `results/stage9-live-final-v3/`. It contains 100 successful cases from 10 paired seeds, two workload scenarios, and five policies. The consistency audit confirmed 100 unique case identifiers, 20 cases per policy, 50 cases per scenario, no missing case artifacts, and no iperf3 errors.

Generated analysis files include:

- `analysis/policy_metrics_summary.csv` with means, standard deviations, medians, and bootstrap confidence intervals;
- `analysis/all_pairwise_comparisons.csv` with paired effects, confidence intervals, sign-flip p-values, and paired effect sizes;
- `analysis/forecast_metrics.csv`, `controller_latency.csv`, `controller_actions.csv`, and `resource_metrics.csv`;
- paper-ready PNG and SVG figures in `analysis/figures/`;
- a Markdown results report and a LaTeX policy table.

Three timed-out setup attempts caused by a persistent iperf3 server are retained under `failed/` for audit. They are excluded from policy metrics and from the filtered resource summary. The runner now starts a one-off transfer server for every case.

## Run

ONOS must be ready on ports 6653 and 8181. Mininet requires root privileges because it creates network namespaces.

```bash
sudo python3 mininet/live_experiment.py \
  --repetitions 10 \
  --seed-start 5101 \
  --scenarios mixed ramp_stress \
  --case-attempts 3 \
  --case-timeout-seconds 180 \
  --output-dir results/stage9-live-final-v3 \
  --overwrite
```

Use `--repetitions 1 --scenarios mixed` for the end-to-end pilot. A pilot validates the apparatus but is not a statistical paper result.

If an interrupted run already has `live_metrics_raw.csv`, replace `--overwrite` with `--resume`. Completed case identifiers and resource samples are preserved, and the runner continues from the first missing case.

Analyze a completed run with:

```bash
PYTHONPATH=src python3 -m prodeploy_sdn.experiments.live_analysis \
  --input-dir results/stage9-live-final-v3
```

## Fairness boundary

All policies use the same artifact, replica count, requested parallelism, background schedule, and seed within a paired repetition. Every case starts from the same pretrained checkpoint and then uses test-then-learn updates. The runner clears its deployment flows between cases. Synthetic pretraining is declared in the manifest and must not be described as training exclusively on live traffic.

## Interpretation boundary

The live results support forecast-informed SDN path selection. They do not yet establish the benefit of deployment deferral or rollout throttling because no final case activated a positive delay or parallelism reduction. Those actions require a separately declared activation experiment rather than a post-hoc change to the completed run.
