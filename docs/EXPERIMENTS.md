# Experiment protocol

## 1. Local verification

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall -q src mininet examples
```

## 2. Synthetic reproducibility check

```bash
prodeploy synthetic-dataset \
  --samples 1200 \
  --seed 42 \
  --output data/collected/synthetic-train.csv

prodeploy evaluate \
  --dataset data/collected/synthetic-train.csv \
  --mode blocked \
  --model-output models/synthetic-pelm.npz

prodeploy evaluate \
  --dataset data/collected/synthetic-train.csv \
  --mode prequential \
  --warmup-rows 128

prodeploy benchmark \
  --dataset data/collected/synthetic-train.csv \
  --deployments 30 \
  --seed 2026

python3 -m prodeploy_sdn.experiments.forecast_baselines \
  --config config/paper.json \
  --training-dataset data/paper/synthetic_train.csv \
  --live-results results/stage9-live-final-v3

python3 -m prodeploy_sdn.experiments.reactive_sensitivity \
  --config config/default.json \
  --live-results results/stage9-live-final-v3
```

The Stage 8 paper command performs the repeated run, controller ablations, statistical analysis, and figure generation in one step:

```bash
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

Seeds 1001–1005 are reserved for implementation calibration. The final paper run uses the frozen, previously unseen seeds 3101–3120. Report distributions and paired comparisons rather than a favorable single seed.

## 3. ONOS and Mininet experiment

1. Start ONOS with OpenFlow, REST, host, proxy ARP, and forwarding applications enabled.
2. Start `mininet/prodeploy_topo.py` on Linux with the same bandwidth as `config/default.json`.
3. Export the ONOS password as `PRODEPLOY_ONOS_PASSWORD`.
4. Run `prodeploy collect` for a background-only warm-up period.
5. Run `prodeploy serve` and submit varied deployment intents through the pipeline client.
6. Preserve the CSV, prequential JSONL, ONOS flow dump, iperf JSON, and controller decision output for every run.

Use at least these workload families:

- periodic background traffic;
- sudden bursts;
- increasing ramps;
- concept drift after the online model has stabilized;
- small and large artifacts;
- rolling, canary, and full rollouts;
- several replica and parallelism levels.

## 4. Policies

Compare the same trace and deployment requests under:

- static shortest path;
- stabilized reactive utilization routing;
- predictive path-only routing;
- predictive path plus delay;
- full predictive path, delay, and parallelism control.

The last three policies form an ablation study and show which control variable creates each improvement.

The synthetic paper suite uses two complementary scenarios. `mixed` combines asynchronous bursts, ramps, and drift. `burst_stress` submits alternating deployments at the start of a short shared burst and a sustained-congestion window. The second scenario is an explicit stress test, not a claim about naturally occurring request timing.

## 5. Metrics

Forecasting metrics:

- MAE, RMSE, and sMAPE at each horizon;
- under-prediction rate and asymmetric error;
- prediction latency and online update latency.

Forecast model comparisons use four explicit baselines:

- persistence repeats the current utilization at every horizon;
- moving average uses the mean of utilization lags 0, 1, 2, 3, and 5;
- frozen multi-output ridge regression is fitted only on the chronological warm-up block;
- online ridge regression scores each batch before adding it to expanding sufficient statistics.

Network and deployment metrics:

- safe-utilization violation rate and duration;
- p95 link utilization, RTT, loss, and retransmissions;
- deployment completion time and deadline-miss rate;
- path switches and packet loss during a switch;
- delay selected and parallelism reduction frequency;
- controller CPU and memory overhead.

## 6. Fairness rules

Use the same topology, bandwidth, traffic seed, deployment sequence, warm-up, and observation duration for each policy. Reset ONOS flows and the model between independent repetitions. Hyperparameters must be selected from training/validation runs and frozen before the final test seeds. The executed reactive controller uses capacity-normalized utilization, a 0.08 switching margin, and a 10 s cooldown. Post-hoc parameter replay is reported only as a switch-decision sensitivity check, not as counterfactual network performance.

## 7. Statistical reporting

- Pair policies by scenario and random seed.
- Report the mean, standard deviation, median, and bootstrap 95% confidence interval.
- Compare the full predictive controller with each baseline using paired differences.
- Report a two-sided sign-flip p-value and paired Cohen's dz.
- Treat negative improvements as trade-offs rather than hiding them.
- Keep synthetic conclusions separate from later ONOS/Mininet evidence.
