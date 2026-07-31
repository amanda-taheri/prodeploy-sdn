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
```

Repeat the benchmark over at least 20 held-out seeds. Report the distribution and a paired statistical comparison, not only one favorable seed.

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

## 5. Metrics

Forecasting metrics:

- MAE, RMSE, and sMAPE at each horizon;
- under-prediction rate and asymmetric error;
- prediction latency and online update latency.

Network and deployment metrics:

- safe-utilization violation rate and duration;
- p95 link utilization, RTT, loss, and retransmissions;
- deployment completion time and deadline-miss rate;
- path switches and packet loss during a switch;
- delay selected and parallelism reduction frequency;
- controller CPU and memory overhead.

## 6. Fairness rules

Use the same topology, bandwidth, traffic seed, deployment sequence, warm-up, and observation duration for each policy. Reset ONOS flows and the model between independent repetitions. Hyperparameters must be selected from training/validation runs and frozen before the final test seeds.
