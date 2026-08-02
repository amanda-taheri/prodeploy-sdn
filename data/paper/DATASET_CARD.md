# Synthetic training dataset card

## Purpose

This dataset trains and evaluates the online multi-horizon traffic predictor before live ONOS/Mininet collection is available.

## Generation

- Generator seed: `42`
- Rows: `4766`
- Sampling interval: `5.0` seconds
- Horizon steps: `[1, 2, 3, 4, 6, 9, 12]`
- Lag steps: `[0, 1, 2, 3, 5]`
- SHA-256: `2dfdc9014408412a8b9e3f39236f01c680d6d994df6cb0bef919c86d81765850`

The trace combines periodic background load, bursts, ramps, concept drift, and deployment transfers with varied artifact sizes, replicas, rollout modes, deadlines, and parallelism.

## Limitations

The data is synthetic and does not contain measured ONOS control latency, packet-level switching loss, or real host contention. It is suitable for method development, leakage checks, and controlled ablations, but final external-validity claims require the live testbed.
