# Dataset schema

Each row describes one candidate path at time `t` and predicts its utilization at configured horizons. The default five-second sampling interval and horizons `(1, 2, 3)` produce targets for 5, 10, and 15 seconds ahead.

## Keys

| Column | Meaning |
| --- | --- |
| `timestamp` | UTC timestamp of the feature anchor |
| `path_id` | Candidate path identifier from the configuration |

## Telemetry features

For every configured lag, the encoder emits:

| Feature pattern | Normalization |
| --- | --- |
| `utilization_lag_k` | utilization clipped to `[0, 2]`, divided by 2 |
| `rtt_lag_k` | RTT clipped to 2000 ms, divided by 2000 |
| `loss_lag_k` | percentage clipped to 100, divided by 100 |
| `active_flows_lag_k` | count clipped to 200, divided by 200 |

Utilization is `delta bytes * 8 / sample interval / configured path capacity`. The collector deliberately ignores ONOS `durationSec`, because it is cumulative rather than the duration of the delta sample.

## Deployment-intent features

| Feature | Meaning |
| --- | --- |
| `artifact_size` | log-normalized artifact bytes |
| `replicas` | requested replica count |
| `parallelism` | concurrent transfer count |
| `target_count` | number of destination hosts |
| `deadline` | normalized deadline seconds |
| `rollout_rolling` | rolling rollout indicator |
| `rollout_canary` | canary rollout indicator |
| `rollout_full` | full rollout indicator |

The intent is attached only to the path carrying the deployment. Other paths receive an idle intent. During an approved start delay, every path remains idle until the scheduled start timestamp.

## Targets

`utilization_h1`, `utilization_h2`, and `utilization_h3` are produced only after all future observations exist. The streaming builder never fills a future label from the current or previous sample.

## Leakage controls

- Rows remain in timestamp order; random train/test splitting is not used. Rows from the same timestamp always stay in the same split and update batch.
- Blocked evaluation trains on an earlier interval and tests on a later interval.
- Prequential evaluation scores every incoming batch before updating the model.
- A candidate Knowledge Base member is scored with an earlier validation batch, never the batch that trained it or a future test batch.
- Normalization constants are domain bounds, so no full-dataset scaler is fitted before the temporal split.
- Synthetic training and closed-loop evaluation use different random seeds.

The live learner buffers 32 initial rows before constructing the SVD-informed hidden layer. Later updates use 16-row batches. Every row after warm-up is still predicted before it enters an update batch.
