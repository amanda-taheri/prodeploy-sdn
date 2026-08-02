# Stage 9 live ONOS/Mininet results

> Pilot-only evidence: this run validates the apparatus but is not a statistical paper result.

Completed cases: 5; paired seeds: 1.

## Mixed workload

| Policy | Completion (s) | Overload rate | Retransmissions | Path switches |
| --- | ---: | ---: | ---: | ---: |
| Static | 10.252 | 0.667 | 23.0 | 0.00 |
| Reactive | 10.170 | 0.333 | 30.0 | 1.00 |
| Predictive path | 10.239 | 0.333 | 19.0 | 0.00 |
| Predictive path + delay | 10.207 | 0.333 | 22.0 | 0.00 |
| Predictive full | 10.140 | 0.667 | 29.0 | 0.00 |

## Live prequential forecasting

| Horizon (s) | Rows | MAE | RMSE | Under-prediction rate |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 40 | 0.1864 | 0.3330 | 0.300 |
| 10 | 40 | 0.3752 | 0.4470 | 0.300 |
| 15 | 40 | 0.3886 | 0.4674 | 0.200 |

## Controller latency

| Event | n | Mean (ms) | p95 (ms) |
| --- | ---: | ---: | ---: |
| deployment_plan | 5 | 1.043 | 2.547 |
| online_update | 45 | 0.306 | 2.311 |
| reactive_tick | 3 | 0.027 | 0.043 |
