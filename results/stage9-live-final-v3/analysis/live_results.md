# Stage 9 live ONOS/Mininet results

> Live testbed evidence from paired ONOS/Mininet repetitions.

Completed cases: 100; paired seeds: 10.
Excluded failed setup attempts retained for audit: 3.

## Mixed workload

| Policy | Completion (s) | Overload rate | Retransmissions | Path switches |
| --- | ---: | ---: | ---: | ---: |
| Static | 11.671 | 0.337 | 28.1 | 0.00 |
| Reactive | 11.862 | 0.447 | 103.0 | 1.20 |
| Predictive path | 11.601 | 0.320 | 29.2 | 0.00 |
| Predictive path + delay | 11.729 | 0.357 | 29.0 | 0.00 |
| Predictive full | 11.610 | 0.312 | 28.1 | 0.00 |

## Ramp-stress workload

| Policy | Completion (s) | Overload rate | Retransmissions | Path switches |
| --- | ---: | ---: | ---: | ---: |
| Static | 11.697 | 0.337 | 28.1 | 0.00 |
| Reactive | 11.603 | 0.380 | 101.0 | 1.20 |
| Predictive path | 11.620 | 0.307 | 27.5 | 0.00 |
| Predictive path + delay | 11.613 | 0.287 | 28.7 | 0.00 |
| Predictive full | 11.618 | 0.412 | 29.7 | 0.00 |

## Key findings

- Mixed workload: Predictive path had the lowest mean completion time (11.601 s), while Predictive full had the lowest safe-limit violation rate (0.312).
  Relative to Static, the paired mean overload-rate reduction was 7.4% (95% bootstrap CI for the absolute paired difference -0.075 to 0.150; exploratory sign-flip p=1.000).
- Ramp-stress workload: Reactive had the lowest mean completion time (11.603 s), while Predictive path + delay had the lowest safe-limit violation rate (0.287).
  Relative to Static, the paired mean overload-rate reduction was 14.9% (95% bootstrap CI for the absolute paired difference 0.000 to 0.150; exploratory sign-flip p=1.000).

The paired tests are exploratory, use 10 seeds, and are not adjusted for multiple comparisons. Effect sizes and confidence intervals should therefore be emphasized over binary significance claims.

## Controller actions

| Policy | Cases | Upper path | Lower path | Delayed | Parallelism reduced |
| --- | ---: | ---: | ---: | ---: | ---: |
| Static | 20 | 20 | 0 | 0 | 0 |
| Reactive | 20 | 19 | 1 | 0 | 0 |
| Predictive path | 20 | 16 | 4 | 0 | 0 |
| Predictive path + delay | 20 | 18 | 2 | 0 | 0 |
| Predictive full | 20 | 13 | 7 | 0 | 0 |

No case activated a positive start delay or parallelism reduction. The live evidence therefore supports forecast-informed path selection, while stronger claims about deployment deferral and rollout throttling require a targeted activation experiment.

## Live prequential forecasting

| Horizon (s) | Rows | MAE | RMSE | Under-prediction rate |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 840 | 0.1860 | 0.3280 | 0.325 |
| 10 | 840 | 0.3554 | 0.4279 | 0.317 |
| 15 | 840 | 0.3932 | 0.4696 | 0.243 |

## Controller latency

| Event | n | Mean (ms) | p95 (ms) |
| --- | ---: | ---: | ---: |
| deployment_plan | 100 | 1.721 | 4.372 |
| online_update | 920 | 0.389 | 2.560 |
| reactive_tick | 64 | 0.039 | 0.080 |

## Resource overhead

| Metric | n | Mean | p95 | Maximum |
| --- | ---: | ---: | ---: | ---: |
| onos_cpu_percent | 614 | 19.236 | 46.135 | 171.150 |
| onos_memory_mib | 614 | 812.179 | 831.235 | 838.000 |
| runner_rss_mib | 614 | 64.885 | 64.902 | 65.598 |

Resource samples excluded because they overlapped failed setup attempts: 44 of 658.
