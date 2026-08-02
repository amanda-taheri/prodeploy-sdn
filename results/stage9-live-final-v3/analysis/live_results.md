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

## Forecast model comparison

The case-weighted overall live MAE was 0.2823 for persistence, 0.2548 for the moving average, and 0.3017 for the originally logged P-ELM checkpoint. Because each executed case produced only 6-12 labeled rows and reloaded the checkpoint, the configured 16-row update threshold was never reached within a case. A post-hoc continuous test-then-learn replay carried 52 updates across the recorded case sequence and reduced P-ELM MAE to 0.2453, compared with 0.2516 for online linear regression. This replay did not control the executed flows. Synthetic prequential P-ELM MAE was 0.1335, worse than persistence (0.0939) and online linear regression (0.0935), so the evidence does not support a general P-ELM accuracy claim. Full per-horizon and active-intent results are in `model-comparison/`.

## Reactive sensitivity

The executed reactive policy used a 0.08 utilization margin and a 10 s cooldown. A post-hoc replay of recorded reactive decisions produced 1.4 switches per case for cooldowns of 5 or 10 s and 0.6 for a 15 s cooldown; margins from 0.04 to 0.12 did not change replayed counts because the safe-limit condition dominated. This replay cannot estimate counterfactual retransmissions or completion time. Full outputs are in `reactive-sensitivity/`.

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
