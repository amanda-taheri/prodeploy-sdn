# Suggested figure captions

1. **Dataset overview.** Capacity-normalized utilization of the two candidate paths in a representative segment of the synthetic training trace. Shaded intervals indicate active deployment traffic.
2. **Forecast accuracy.** MAE and RMSE of the online P-ELM at 5–60 s horizons under blocked and prequential test-then-learn evaluation.
3. **Network safety ablation.** Mean safe-utilization violation rate and p95 peak utilization for the mixed and burst-stress scenarios. Error bars denote bootstrap 95% confidence intervals across paired held-out seeds.
4. **Deployment performance ablation.** Mean completion time and deadline-miss rate for static, reactive, and predictive variants in both synthetic scenarios. Error bars denote bootstrap 95% confidence intervals.
5. **Control stability and actions.** Route switches, deferred deployments, and parallelism reductions by scenario and controller variant. Lower switching indicates greater route stability.
6. **Safety–speed trade-off.** Mean deployment completion time versus safe-utilization violation rate in each scenario. The preferred region is toward the lower-left corner.
7. **Outcome distributions.** Per-seed distributions of completion time, overload rate, and path switches by scenario and controller variant.

All stage-8 figures are synthetic results and should be labeled as such in the paper.
