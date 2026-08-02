# Reactive baseline sensitivity

This is a post-hoc decision replay over the recorded reactive telemetry. It checks whether switch commands remain frequent when the margin and cooldown change. It does not estimate counterfactual completion time, retransmissions, or utilization, because a different switch would have changed the subsequent telemetry.

The executed setting used a 0.08 utilization margin and a 10 s cooldown. Replay matched the observed per-case switch count in 80.0% of reactive cases.

| Scenario | Margin | Cooldown (s) | Cases | Mean replayed switches | Any-switch rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| all | 0.04 | 5 | 20 | 1.400 | 1.000 |
| mixed | 0.04 | 5 | 10 | 1.400 | 1.000 |
| ramp_stress | 0.04 | 5 | 10 | 1.400 | 1.000 |
| all | 0.04 | 10 | 20 | 1.400 | 1.000 |
| mixed | 0.04 | 10 | 10 | 1.400 | 1.000 |
| ramp_stress | 0.04 | 10 | 10 | 1.400 | 1.000 |
| all | 0.04 | 15 | 20 | 0.600 | 0.600 |
| mixed | 0.04 | 15 | 10 | 0.600 | 0.600 |
| ramp_stress | 0.04 | 15 | 10 | 0.600 | 0.600 |
| all | 0.08 | 5 | 20 | 1.400 | 1.000 |
| mixed | 0.08 | 5 | 10 | 1.400 | 1.000 |
| ramp_stress | 0.08 | 5 | 10 | 1.400 | 1.000 |
| all | 0.08 | 10 | 20 | 1.400 | 1.000 |
| mixed | 0.08 | 10 | 10 | 1.400 | 1.000 |
| ramp_stress | 0.08 | 10 | 10 | 1.400 | 1.000 |
| all | 0.08 | 15 | 20 | 0.600 | 0.600 |
| mixed | 0.08 | 15 | 10 | 0.600 | 0.600 |
| ramp_stress | 0.08 | 15 | 10 | 0.600 | 0.600 |
| all | 0.12 | 5 | 20 | 1.400 | 1.000 |
| mixed | 0.12 | 5 | 10 | 1.400 | 1.000 |
| ramp_stress | 0.12 | 5 | 10 | 1.400 | 1.000 |
| all | 0.12 | 10 | 20 | 1.400 | 1.000 |
| mixed | 0.12 | 10 | 10 | 1.400 | 1.000 |
| ramp_stress | 0.12 | 10 | 10 | 1.400 | 1.000 |
| all | 0.12 | 15 | 20 | 0.600 | 0.600 |
| mixed | 0.12 | 15 | 10 | 0.600 | 0.600 |
| ramp_stress | 0.12 | 15 | 10 | 0.600 | 0.600 |
