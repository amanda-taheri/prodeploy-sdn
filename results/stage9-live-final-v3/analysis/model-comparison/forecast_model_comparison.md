# Forecast model comparison

All models use the same chronological feature rows. The synthetic online models score each batch before learning from it. Live logged P-ELM predictions are the original controller outputs. Continuous-replay P-ELM and online linear regression carry 16-row test-then-learn updates across the recorded live case sequence; these replay models did not control the executed flows. The frozen linear model is fitted only on the disclosed synthetic training set. Predictions are bounded to the controller's [0, 2] utilization domain. Confidence intervals resample timestamps for synthetic data and complete cases for live data.

## Synthetic Prequential

| Subset | Model | Rows | Units | MAE | 95% CI |
| --- | --- | ---: | ---: | ---: | ---: |
| all | Persistence | 4638 | 2319 | 0.0939 | [0.0911, 0.0969] |
| active_intent | Persistence | 2194 | 2194 | 0.0826 | [0.0792, 0.0862] |
| all | Moving average | 4638 | 2319 | 0.1158 | [0.1128, 0.1190] |
| active_intent | Moving average | 2194 | 2194 | 0.1031 | [0.0994, 0.1070] |
| all | Linear regression | 4638 | 2319 | 0.1047 | [0.1022, 0.1072] |
| active_intent | Linear regression | 2194 | 2194 | 0.1064 | [0.1032, 0.1096] |
| all | Online linear regression | 4638 | 2319 | 0.0935 | [0.0913, 0.0958] |
| active_intent | Online linear regression | 2194 | 2194 | 0.0883 | [0.0854, 0.0913] |
| all | Online P-ELM | 4638 | 2319 | 0.1335 | [0.1311, 0.1359] |
| active_intent | Online P-ELM | 2194 | 2194 | 0.1341 | [0.1305, 0.1375] |

## Live Replay

| Subset | Model | Rows | Units | MAE | 95% CI |
| --- | --- | ---: | ---: | ---: | ---: |
| all | Persistence | 840 | 100 | 0.2823 | [0.2690, 0.2965] |
| active_intent | Persistence | 320 | 100 | 0.5144 | [0.4872, 0.5406] |
| all | Moving average | 840 | 100 | 0.2548 | [0.2427, 0.2669] |
| active_intent | Moving average | 320 | 100 | 0.4724 | [0.4445, 0.5001] |
| all | Linear regression | 840 | 100 | 1.4533 | [1.4462, 1.4606] |
| active_intent | Linear regression | 320 | 100 | 1.3083 | [1.2887, 1.3279] |
| all | Logged P-ELM | 840 | 100 | 0.3017 | [0.2929, 0.3107] |
| active_intent | Logged P-ELM | 320 | 100 | 0.4674 | [0.4505, 0.4847] |
| all | Continuous-replay P-ELM | 840 | 100 | 0.2453 | [0.2396, 0.2510] |
| active_intent | Continuous-replay P-ELM | 320 | 100 | 0.3305 | [0.3134, 0.3480] |
| all | Online linear regression | 840 | 100 | 0.2516 | [0.2178, 0.2956] |
| active_intent | Online linear regression | 320 | 100 | 0.3432 | [0.3121, 0.3824] |

For synthetic prequential, Online linear regression had the lowest overall MAE (0.0935); Online P-ELM was 0.1335, which is higher than the best result.
For live replay, Continuous-replay P-ELM had the lowest overall MAE (0.2453); Continuous-replay P-ELM was 0.2453, which is equal to the best result.
