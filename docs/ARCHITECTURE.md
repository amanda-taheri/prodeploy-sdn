# Architecture

## Research contribution

ProDeploy-SDN treats a deployment as a forecastable network event. The controller combines recent path telemetry with deployment intent, predicts utilization over several future horizons, and returns a path, start delay, and rollout parallelism. This joins decisions that are usually studied separately: CI/CD scheduling, traffic forecasting, and SDN routing.

## Seven implemented stages

1. **Clean project boundary.** The original implementations are retained under `legacy/`. New code, configuration, examples, and tests are independent of the source ZIP.
2. **Leakage-free online P-ELM regression.** The classifier was redesigned as a multi-output utilization regressor. Knowledge Base reliability uses only earlier validation batches, and prequential evaluation always predicts before learning.
3. **ONOS telemetry and dataset schema.** Delta byte counters, flow counts, optional RTT, loss probes, normalized deployment intent, lagged inputs, and delayed horizon labels are joined chronologically.
4. **Traffic generation.** The Mininet topology has explicit bandwidth, delay, and queue limits. Deployment and background flows use different host pairs. Safe `iperf3` command builders and a deterministic synthetic workload are included.
5. **Reactive baseline.** Routing decisions use capacity-normalized utilization, a switching margin, and a cooldown. This creates a fairer baseline than a raw byte threshold.
6. **Predictive control and CI/CD gate.** The controller searches path, delay, and parallelism candidates. Flow updates are make-before-break and verified before old rules are removed. Jenkins and GitHub Actions examples consume the HTTP plan.
7. **Verification and comparison.** Unit tests cover the model, chronology, telemetry, controllers, traffic commands, gate state, and flow ordering. The closed-loop benchmark compares network safety and deployment outcomes under identical seeds.

## Runtime control loop

```text
ONOS delta counters + probe file
              |
              v
       PathSnapshot stream
          |           |
          |           +--> delayed labels --> CSV --> test-then-learn P-ELM
          v
deployment intent --> multi-horizon forecast + uncertainty
                               |
                               v
              path / delay / parallelism search
                      |                 |
                      v                 v
           make-before-break ONOS     CI/CD plan
                    flows          (sleep and fan-out)
```

## Runtime services

`prodeploy serve` starts a telemetry loop and an HTTP service:

- `GET /health` reports model, path, and active deployment state.
- `POST /v1/deployments/plan` returns the executable deployment plan.
- `POST /v1/deployments/complete` closes the current deployment window.

Only one deployment is modeled at a time. A concurrent request receives HTTP 409 rather than silently mixing two deployment intents in the training stream. If a plan includes a delay, the intent becomes active in the dataset only when the planned start time is reached.

## Safe flow updates

Each route generation receives a distinct priority under the `org.prodeploy.sdn` application ID. The flow manager installs IPv4 and ARP rules in both directions, polls ONOS to obtain and confirm the real flow IDs, changes its local active state, and only then deletes the previous IDs. Failed verification removes the incomplete generation and retains the old route.
