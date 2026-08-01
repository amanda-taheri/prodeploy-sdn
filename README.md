# ProDeploy-SDN

ProDeploy-SDN is a research prototype for network-aware CI/CD deployment control. It combines short-horizon online traffic forecasting with proactive SDN routing and deployment gating.

The repository contains two separate areas:

- `legacy/` keeps a clean reference copy of the original ELM and traffic-aware SDN prototypes.
- `src/prodeploy_sdn/` contains the integrated implementation used by the new experiments.

The source ZIP is never modified. Routine runtime data, trained models, and logs are ignored by Git. The frozen synthetic dataset and Stage 8 evidence package are versioned because they are inputs and outputs of the manuscript analysis.

## Main workflow

1. ONOS port statistics are converted to capacity-normalized path telemetry.
2. Deployment metadata and recent telemetry form a chronological feature window.
3. An online multi-output P-ELM predicts future path utilization.
4. The controller evaluates path, delay, and rollout candidates.
5. ONOS flows are changed with a make-before-break update.
6. The pipeline receives an executable deployment plan.
7. Observations are evaluated before they are used for model updates.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e '.[dev,analysis]'
```

## Run tests

```bash
python3 -m unittest discover -s tests -v
```

## Useful commands

```bash
prodeploy synthetic-dataset --samples 600 --output data/collected/synthetic.csv
prodeploy evaluate --dataset data/collected/synthetic.csv
prodeploy benchmark --dataset data/collected/synthetic.csv --deployments 12
prodeploy --config config/paper.json paper-suite --overwrite
prodeploy collect --rounds 120 --dataset data/collected/live.csv
prodeploy serve
python3 -m prodeploy_sdn.experiments.forecast_baselines
python3 -m prodeploy_sdn.experiments.reactive_sensitivity
```

The Mininet topology and ONOS setup are documented in `mininet/README.md`. The HTTP deployment gate is intended to be called from Jenkins, GitHub Actions, GitLab CI, or another pipeline runner.

The completed live evidence package is in `results/stage9-live-final-v3/`: 100 paired ONOS/Mininet cases, raw telemetry and flow evidence, statistical summaries, and paper-ready PNG/SVG figures.

## Documentation

- `docs/ARCHITECTURE.md` describes the seven implementation stages and runtime control loop.
- `docs/DATASET.md` defines every feature, target, and leakage-prevention rule.
- `docs/EXPERIMENTS.md` gives the reproducible evaluation protocol.
- `docs/STAGE8.md` explains the frozen synthetic paper run and every generated artifact.
- `docs/STAGE9_LIVE.md` defines the paired live ONOS/Mininet experiment and its evidence package.
- `docs/LITERATURE_TO_IMPLEMENTATION.md` maps the EndNote literature to implemented design choices.

## Evaluation rule

Traffic observations are processed in time order. Every sample is predicted and scored before it is added to the training stream. The final test block is never used to select Knowledge Base entries or tune controller thresholds. Forecast results are also compared with persistence, moving-average, frozen linear, and online linear baselines; the manuscript does not claim that P-ELM dominates them in raw MAE.

## License

ProDeploy-SDN is released under the [MIT License](LICENSE).

Copyright (c) 2026 Amanda Taheri.
