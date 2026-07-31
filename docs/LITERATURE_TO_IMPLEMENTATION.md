# Literature-to-implementation map

The EndNote library contains 18 active references. The implementation uses their ideas as a connected design rather than copying a third independent method.

| Literature group | References in the supplied library | Implemented influence |
| --- | --- | --- |
| Online learning | *Parallelized extreme learning machine for online data classification* | SVD-informed hidden layer, parallel batch models, bounded Knowledge Base, and online updates; changed from classification to multi-horizon regression |
| Traffic prediction | *Network Traffic Prediction in an Edge–Cloud Continuum Network for Multiple Network Service Providers* | chronological telemetry windows and future traffic horizons |
| SDN routing | *MER-SDN*, *AIRSDN*, and the DRL routing framework for ONOS/Mininet | traffic-aware path control, ONOS integration, and routing comparison metrics |
| SDN experimentation | *A tutorial on software-defined networks emulation* | explicit Mininet link properties and repeatable controller tests |
| CI/CD intelligence | the mapping study, ML optimization paper, AI-driven DevOps automation paper, intelligent pipeline paper, build-failure studies, and RL workflow optimization paper | deployment-intent schema, pipeline gate, early decision point, blocked evaluation, and deployment outcome metrics |
| Scheduling and orchestration | *DAScheduler*, the functionality-aware offloading work, the cloud-native autonomic management framework, and COGNIFOG | path/delay/parallelism candidate search and feedback control loop |
| Operational evidence | the LLM-driven DevOps recommendation system | explainable plan reasons, evaluation logs, and evidence-oriented reporting |

## What remains original in this project

The main contribution is the coupling between deployment intent and online network forecasting. The predictor sees artifact size, replicas, rollout, deadline, and parallelism before bytes enter the network. Its uncertainty is then used to jointly choose route, release time, and transfer fan-out. None of the retained legacy prototypes provided this complete loop: one predicted intrusion classes, while the other reacted to already-observed traffic.

The `legacy/elm_parallel/` code remains useful for checking the P-ELM lineage and reproducing the earlier classification work. The `legacy/traffic_aware_sdn/` code remains the lineage for the diamond topology and reactive path control. Experimental claims for the paper should be produced only from `src/prodeploy_sdn/` and the new Mininet topology.
