from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone

import numpy as np

from prodeploy_sdn.config import AppConfig
from prodeploy_sdn.controllers.predictive import PredictiveController
from prodeploy_sdn.controllers.reactive import ReactiveController
from prodeploy_sdn.data.features import FeatureEncoder
from prodeploy_sdn.domain import DeploymentIntent
from prodeploy_sdn.models.online_pelm import OnlineParallelELMRegressor
from prodeploy_sdn.traffic.synthetic import SyntheticNetwork


@dataclass(frozen=True)
class BenchmarkMetrics:
    policy: str
    completed_deployments: int
    mean_completion_seconds: float
    p95_completion_seconds: float
    deadline_miss_rate: float
    overload_rate: float
    mean_peak_utilization: float
    p95_peak_utilization: float
    path_switches: int
    deferred_deployments: int
    reduced_parallelism_deployments: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PendingDeployment:
    intent: DeploymentIntent
    path_id: str
    parallelism: int
    requested_step: int
    start_step: int


def run_synthetic_benchmark(
    config: AppConfig,
    model: OnlineParallelELMRegressor,
    deployments: int = 12,
    random_state: int = 2026,
) -> list[BenchmarkMetrics]:
    if deployments < 1:
        raise ValueError("deployments must be positive")
    return [
        _run_policy(config, model, "reactive", deployments, random_state),
        _run_policy(config, model, "predictive", deployments, random_state),
    ]


def _run_policy(
    config: AppConfig,
    model: OnlineParallelELMRegressor,
    policy: str,
    deployment_limit: int,
    random_state: int,
) -> BenchmarkMetrics:
    interval = config.telemetry.sample_interval_seconds
    network = SyntheticNetwork(
        path_capacities={path.path_id: path.capacity_bps for path in config.paths},
        interval_seconds=interval,
        random_state=random_state,
    )
    clock = [0.0]
    reactive = ReactiveController(
        safe_utilization=config.controller.safe_utilization,
        switch_margin=config.controller.switch_margin,
        cooldown_seconds=config.controller.cooldown_seconds,
        clock=lambda: clock[0],
    )
    predictive = PredictiveController(
        model=model,
        encoder=FeatureEncoder(config.telemetry.lag_steps),
        horizon_steps=config.telemetry.horizon_steps,
        sample_interval_seconds=interval,
        history_size=config.telemetry.history_size,
        safe_utilization=config.controller.safe_utilization,
        uncertainty_multiplier=config.controller.uncertainty_multiplier,
        max_defer_seconds=config.controller.max_defer_seconds,
        switch_cost=config.controller.switch_cost,
        defer_cost_per_second=config.controller.defer_cost_per_second,
    )
    # Both policies receive the same background noise and deployment sequence.
    workload_rng = np.random.default_rng(random_state + 10_000)
    current_path: str | None = None
    pending: PendingDeployment | None = None
    active_request: PendingDeployment | None = None
    requested = 0
    completion_times: list[float] = []
    deadline_misses = 0
    peaks: list[float] = []
    overload_ticks = 0
    switches = 0
    deferred = 0
    reduced = 0
    next_request_step = 8
    max_steps = 6000

    for step in range(max_steps):
        clock[0] = step * interval
        was_active = network.transfer is not None
        snapshots = network.advance()
        peak = max(snapshot.utilization for snapshot in snapshots)
        peaks.append(peak)
        overload_ticks += int(peak > config.controller.safe_utilization)

        if was_active and network.transfer is None and active_request is not None:
            elapsed = (step - active_request.requested_step + 1) * interval
            completion_times.append(elapsed)
            deadline_misses += int(elapsed > active_request.intent.deadline_seconds)
            active_request = None
            next_request_step = step + 5

        if policy == "reactive":
            decision = reactive.choose(snapshots)
            if decision.should_switch and current_path is not None:
                switches += 1
            current_path = decision.path_id
            if network.transfer is not None:
                network.reroute_deployment(current_path)
        else:
            predictive.update_history(snapshots)

        if pending is not None and step >= pending.start_step and network.transfer is None:
            running_intent = replace(pending.intent, parallelism=pending.parallelism)
            network.start_deployment(running_intent, pending.path_id)
            active_request = pending
            pending = None

        ready_for_request = (
            requested < deployment_limit
            and step >= next_request_step
            and pending is None
            and network.transfer is None
            and active_request is None
        )
        if ready_for_request:
            intent = _next_intent(workload_rng, requested, network.timestamp)
            if policy == "predictive":
                plan = predictive.plan(snapshots, intent, current_path)
                if plan.should_switch_path and current_path is not None:
                    switches += 1
                current_path = plan.path_id
                delay_steps = int(np.ceil(plan.start_delay_seconds / interval))
                parallelism = plan.rollout_parallelism
                deferred += int(plan.start_delay_seconds > 0)
                reduced += int(parallelism < intent.parallelism)
            else:
                delay_steps = 0
                parallelism = intent.parallelism

            pending = PendingDeployment(
                intent=intent,
                path_id=current_path or snapshots[0].path_id,
                parallelism=parallelism,
                requested_step=step,
                start_step=step + delay_steps,
            )
            requested += 1

        if len(completion_times) == deployment_limit:
            break

    if len(completion_times) != deployment_limit:
        raise RuntimeError("Synthetic benchmark did not finish within the step limit")

    completion_array = np.asarray(completion_times, dtype=float)
    peak_array = np.asarray(peaks, dtype=float)
    return BenchmarkMetrics(
        policy=policy,
        completed_deployments=len(completion_times),
        mean_completion_seconds=float(np.mean(completion_array)),
        p95_completion_seconds=float(np.percentile(completion_array, 95)),
        deadline_miss_rate=deadline_misses / len(completion_times),
        overload_rate=overload_ticks / len(peaks),
        mean_peak_utilization=float(np.mean(peak_array)),
        p95_peak_utilization=float(np.percentile(peak_array, 95)),
        path_switches=switches,
        deferred_deployments=deferred,
        reduced_parallelism_deployments=reduced,
    )


def _next_intent(
    rng: np.random.Generator,
    index: int,
    requested_at: datetime,
) -> DeploymentIntent:
    replicas = int(rng.choice([2, 4, 6, 8]))
    parallelism = int(rng.choice([2, 4, 6]))
    artifact_mb = int(rng.choice([20, 40, 80, 120]))
    return DeploymentIntent(
        deployment_id=f"benchmark-{index + 1:03d}",
        artifact_bytes=artifact_mb * 1024 * 1024,
        replicas=replicas,
        parallelism=min(parallelism, replicas),
        source_host="h1",
        target_hosts=tuple(f"node-{number + 1}" for number in range(replicas)),
        rollout=str(rng.choice(["rolling", "canary", "full"])),
        deadline_seconds=float(rng.choice([120, 180, 240])),
        requested_at=requested_at.astimezone(timezone.utc),
    )
