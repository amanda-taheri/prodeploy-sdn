from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import replace
from typing import Iterable

import numpy as np

from prodeploy_sdn.data.features import FeatureEncoder
from prodeploy_sdn.domain import (
    DeploymentIntent,
    DeploymentPlan,
    PathForecast,
    PathSnapshot,
)
from prodeploy_sdn.models.online_pelm import OnlineParallelELMRegressor


class PredictiveController:
    def __init__(
        self,
        model: OnlineParallelELMRegressor,
        encoder: FeatureEncoder,
        horizon_steps: tuple[int, ...],
        sample_interval_seconds: float,
        history_size: int = 32,
        safe_utilization: float = 0.8,
        uncertainty_multiplier: float = 1.5,
        max_defer_seconds: int = 15,
        switch_cost: float = 0.04,
        defer_cost_per_second: float = 0.003,
    ) -> None:
        if model.output_size != len(horizon_steps):
            raise ValueError("Model output size must match horizon_steps")
        self.model = model
        self.encoder = encoder
        self.horizon_steps = horizon_steps
        self.sample_interval_seconds = sample_interval_seconds
        self.safe_utilization = safe_utilization
        self.uncertainty_multiplier = uncertainty_multiplier
        self.max_defer_seconds = max_defer_seconds
        self.switch_cost = switch_cost
        self.defer_cost_per_second = defer_cost_per_second
        self.history = defaultdict(lambda: deque(maxlen=history_size))

    def update_history(self, snapshots: Iterable[PathSnapshot]) -> None:
        for snapshot in snapshots:
            path_history = self.history[snapshot.path_id]
            if path_history and path_history[-1].timestamp >= snapshot.timestamp:
                continue
            path_history.append(snapshot)

    def forecast(
        self,
        snapshot: PathSnapshot,
        intent: DeploymentIntent,
    ) -> PathForecast:
        history = list(self.history[snapshot.path_id])
        if not history:
            history = [snapshot]

        if self.model.is_ready:
            features = self.encoder.encode(history, intent).reshape(1, -1)
            prediction, uncertainty = self.model.predict(features, return_std=True)
            return PathForecast(
                path_id=snapshot.path_id,
                utilization=tuple(float(np.clip(value, 0.0, 2.0)) for value in prediction[0]),
                uncertainty=tuple(float(max(0.0, value)) for value in uncertainty[0]),
                model_ready=True,
            )

        heuristic = self._cold_start_forecast(snapshot, intent)
        return PathForecast(
            path_id=snapshot.path_id,
            utilization=heuristic,
            uncertainty=tuple(0.12 for _ in self.horizon_steps),
            model_ready=False,
        )

    def plan(
        self,
        snapshots: Iterable[PathSnapshot],
        intent: DeploymentIntent,
        current_path: str | None,
    ) -> DeploymentPlan:
        candidates = list(snapshots)
        if not candidates:
            raise ValueError("No path snapshots were provided")
        self.update_history(candidates)

        parallelism_options = sorted({1, max(1, min(intent.parallelism, intent.replicas))})
        delay_options = sorted(
            {
                0,
                *(
                    int(step * self.sample_interval_seconds)
                    for step in self.horizon_steps
                    if step * self.sample_interval_seconds <= self.max_defer_seconds
                ),
            }
        )

        scored: list[tuple[float, DeploymentPlan]] = []
        # Search a small action space so the gate remains fast and explainable.
        for snapshot in candidates:
            for parallelism in parallelism_options:
                candidate_intent = replace(intent, parallelism=parallelism)
                path_forecast = self.forecast(snapshot, candidate_intent)
                for delay in delay_options:
                    index = self._forecast_index(delay)
                    predicted = path_forecast.utilization[index]
                    uncertainty = path_forecast.uncertainty[index]
                    # The safety margin makes uncertain under-predictions more expensive.
                    guarded = predicted + self.uncertainty_multiplier * uncertainty
                    overflow = max(0.0, guarded - self.safe_utilization)
                    switch_penalty = self.switch_cost if current_path and snapshot.path_id != current_path else 0.0
                    defer_penalty = delay * self.defer_cost_per_second
                    rollout_penalty = 0.025 * (intent.parallelism - parallelism) / max(1, intent.parallelism)
                    cost = guarded + 4.0 * overflow**2 + switch_penalty + defer_penalty + rollout_penalty

                    reason = self._reason(path_forecast.model_ready, guarded, delay, parallelism, intent)
                    scored.append(
                        (
                            cost,
                            DeploymentPlan(
                                deployment_id=intent.deployment_id,
                                path_id=snapshot.path_id,
                                start_delay_seconds=delay,
                                rollout_parallelism=parallelism,
                                predicted_utilization=guarded,
                                uncertainty=uncertainty,
                                should_switch_path=snapshot.path_id != current_path,
                                reason=reason,
                            ),
                        )
                    )

        return min(scored, key=lambda item: item[0])[1]

    def _forecast_index(self, delay_seconds: int) -> int:
        desired_step = max(1, int(round(delay_seconds / self.sample_interval_seconds)))
        return min(
            range(len(self.horizon_steps)),
            key=lambda index: abs(self.horizon_steps[index] - desired_step),
        )

    def _cold_start_forecast(
        self,
        snapshot: PathSnapshot,
        intent: DeploymentIntent,
    ) -> tuple[float, ...]:
        values: list[float] = []
        for step in self.horizon_steps:
            horizon_seconds = max(self.sample_interval_seconds, step * self.sample_interval_seconds)
            deployment_bits = intent.artifact_bytes * 8 * min(intent.parallelism, intent.replicas)
            deployment_load = deployment_bits / (snapshot.capacity_bps * horizon_seconds)
            values.append(float(np.clip(snapshot.utilization + deployment_load, 0.0, 2.0)))
        return tuple(values)

    def _reason(
        self,
        model_ready: bool,
        guarded_utilization: float,
        delay: int,
        parallelism: int,
        intent: DeploymentIntent,
    ) -> str:
        parts = ["online forecast" if model_ready else "cold-start estimate"]
        if guarded_utilization > self.safe_utilization:
            parts.append("capacity risk remains above the safe limit")
        if delay:
            parts.append(f"deployment deferred by {delay}s")
        if parallelism < intent.parallelism:
            parts.append(f"rollout reduced to {parallelism} parallel transfer(s)")
        return "; ".join(parts)
