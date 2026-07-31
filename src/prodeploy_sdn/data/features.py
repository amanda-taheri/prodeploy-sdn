from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from prodeploy_sdn.domain import DeploymentIntent, PathSnapshot


@dataclass(frozen=True)
class FeatureEncoder:
    lag_steps: tuple[int, ...] = (0, 1, 2, 3, 5)

    @property
    def names(self) -> tuple[str, ...]:
        names: list[str] = []
        for lag in self.lag_steps:
            names.extend(
                [
                    f"utilization_lag_{lag}",
                    f"rtt_lag_{lag}",
                    f"loss_lag_{lag}",
                    f"active_flows_lag_{lag}",
                ]
            )
        names.extend(
            [
                "artifact_size",
                "replicas",
                "parallelism",
                "target_count",
                "deadline",
                "rollout_rolling",
                "rollout_canary",
                "rollout_full",
            ]
        )
        return tuple(names)

    @property
    def size(self) -> int:
        return len(self.names)

    def encode(
        self,
        history: Sequence[PathSnapshot],
        intent: DeploymentIntent,
    ) -> np.ndarray:
        if not history:
            raise ValueError("At least one path snapshot is required")

        values: list[float] = []
        for lag in self.lag_steps:
            index = max(0, len(history) - 1 - lag)
            snapshot = history[index]
            values.extend(
                [
                    float(np.clip(snapshot.utilization, 0.0, 2.0)) / 2.0,
                    float(np.clip(snapshot.rtt_ms, 0.0, 2000.0)) / 2000.0,
                    float(np.clip(snapshot.loss_percent, 0.0, 100.0)) / 100.0,
                    float(np.clip(snapshot.active_flows, 0, 200)) / 200.0,
                ]
            )

        rollout = intent.rollout.lower()
        # Fixed domain bounds avoid fitting a scaler on future observations.
        values.extend(
            [
                min(1.0, math.log1p(intent.artifact_bytes) / math.log1p(2_000_000_000)),
                min(1.0, intent.replicas / 32.0),
                min(1.0, intent.parallelism / 16.0),
                min(1.0, len(intent.target_hosts) / 32.0),
                min(1.0, intent.deadline_seconds / 1800.0),
                1.0 if rollout == "rolling" else 0.0,
                1.0 if rollout == "canary" else 0.0,
                1.0 if rollout == "full" else 0.0,
            ]
        )
        return np.asarray(values, dtype=float)
