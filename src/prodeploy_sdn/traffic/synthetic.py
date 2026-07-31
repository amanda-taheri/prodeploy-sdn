from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np

from prodeploy_sdn.domain import DeploymentIntent, PathSnapshot


@dataclass
class ActiveTransfer:
    intent: DeploymentIntent
    path_id: str
    remaining_bits: float


class SyntheticNetwork:
    def __init__(
        self,
        path_capacities: dict[str, float] | None = None,
        interval_seconds: float = 5.0,
        random_state: int = 42,
        started_at: datetime | None = None,
        scenario: str = "mixed",
    ) -> None:
        if scenario not in {"mixed", "burst_stress"}:
            raise ValueError(f"Unknown synthetic scenario: {scenario}")
        self.path_capacities = path_capacities or {
            "upper": 20_000_000.0,
            "lower": 20_000_000.0,
        }
        self.interval_seconds = interval_seconds
        self.rng = np.random.default_rng(random_state)
        self.started_at = started_at or datetime.now(timezone.utc)
        self.scenario = scenario
        self.step = 0
        self.transfer: ActiveTransfer | None = None

    @property
    def active_intent(self) -> DeploymentIntent:
        if self.transfer is None:
            return DeploymentIntent.idle(self.timestamp)
        return self.transfer.intent

    @property
    def active_path_id(self) -> str | None:
        return self.transfer.path_id if self.transfer else None

    @property
    def timestamp(self) -> datetime:
        return self.started_at + timedelta(seconds=self.step * self.interval_seconds)

    def start_deployment(self, intent: DeploymentIntent, path_id: str) -> None:
        if path_id not in self.path_capacities:
            raise ValueError(f"Unknown path: {path_id}")
        self.transfer = ActiveTransfer(
            intent=intent,
            path_id=path_id,
            remaining_bits=float(intent.artifact_bytes * intent.replicas * 8),
        )

    def reroute_deployment(self, path_id: str) -> None:
        if path_id not in self.path_capacities:
            raise ValueError(f"Unknown path: {path_id}")
        if self.transfer is not None:
            self.transfer.path_id = path_id

    def advance(self) -> list[PathSnapshot]:
        self.step += 1
        snapshots: list[PathSnapshot] = []
        for index, (path_id, capacity) in enumerate(self.path_capacities.items()):
            background = self._background_utilization(index)
            deployment = self._deployment_utilization(path_id, capacity, background)
            noise = self.rng.normal(0.0, 0.015)
            utilization = float(np.clip(background + deployment + noise, 0.0, 1.25))
            overload = max(0.0, utilization - 0.65)
            rtt_ms = 5.0 + 180.0 * overload**2
            loss_percent = min(25.0, 120.0 * max(0.0, utilization - 0.85) ** 2)
            snapshots.append(
                PathSnapshot(
                    path_id=path_id,
                    timestamp=self.timestamp,
                    capacity_bps=capacity,
                    throughput_bps=utilization * capacity,
                    utilization=utilization,
                    rtt_ms=rtt_ms,
                    loss_percent=loss_percent,
                    active_flows=3 + int(12 * background) + (1 if deployment else 0),
                )
            )

        if self.transfer is not None and self.transfer.remaining_bits <= 0:
            self.transfer = None
        return snapshots

    def _background_utilization(self, path_index: int) -> float:
        if self.scenario == "burst_stress":
            # Short bursts reward waiting; longer plateaus exercise rollout shaping.
            phase = path_index * math.pi / 3
            periodic = 0.24 + 0.07 * math.sin(self.step / 10.0 + phase)
            cycle_step = self.step % 96
            short_burst = 0.52 if cycle_step in range(0, 8) else 0.0
            sustained_load = 0.43 if cycle_step in range(36, 61) else 0.0
            return periodic + short_burst + sustained_load

        # Periodic load, bursts, ramps, and drift exercise different forecast regimes.
        phase = path_index * math.pi / 2
        periodic = 0.24 + 0.12 * math.sin(self.step / 11.0 + phase)
        burst = 0.42 if (self.step + 13 * path_index) % 67 in range(0, 7) else 0.0
        ramp = min(0.22, max(0.0, (self.step % 120 - 70) / 220.0))
        drift = 0.12 if self.step > 320 and path_index == 0 else 0.0
        return periodic + burst + ramp + drift

    def _deployment_utilization(self, path_id: str, capacity: float, background: float) -> float:
        if self.transfer is None or self.transfer.path_id != path_id:
            return 0.0
        parallelism = min(self.transfer.intent.parallelism, self.transfer.intent.replicas)
        sender_rate = min(0.85 * capacity, max(0.15 * capacity, 0.18 * capacity * parallelism))
        available_rate = max(0.03 * capacity, (0.95 - background) * capacity)
        transferable = min(
            self.transfer.remaining_bits,
            sender_rate * self.interval_seconds,
            available_rate * self.interval_seconds,
        )
        self.transfer.remaining_bits -= transferable
        return transferable / (capacity * self.interval_seconds)
