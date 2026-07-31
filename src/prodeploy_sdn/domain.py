from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class DeploymentIntent:
    deployment_id: str
    artifact_bytes: int
    replicas: int
    parallelism: int
    source_host: str
    target_hosts: tuple[str, ...]
    rollout: str = "rolling"
    deadline_seconds: float = 300.0
    requested_at: datetime = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        if self.artifact_bytes < 0:
            raise ValueError("artifact_bytes cannot be negative")
        if self.replicas < 1:
            raise ValueError("replicas must be at least one")
        if self.parallelism < 1:
            raise ValueError("parallelism must be at least one")
        if not self.target_hosts:
            raise ValueError("target_hosts cannot be empty")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DeploymentIntent":
        requested_at = data.get("requested_at")
        if isinstance(requested_at, str):
            requested_at = datetime.fromisoformat(requested_at.replace("Z", "+00:00"))

        return cls(
            deployment_id=str(data["deployment_id"]),
            artifact_bytes=int(data["artifact_bytes"]),
            replicas=int(data["replicas"]),
            parallelism=int(data.get("parallelism", 1)),
            source_host=str(data.get("source_host", "deployer")),
            target_hosts=tuple(str(item) for item in data["target_hosts"]),
            rollout=str(data.get("rollout", "rolling")),
            deadline_seconds=float(data.get("deadline_seconds", 300.0)),
            requested_at=requested_at or utc_now(),
        )

    @classmethod
    def idle(cls, timestamp: datetime | None = None) -> "DeploymentIntent":
        return cls(
            deployment_id="idle",
            artifact_bytes=0,
            replicas=1,
            parallelism=1,
            source_host="none",
            target_hosts=("none",),
            rollout="none",
            requested_at=timestamp or utc_now(),
        )

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["target_hosts"] = list(self.target_hosts)
        result["requested_at"] = self.requested_at.isoformat()
        return result


@dataclass(frozen=True)
class PortMetric:
    device_id: str
    port: int
    interval_seconds: float
    received_bytes: int
    sent_bytes: int
    received_packets: int = 0
    sent_packets: int = 0
    packets_dropped: int = 0
    packets_in_error: int = 0

    @property
    def bits_per_second(self) -> float:
        if self.interval_seconds <= 0:
            return 0.0
        return 8.0 * (self.received_bytes + self.sent_bytes) / self.interval_seconds


@dataclass(frozen=True)
class PathSnapshot:
    path_id: str
    timestamp: datetime
    capacity_bps: float
    throughput_bps: float
    utilization: float
    rtt_ms: float = 0.0
    loss_percent: float = 0.0
    active_flows: int = 0

    def __post_init__(self) -> None:
        if self.capacity_bps <= 0:
            raise ValueError("capacity_bps must be positive")


@dataclass(frozen=True)
class PathForecast:
    path_id: str
    utilization: tuple[float, ...]
    uncertainty: tuple[float, ...]
    model_ready: bool


@dataclass(frozen=True)
class DeploymentPlan:
    deployment_id: str
    path_id: str
    start_delay_seconds: int
    rollout_parallelism: int
    predicted_utilization: float
    uncertainty: float
    should_switch_path: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

