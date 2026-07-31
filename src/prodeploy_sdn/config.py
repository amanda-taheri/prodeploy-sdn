from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class OnosSettings:
    base_url: str
    username: str
    password: str
    request_timeout_seconds: float


@dataclass(frozen=True)
class TelemetryPort:
    device_id: str
    port: int


@dataclass(frozen=True)
class FlowSpec:
    device_id: str
    in_port: int
    out_port: int
    destination: str


@dataclass(frozen=True)
class PathSettings:
    path_id: str
    capacity_bps: float
    telemetry_ports: tuple[TelemetryPort, ...]
    flows: tuple[FlowSpec, ...]


@dataclass(frozen=True)
class TelemetrySettings:
    sample_interval_seconds: float
    history_size: int
    horizon_steps: tuple[int, ...]
    lag_steps: tuple[int, ...]


@dataclass(frozen=True)
class ModelSettings:
    hidden_size: int
    workers: int
    knowledge_base_size: int
    ridge: float
    recency_decay: float
    under_prediction_weight: float
    random_state: int


@dataclass(frozen=True)
class ControllerSettings:
    safe_utilization: float
    switch_margin: float
    cooldown_seconds: float
    uncertainty_multiplier: float
    max_defer_seconds: int
    switch_cost: float
    defer_cost_per_second: float
    rollout_reduction_cost: float
    deadline_penalty_weight: float


@dataclass(frozen=True)
class AppConfig:
    onos: OnosSettings
    telemetry: TelemetrySettings
    model: ModelSettings
    controller: ControllerSettings
    paths: tuple[PathSettings, ...]


def _required(data: dict[str, Any], key: str) -> Any:
    if key not in data:
        raise ValueError(f"Missing configuration key: {key}")
    return data[key]


def load_config(path: str | Path) -> AppConfig:
    with Path(path).open("r", encoding="utf-8") as stream:
        raw = json.load(stream)

    onos_raw = _required(raw, "onos")
    password_env = str(onos_raw.get("password_env", "PRODEPLOY_ONOS_PASSWORD"))
    # Keep credentials outside the experiment configuration committed to Git.
    password = os.environ.get(password_env, "rocks")
    onos = OnosSettings(
        base_url=str(_required(onos_raw, "base_url")).rstrip("/"),
        username=str(onos_raw.get("username", "onos")),
        password=password,
        request_timeout_seconds=float(onos_raw.get("request_timeout_seconds", 5.0)),
    )

    telemetry_raw = _required(raw, "telemetry")
    telemetry = TelemetrySettings(
        sample_interval_seconds=float(telemetry_raw.get("sample_interval_seconds", 5.0)),
        history_size=int(telemetry_raw.get("history_size", 32)),
        horizon_steps=tuple(int(value) for value in telemetry_raw.get("horizon_steps", [1, 2, 3])),
        lag_steps=tuple(int(value) for value in telemetry_raw.get("lag_steps", [0, 1, 2, 3, 5])),
    )

    model_raw = _required(raw, "model")
    model = ModelSettings(
        hidden_size=int(model_raw.get("hidden_size", 48)),
        workers=int(model_raw.get("workers", 2)),
        knowledge_base_size=int(model_raw.get("knowledge_base_size", 20)),
        ridge=float(model_raw.get("ridge", 1e-3)),
        recency_decay=float(model_raw.get("recency_decay", 0.96)),
        under_prediction_weight=float(model_raw.get("under_prediction_weight", 2.5)),
        random_state=int(model_raw.get("random_state", 42)),
    )

    controller_raw = _required(raw, "controller")
    controller = ControllerSettings(
        safe_utilization=float(controller_raw.get("safe_utilization", 0.8)),
        switch_margin=float(controller_raw.get("switch_margin", 0.08)),
        cooldown_seconds=float(controller_raw.get("cooldown_seconds", 10.0)),
        uncertainty_multiplier=float(controller_raw.get("uncertainty_multiplier", 1.5)),
        max_defer_seconds=int(controller_raw.get("max_defer_seconds", 15)),
        switch_cost=float(controller_raw.get("switch_cost", 0.04)),
        defer_cost_per_second=float(controller_raw.get("defer_cost_per_second", 0.003)),
        rollout_reduction_cost=float(controller_raw.get("rollout_reduction_cost", 0.025)),
        deadline_penalty_weight=float(controller_raw.get("deadline_penalty_weight", 1.0)),
    )

    # Path definitions keep topology-specific port numbers out of controller code.
    paths = []
    for item in _required(raw, "paths"):
        ports = tuple(
            TelemetryPort(device_id=str(port["device_id"]), port=int(port["port"]))
            for port in item["telemetry_ports"]
        )
        flows = tuple(
            FlowSpec(
                device_id=str(flow["device_id"]),
                in_port=int(flow["in_port"]),
                out_port=int(flow["out_port"]),
                destination=str(flow["destination"]),
            )
            for flow in item["flows"]
        )
        paths.append(
            PathSettings(
                path_id=str(item["id"]),
                capacity_bps=float(item["capacity_bps"]),
                telemetry_ports=ports,
                flows=flows,
            )
        )

    if len(paths) < 2:
        raise ValueError("At least two candidate paths are required")

    return AppConfig(
        onos=onos,
        telemetry=telemetry,
        model=model,
        controller=controller,
        paths=tuple(paths),
    )
