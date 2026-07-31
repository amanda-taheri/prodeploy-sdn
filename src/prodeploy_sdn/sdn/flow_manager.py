from __future__ import annotations

import time
from collections.abc import Iterable

from prodeploy_sdn.config import FlowSpec, PathSettings
from prodeploy_sdn.telemetry.onos import OnosClient


class FlowInstallationError(RuntimeError):
    pass


class OnosFlowManager:
    def __init__(
        self,
        client: OnosClient,
        paths: tuple[PathSettings, ...],
        app_id: str = "org.prodeploy.sdn",
        priority_base: int = 45000,
        verify_attempts: int = 3,
        verify_interval_seconds: float = 0.25,
    ) -> None:
        self.client = client
        self.paths = {path.path_id: path for path in paths}
        self.app_id = app_id
        self.priority_base = priority_base
        if verify_attempts < 1:
            raise ValueError("verify_attempts must be at least one")
        if verify_interval_seconds <= 0:
            raise ValueError("verify_interval_seconds must be positive")
        self.verify_attempts = verify_attempts
        self.verify_interval_seconds = verify_interval_seconds
        self.current_path: str | None = None
        self.current_flow_ids: list[tuple[str, str]] = []
        self.generation = 0

    def switch_path(self, path_id: str) -> bool:
        if path_id not in self.paths:
            raise ValueError(f"Unknown path: {path_id}")
        if path_id == self.current_path:
            return False

        path = self.paths[path_id]
        self.generation += 1
        priority = self.priority_base + (self.generation % 10_000)
        expected = 0
        old_flow_ids = self._application_flow_ids()

        # New rules are installed before old rules are removed.
        for flow_spec in path.flows:
            self.client.install_flow(
                flow_spec.device_id,
                self._ipv4_flow(flow_spec, priority),
                self.app_id,
            )
            self.client.install_flow(
                flow_spec.device_id,
                self._arp_flow(flow_spec, priority),
                self.app_id,
            )
            expected += 2

        new_flow_ids = self._wait_until_present(path, priority, expected)
        if len(new_flow_ids) < expected:
            self._delete_flow_ids(new_flow_ids)
            raise FlowInstallationError(
                f"ONOS confirmed {len(new_flow_ids)}/{expected} rules for path {path_id}"
            )

        self.current_path = path_id
        self.current_flow_ids = new_flow_ids

        self._delete_flow_ids([item for item in old_flow_ids if item not in new_flow_ids])
        return True

    def _wait_until_present(
        self,
        path: PathSettings,
        priority: int,
        expected: int,
    ) -> list[tuple[str, str]]:
        matched: list[tuple[str, str]] = []
        for attempt in range(self.verify_attempts):
            matched = self._generation_flow_ids(path, priority)
            if len(matched) >= expected:
                return matched
            if attempt + 1 < self.verify_attempts:
                time.sleep(self.verify_interval_seconds)
        return matched

    def _generation_flow_ids(
        self,
        path: PathSettings,
        priority: int,
    ) -> list[tuple[str, str]]:
        devices = {flow.device_id for flow in path.flows}
        matched: list[tuple[str, str]] = []
        for device_id in devices:
            for flow in self.client.flows(device_id):
                if flow.get("appId") != self.app_id or int(flow.get("priority", -1)) != priority:
                    continue
                flow_id = flow.get("id")
                if flow_id:
                    matched.append((device_id, str(flow_id)))
        return matched

    def _application_flow_ids(self) -> list[tuple[str, str]]:
        matched: list[tuple[str, str]] = []
        for flow in self.client.flows():
            if flow.get("appId") != self.app_id:
                continue
            device_id = flow.get("deviceId")
            flow_id = flow.get("id")
            if device_id and flow_id:
                matched.append((str(device_id), str(flow_id)))
        return matched

    def _delete_flow_ids(self, flow_ids: Iterable[tuple[str, str]]) -> None:
        for device_id, flow_id in flow_ids:
            self.client.delete_flow(device_id, flow_id)

    def _base_flow(
        self,
        flow: FlowSpec,
        priority: int,
        eth_type: str,
        extra_criteria: Iterable[dict] = (),
    ) -> dict:
        criteria = [
            {"type": "IN_PORT", "port": str(flow.in_port)},
            {"type": "ETH_TYPE", "ethType": eth_type},
            *extra_criteria,
        ]
        return {
            "priority": priority,
            "timeout": 0,
            "isPermanent": True,
            "deviceId": flow.device_id,
            "appId": self.app_id,
            "treatment": {
                "instructions": [{"type": "OUTPUT", "port": str(flow.out_port)}]
            },
            "selector": {"criteria": criteria},
        }

    def _ipv4_flow(self, flow: FlowSpec, priority: int) -> dict:
        return self._base_flow(
            flow,
            priority,
            "0x0800",
            [{"type": "IPV4_DST", "ip": flow.destination}],
        )

    def _arp_flow(self, flow: FlowSpec, priority: int) -> dict:
        return self._base_flow(flow, priority, "0x0806")
