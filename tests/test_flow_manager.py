from __future__ import annotations

import unittest

from prodeploy_sdn.config import FlowSpec, PathSettings
from prodeploy_sdn.sdn.flow_manager import OnosFlowManager


class FakeFlowClient:
    def __init__(self) -> None:
        self.installed: list[dict] = []
        self.events: list[str] = []
        self.next_id = 1

    def install_flow(self, device_id, flow, app_id):
        stored = dict(flow)
        stored["id"] = str(self.next_id)
        stored["appId"] = app_id
        self.next_id += 1
        self.installed.append(stored)
        self.events.append("install")

    def flows(self, device_id=None):
        if device_id is None:
            return list(self.installed)
        return [flow for flow in self.installed if flow["deviceId"] == device_id]

    def delete_flow(self, device_id, flow_id):
        self.events.append("delete")
        self.installed = [flow for flow in self.installed if flow["id"] != flow_id]


def make_path(path_id: str, out_port: int) -> PathSettings:
    return PathSettings(
        path_id=path_id,
        capacity_bps=20_000_000,
        telemetry_ports=(),
        flows=(FlowSpec("s1", 1, out_port, "10.0.0.2/32"),),
    )


class FlowManagerTests(unittest.TestCase):
    def test_flow_switch_installs_new_rules_before_deleting_old_rules(self) -> None:
        client = FakeFlowClient()
        manager = OnosFlowManager(client, (make_path("upper", 2), make_path("lower", 3)))
        manager.switch_path("upper")
        client.events.clear()

        manager.switch_path("lower")

        first_delete = client.events.index("delete")
        self.assertEqual(client.events[:first_delete], ["install", "install"])
        self.assertEqual(manager.current_path, "lower")

    def test_verification_interval_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            OnosFlowManager(
                FakeFlowClient(),
                (make_path("upper", 2),),
                verify_interval_seconds=0.0,
            )

if __name__ == "__main__":
    unittest.main()
