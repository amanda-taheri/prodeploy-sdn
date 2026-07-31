from __future__ import annotations

import unittest

from prodeploy_sdn.domain import DeploymentIntent
from prodeploy_sdn.traffic.generator import IperfCommandBuilder


class TrafficTests(unittest.TestCase):
    def test_deployment_command_uses_artifact_fanout_and_parallelism(self) -> None:
        intent = DeploymentIntent(
            deployment_id="d-3",
            artifact_bytes=50_000_000,
            replicas=4,
            parallelism=2,
            source_host="h1",
            target_hosts=("n1", "n2", "n3", "n4"),
        )
        command = IperfCommandBuilder.deployment("10.0.0.2", intent)

        self.assertEqual(command[0], "iperf3")
        self.assertEqual(command[command.index("-n") + 1], "200000000")
        self.assertEqual(command[command.index("-P") + 1], "2")


if __name__ == "__main__":
    unittest.main()
