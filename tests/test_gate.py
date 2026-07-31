from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from prodeploy_sdn.domain import DeploymentIntent, DeploymentPlan, PathSnapshot
from prodeploy_sdn.pipeline.gate import DeploymentBusyError, DeploymentGateService


class FakeCollector:
    def __init__(self, timestamp: datetime) -> None:
        self.timestamp = timestamp

    def collect(self):
        return [
            PathSnapshot(
                path_id="upper",
                timestamp=self.timestamp,
                capacity_bps=20_000_000,
                throughput_bps=2_000_000,
                utilization=0.1,
            )
        ]


class FakeModel:
    is_ready = False


class FakeController:
    model = FakeModel()

    def update_history(self, snapshots):
        return None

    def plan(self, snapshots, intent, current_path):
        return DeploymentPlan(
            deployment_id=intent.deployment_id,
            path_id="upper",
            start_delay_seconds=10,
            rollout_parallelism=1,
            predicted_utilization=0.4,
            uncertainty=0.1,
            should_switch_path=False,
            reason="test plan",
        )


class FakeFlows:
    current_path = "upper"

    def switch_path(self, path_id):
        return True


class FakeLearning:
    def __init__(self) -> None:
        self.observations = []

    def observe(self, snapshots, intent, deployment_path_id):
        self.observations.append((intent.deployment_id, deployment_path_id))
        return 0


def intent() -> DeploymentIntent:
    return DeploymentIntent(
        deployment_id="release-1",
        artifact_bytes=100_000_000,
        replicas=2,
        parallelism=2,
        source_host="h1",
        target_hosts=("n1", "n2"),
    )


class GateTests(unittest.TestCase):
    def test_delayed_deployment_is_not_labeled_active_before_start(self) -> None:
        started = datetime(2026, 1, 1, tzinfo=timezone.utc)
        collector = FakeCollector(started)
        learning = FakeLearning()
        service = DeploymentGateService(
            collector,
            FakeController(),
            FakeFlows(),
            learning,
            clock=lambda: started,
        )

        service.plan(intent())
        collector.timestamp = started + timedelta(seconds=5)
        service.telemetry_tick()
        collector.timestamp = started + timedelta(seconds=10)
        service.telemetry_tick()

        self.assertEqual(learning.observations[0], ("idle", None))
        self.assertEqual(learning.observations[1], ("release-1", "upper"))

    def test_second_active_deployment_is_rejected(self) -> None:
        service = DeploymentGateService(
            FakeCollector(datetime(2026, 1, 1, tzinfo=timezone.utc)),
            FakeController(),
            FakeFlows(),
            FakeLearning(),
        )
        service.plan(intent())

        with self.assertRaises(DeploymentBusyError):
            service.plan(intent())


if __name__ == "__main__":
    unittest.main()
