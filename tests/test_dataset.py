from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from prodeploy_sdn.data.dataset import StreamingDatasetBuilder
from prodeploy_sdn.data.features import FeatureEncoder
from prodeploy_sdn.domain import DeploymentIntent, PathSnapshot


def snapshot(path_id: str, step: int, utilization: float) -> PathSnapshot:
    return PathSnapshot(
        path_id=path_id,
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=5 * step),
        capacity_bps=20_000_000,
        throughput_bps=20_000_000 * utilization,
        utilization=utilization,
        rtt_ms=10,
        loss_percent=0,
        active_flows=3,
    )


class DatasetTests(unittest.TestCase):
    def test_dataset_assigns_deployment_intent_only_to_selected_path(self) -> None:
        encoder = FeatureEncoder((0, 1))
        builder = StreamingDatasetBuilder(encoder, horizon_steps=(1,), history_size=8)
        intent = DeploymentIntent(
            deployment_id="d-1",
            artifact_bytes=100 * 1024 * 1024,
            replicas=4,
            parallelism=2,
            source_host="h1",
            target_hosts=("n1", "n2", "n3", "n4"),
            rollout="rolling",
        )

        rows = []
        for step in range(5):
            rows.extend(
                builder.add(
                    [snapshot("upper", step, 0.4), snapshot("lower", step, 0.2)],
                    intent,
                    deployment_path_id="upper",
                )
            )

        upper = next(row for row in rows if row["path_id"] == "upper")
        lower = next(row for row in rows if row["path_id"] == "lower")
        self.assertGreater(float(upper["artifact_size"]), 0)
        self.assertEqual(float(lower["artifact_size"]), 0)
        self.assertIn("utilization_h1", upper)


if __name__ == "__main__":
    unittest.main()
