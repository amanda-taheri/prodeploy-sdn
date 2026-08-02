from __future__ import annotations

import unittest
from dataclasses import replace
from datetime import datetime, timezone

import numpy as np

from prodeploy_sdn.controllers.predictive import PredictiveController
from prodeploy_sdn.controllers.reactive import ReactiveController
from prodeploy_sdn.data.features import FeatureEncoder
from prodeploy_sdn.domain import DeploymentIntent, PathSnapshot


def path(path_id: str, utilization: float) -> PathSnapshot:
    return PathSnapshot(
        path_id=path_id,
        timestamp=datetime.now(timezone.utc),
        capacity_bps=20_000_000,
        throughput_bps=20_000_000 * utilization,
        utilization=utilization,
    )


class ControllerTests(unittest.TestCase):
    def test_reactive_controller_respects_cooldown(self) -> None:
        clock_value = [0.0]
        controller = ReactiveController(
            switch_margin=0.05,
            cooldown_seconds=10,
            clock=lambda: clock_value[0],
        )
        initial = controller.choose([path("upper", 0.2), path("lower", 0.5)])
        self.assertEqual(initial.path_id, "upper")

        clock_value[0] = 2.0
        held = controller.choose([path("upper", 0.9), path("lower", 0.2)])
        self.assertFalse(held.should_switch)
        self.assertEqual(held.path_id, "upper")

        clock_value[0] = 12.0
        switched = controller.choose([path("upper", 0.9), path("lower", 0.2)])
        self.assertTrue(switched.should_switch)
        self.assertEqual(switched.path_id, "lower")

    def test_predictive_controller_uses_cold_start_capacity_estimate(self) -> None:
        class ColdModel:
            output_size = 3
            is_ready = False

        controller = PredictiveController(
            model=ColdModel(),
            encoder=FeatureEncoder((0, 1)),
            horizon_steps=(1, 2, 3),
            sample_interval_seconds=5,
            max_defer_seconds=15,
        )
        intent = DeploymentIntent(
            deployment_id="d-2",
            artifact_bytes=2_000_000,
            replicas=2,
            parallelism=2,
            source_host="h1",
            target_hosts=("n1", "n2"),
        )
        plan = controller.plan(
            [path("upper", 0.65), path("lower", 0.15)],
            intent,
            current_path="upper",
        )

        self.assertEqual(plan.path_id, "lower")
        self.assertTrue(plan.should_switch_path)
        self.assertLess(plan.predicted_utilization, 1.0)

    def test_predictive_ablation_disables_delay_and_parallelism_changes(self) -> None:
        class ColdModel:
            output_size = 3
            is_ready = False

        controller = PredictiveController(
            model=ColdModel(),
            encoder=FeatureEncoder((0, 1)),
            horizon_steps=(1, 2, 3),
            sample_interval_seconds=5,
            max_defer_seconds=15,
        )
        deployment = DeploymentIntent(
            deployment_id="d-3",
            artifact_bytes=20_000_000,
            replicas=4,
            parallelism=4,
            source_host="h1",
            target_hosts=("n1", "n2", "n3", "n4"),
        )

        plan = controller.plan(
            [path("upper", 0.5), path("lower", 0.2)],
            deployment,
            current_path="upper",
            allow_delay=False,
            allow_parallelism_reduction=False,
        )

        self.assertEqual(plan.start_delay_seconds, 0)
        self.assertEqual(plan.rollout_parallelism, deployment.parallelism)

    def test_deadline_pressure_prevents_unsafe_deferral(self) -> None:
        encoder = FeatureEncoder((0, 1))
        parallelism_index = encoder.names.index("parallelism")

        class ReadyModel:
            output_size = 3
            is_ready = True

            def predict(self, features, return_std=False):
                parallelism = features[:, parallelism_index]
                background = np.asarray([0.65, 0.40, 0.25])
                prediction = background + parallelism[:, None]
                uncertainty = np.zeros_like(prediction)
                return prediction, uncertainty

        controller = PredictiveController(
            model=ReadyModel(),
            encoder=encoder,
            horizon_steps=(1, 2, 3),
            sample_interval_seconds=5,
            max_defer_seconds=15,
            deadline_penalty_weight=1.0,
        )
        flexible = DeploymentIntent(
            deployment_id="d-4",
            artifact_bytes=20 * 1024 * 1024,
            replicas=4,
            parallelism=4,
            source_host="h1",
            target_hosts=("n1", "n2", "n3", "n4"),
            deadline_seconds=600,
        )
        tight = replace(flexible, deployment_id="d-5", deadline_seconds=20)

        flexible_plan = controller.plan(
            [path("upper", 0.65)],
            flexible,
            current_path="upper",
            allow_parallelism_reduction=False,
        )
        tight_plan = controller.plan(
            [path("upper", 0.65)],
            tight,
            current_path="upper",
            allow_parallelism_reduction=False,
        )

        self.assertGreater(flexible_plan.start_delay_seconds, 0)
        self.assertEqual(tight_plan.start_delay_seconds, 0)


if __name__ == "__main__":
    unittest.main()
