from __future__ import annotations

import unittest

import numpy as np

from prodeploy_sdn.pipeline.learning import OnlineLearningCoordinator


class FakeBuilder:
    class Encoder:
        names = ("feature",)

    encoder = Encoder()
    target_names = ("target",)

    def __init__(self) -> None:
        self.value = 0

    def add(self, snapshots, intent, deployment_path_id=None):
        self.value += 1
        return [
            {
                "timestamp": str(self.value),
                "path_id": "upper",
                "feature": float(self.value),
                "target": float(self.value),
            }
        ]


class FakeModel:
    def __init__(self) -> None:
        self.is_ready = False
        self.learned_batches = []
        self.predicted_rows = 0

    def predict(self, features):
        self.predicted_rows += len(features)
        return np.zeros((len(features), 1))

    def learn_batch(self, features, targets, validation=None):
        self.learned_batches.append((features.copy(), validation))
        self.is_ready = True


class LearningTests(unittest.TestCase):
    def test_initial_rows_are_buffered_then_updates_remain_test_then_learn(self) -> None:
        model = FakeModel()
        coordinator = OnlineLearningCoordinator(
            model=model,
            dataset_builder=FakeBuilder(),
            initial_batch_size=4,
            update_batch_size=2,
        )

        for _ in range(3):
            coordinator.observe([], None, None)
        self.assertFalse(model.is_ready)

        coordinator.observe([], None, None)
        self.assertTrue(model.is_ready)
        self.assertEqual(len(model.learned_batches[0][0]), 4)

        coordinator.observe([], None, None)
        coordinator.observe([], None, None)
        self.assertEqual(model.predicted_rows, 2)
        self.assertEqual(len(model.learned_batches), 2)


if __name__ == "__main__":
    unittest.main()
