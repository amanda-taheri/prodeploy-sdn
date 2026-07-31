from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from prodeploy_sdn.data.evaluation import prequential_test_then_learn
from prodeploy_sdn.models.online_pelm import OnlineParallelELMRegressor


def make_series(rows: int = 240) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(12)
    x = rng.normal(size=(rows, 6))
    y = np.column_stack(
        [
            0.4 * x[:, 0] + 0.2 * x[:, 1],
            0.3 * x[:, 0] + 0.3 * x[:, 2],
            0.2 * x[:, 0] + 0.4 * x[:, 3],
        ]
    )
    return x, y


class ModelTests(unittest.TestCase):
    def test_multi_output_model_learns_and_reports_uncertainty(self) -> None:
        x, y = make_series()
        model = OnlineParallelELMRegressor(
            input_size=6,
            hidden_size=18,
            output_size=3,
            workers=2,
            knowledge_base_size=8,
        )
        model.learn_batches(
            [x[:60], x[60:120]],
            [y[:60], y[60:120]],
            validation=(x[120:150], y[120:150]),
        )

        prediction, uncertainty = model.predict(x[150:160], return_std=True)
        self.assertEqual(prediction.shape, (10, 3))
        self.assertEqual(uncertainty.shape, (10, 3))
        self.assertTrue(np.isfinite(prediction).all())
        self.assertTrue(np.all(uncertainty >= 0))
        self.assertTrue(all(entry.reliability is not None for entry in model.entries))

    def test_model_round_trip(self) -> None:
        x, y = make_series()
        model = OnlineParallelELMRegressor(input_size=6, hidden_size=14, output_size=3)
        model.learn_batch(x[:100], y[:100])
        expected = model.predict(x[100:110])

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            model.save(path)
            loaded = OnlineParallelELMRegressor.load(path)
            np.testing.assert_allclose(loaded.predict(x[100:110]), expected)

    def test_prequential_evaluation_runs_in_test_then_learn_order(self) -> None:
        events: list[str] = []

        class SpyModel:
            def learn_batch(self, x, y, validation=None):
                events.append("learn")

            def predict(self, x):
                events.append("predict")
                return np.zeros((len(x), 3))

        x = np.ones((32, 4))
        y = np.ones((32, 3))
        prequential_test_then_learn(
            SpyModel(),
            x,
            y,
            warmup_rows=16,
            batch_size=8,
        )

        self.assertEqual(events[:2], ["learn", "learn"])
        self.assertEqual(events[2:], ["predict", "learn", "predict", "learn"])

    def test_prequential_batches_do_not_split_a_timestamp_group(self) -> None:
        learned_sizes = []

        class SpyModel:
            def learn_batch(self, x, y, validation=None):
                learned_sizes.append(len(x))

            def predict(self, x):
                return np.zeros((len(x), 3))

        x = np.ones((12, 4))
        y = np.ones((12, 3))
        groups = np.repeat(["t1", "t2", "t3", "t4"], 3)
        prequential_test_then_learn(
            SpyModel(),
            x,
            y,
            warmup_rows=4,
            batch_size=4,
            groups=groups,
        )

        self.assertEqual(learned_sizes, [6, 6])


if __name__ == "__main__":
    unittest.main()
