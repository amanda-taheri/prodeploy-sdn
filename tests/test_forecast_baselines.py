from pathlib import Path

import numpy as np

from prodeploy_sdn.experiments.forecast_baselines import (
    complete_group_end,
    online_ridge_predictions,
)
from prodeploy_sdn.models.baselines import OnlineRidgeRegressor


def test_complete_group_end_keeps_timestamp_rows_together() -> None:
    groups = np.asarray(["a", "a", "b", "b", "c", "c"])

    assert complete_group_end(groups, 3, len(groups)) == 4
    assert complete_group_end(groups, 4, len(groups)) == 4


def test_online_predictions_use_test_then_learn_order() -> None:
    features = np.asarray([[0.0], [1.0], [2.0], [3.0]])
    targets = np.asarray([[0.0], [1.0], [4.0], [6.0]])
    groups = np.asarray(["a", "a", "b", "b"])
    model = OnlineRidgeRegressor(input_size=1, output_size=1, ridge=1e-6)
    model.fit(features[:2], targets[:2])

    prediction = online_ridge_predictions(
        model,
        features,
        targets,
        groups,
        start=2,
        batch_size=1,
    )

    # Both rows in group b are scored before either row updates the model.
    assert np.allclose(prediction[:, 0], [2.0, 3.0], atol=1e-5)
    assert model.rows_seen == 4
