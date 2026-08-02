import numpy as np

from prodeploy_sdn.models.baselines import (
    OnlineRidgeRegressor,
    moving_average_prediction,
    persistence_prediction,
)


def test_persistence_repeats_current_utilization() -> None:
    features = np.asarray([[0.25, 0.1], [0.5, 0.2]])

    prediction = persistence_prediction(features, output_size=3)

    assert np.allclose(prediction, [[0.5, 0.5, 0.5], [1.0, 1.0, 1.0]])


def test_moving_average_uses_selected_lags() -> None:
    features = np.asarray([[0.2, 0.4, 9.0], [0.1, 0.3, 8.0]])

    prediction = moving_average_prediction(features, (0, 1), output_size=2)

    assert np.allclose(prediction, [[0.6, 0.6], [0.4, 0.4]])


def test_online_ridge_fits_multi_output_linear_targets() -> None:
    features = np.asarray([[0.0], [1.0], [2.0], [3.0]])
    targets = np.column_stack([2.0 * features[:, 0] + 1.0, -features[:, 0] + 4.0])
    model = OnlineRidgeRegressor(input_size=1, output_size=2, ridge=1e-8)

    model.fit(features, targets)
    prediction = model.predict(np.asarray([[4.0]]))

    assert model.rows_seen == 4
    assert np.allclose(prediction, [[9.0, 0.0]], atol=1e-6)


def test_online_ridge_updates_after_scoring_new_rows() -> None:
    model = OnlineRidgeRegressor(input_size=1, output_size=1, ridge=1e-6)
    model.fit(np.asarray([[0.0], [1.0]]), np.asarray([[0.0], [1.0]]))
    before = float(model.predict(np.asarray([[2.0]]))[0, 0])

    model.partial_fit(np.asarray([[2.0]]), np.asarray([[4.0]]))
    after = float(model.predict(np.asarray([[2.0]]))[0, 0])

    assert after > before
    assert model.rows_seen == 3
