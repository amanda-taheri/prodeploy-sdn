from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from prodeploy_sdn.models.online_pelm import OnlineParallelELMRegressor


@dataclass(frozen=True)
class RegressionMetrics:
    mae: float
    rmse: float
    smape: float
    under_prediction_rate: float


@dataclass(frozen=True)
class PrequentialResult:
    metrics: RegressionMetrics
    predictions: np.ndarray
    targets: np.ndarray


def regression_metrics(targets: np.ndarray, predictions: np.ndarray) -> RegressionMetrics:
    targets = np.asarray(targets, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    error = targets - predictions
    denominator = np.abs(targets) + np.abs(predictions) + 1e-9
    return RegressionMetrics(
        mae=float(np.mean(np.abs(error))),
        rmse=float(np.sqrt(np.mean(error**2))),
        smape=float(np.mean(2.0 * np.abs(error) / denominator)),
        under_prediction_rate=float(np.mean(predictions < targets)),
    )


def blocked_train_test(
    model: OnlineParallelELMRegressor,
    x: np.ndarray,
    y: np.ndarray,
    train_fraction: float = 0.7,
    batch_size: int = 32,
    groups: np.ndarray | None = None,
) -> PrequentialResult:
    if not 0.1 <= train_fraction <= 0.9:
        raise ValueError("train_fraction must be between 0.1 and 0.9")
    if groups is not None and len(groups) != len(x):
        raise ValueError("groups must contain one value per row")
    split = max(batch_size, int(len(x) * train_fraction))
    split = _complete_group_end(groups, split, len(x))
    if split >= len(x):
        raise ValueError("The dataset is too small for a blocked test")

    previous_batch: tuple[np.ndarray, np.ndarray] | None = None
    start = 0
    while start < split:
        end = _complete_group_end(groups, min(split, start + batch_size), split)
        current = (x[start:end], y[start:end])
        model.learn_batch(*current, validation=previous_batch)
        previous_batch = current
        start = end

    predictions = model.predict(x[split:])
    targets = y[split:]
    return PrequentialResult(
        metrics=regression_metrics(targets, predictions),
        predictions=predictions,
        targets=targets,
    )


def prequential_test_then_learn(
    model: OnlineParallelELMRegressor,
    x: np.ndarray,
    y: np.ndarray,
    warmup_rows: int = 64,
    batch_size: int = 16,
    validation_batches: int = 2,
    groups: np.ndarray | None = None,
) -> PrequentialResult:
    if warmup_rows < batch_size:
        raise ValueError("warmup_rows must be at least one batch")
    if groups is not None and len(groups) != len(x):
        raise ValueError("groups must contain one value per row")
    warmup_rows = _complete_group_end(groups, warmup_rows, len(x))
    if warmup_rows >= len(x):
        raise ValueError("warmup_rows must leave data for evaluation")

    validation_window: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=validation_batches)
    start = 0
    while start < warmup_rows:
        end = _complete_group_end(groups, min(warmup_rows, start + batch_size), warmup_rows)
        current = (x[start:end], y[start:end])
        validation = validation_window[-1] if validation_window else None
        model.learn_batch(*current, validation=validation)
        validation_window.append(current)
        start = end

    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    start = warmup_rows
    while start < len(x):
        end = _complete_group_end(groups, min(len(x), start + batch_size), len(x))
        current_x = x[start:end]
        current_y = y[start:end]

        # Score the batch before any part of it reaches the model.
        predictions.append(model.predict(current_x))
        targets.append(current_y)

        validation = validation_window[-1] if validation_window else None
        model.learn_batch(current_x, current_y, validation=validation)
        validation_window.append((current_x, current_y))
        start = end

    prediction_array = np.vstack(predictions)
    target_array = np.vstack(targets)
    return PrequentialResult(
        metrics=regression_metrics(target_array, prediction_array),
        predictions=prediction_array,
        targets=target_array,
    )


def _complete_group_end(
    groups: np.ndarray | None,
    end: int,
    limit: int,
) -> int:
    if groups is None or end <= 0 or end >= limit:
        return end
    while end < limit and groups[end] == groups[end - 1]:
        end += 1
    return end
