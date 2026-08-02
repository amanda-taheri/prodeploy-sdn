from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Sequence

import numpy as np


def persistence_prediction(
    features: np.ndarray,
    output_size: int,
    utilization_index: int = 0,
    utilization_scale: float = 2.0,
) -> np.ndarray:
    """Repeat the current utilization at every forecast horizon."""
    values = np.asarray(features, dtype=float)
    if values.ndim != 2:
        raise ValueError("features must be a two-dimensional array")
    if output_size < 1:
        raise ValueError("output_size must be positive")
    if not 0 <= utilization_index < values.shape[1]:
        raise ValueError("utilization_index is outside the feature matrix")
    current = values[:, utilization_index] * utilization_scale
    return np.repeat(current[:, None], output_size, axis=1)


def moving_average_prediction(
    features: np.ndarray,
    utilization_indexes: Sequence[int],
    output_size: int,
    utilization_scale: float = 2.0,
) -> np.ndarray:
    """Use the mean of the configured utilization lags at every horizon."""
    values = np.asarray(features, dtype=float)
    indexes = tuple(int(index) for index in utilization_indexes)
    if values.ndim != 2:
        raise ValueError("features must be a two-dimensional array")
    if not indexes:
        raise ValueError("at least one utilization index is required")
    if output_size < 1:
        raise ValueError("output_size must be positive")
    if min(indexes) < 0 or max(indexes) >= values.shape[1]:
        raise ValueError("a utilization index is outside the feature matrix")
    average = np.mean(values[:, indexes], axis=1) * utilization_scale
    return np.repeat(average[:, None], output_size, axis=1)


@dataclass
class OnlineRidgeRegressor:
    """Multi-output ridge regression with expanding sufficient statistics."""

    input_size: int
    output_size: int
    ridge: float = 1e-3

    def __post_init__(self) -> None:
        if self.input_size < 1 or self.output_size < 1:
            raise ValueError("model dimensions must be positive")
        if self.ridge < 0:
            raise ValueError("ridge must be non-negative")
        size = self.input_size + 1
        self._xtx = np.zeros((size, size), dtype=float)
        self._xty = np.zeros((size, self.output_size), dtype=float)
        self._beta: np.ndarray | None = None
        self.rows_seen = 0

    @property
    def is_ready(self) -> bool:
        return self._beta is not None

    def clone(self) -> "OnlineRidgeRegressor":
        return copy.deepcopy(self)

    def fit(self, features: np.ndarray, targets: np.ndarray) -> None:
        self._xtx.fill(0.0)
        self._xty.fill(0.0)
        self._beta = None
        self.rows_seen = 0
        self.partial_fit(features, targets)

    def partial_fit(self, features: np.ndarray, targets: np.ndarray) -> None:
        values, labels = self._prepare(features, targets)
        augmented = np.column_stack([values, np.ones(len(values), dtype=float)])
        self._xtx += augmented.T @ augmented
        self._xty += augmented.T @ labels
        self.rows_seen += len(values)

        # The intercept is not regularized.
        penalty = np.eye(self.input_size + 1, dtype=float) * self.ridge
        penalty[-1, -1] = 0.0
        system = self._xtx + penalty
        try:
            self._beta = np.linalg.solve(system, self._xty)
        except np.linalg.LinAlgError:
            self._beta = np.linalg.pinv(system) @ self._xty

    def predict(self, features: np.ndarray) -> np.ndarray:
        values = np.asarray(features, dtype=float)
        if values.ndim != 2 or values.shape[1] != self.input_size:
            raise ValueError(f"Expected X with shape (n, {self.input_size})")
        if self._beta is None:
            raise RuntimeError("The model has not been fitted")
        augmented = np.column_stack([values, np.ones(len(values), dtype=float)])
        return augmented @ self._beta

    def _prepare(
        self,
        features: np.ndarray,
        targets: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        values = np.asarray(features, dtype=float)
        labels = np.asarray(targets, dtype=float)
        if values.ndim != 2 or values.shape[1] != self.input_size:
            raise ValueError(f"Expected X with shape (n, {self.input_size})")
        if labels.ndim == 1:
            labels = labels.reshape(-1, 1)
        if labels.ndim != 2 or labels.shape[1] != self.output_size:
            raise ValueError(f"Expected y with shape (n, {self.output_size})")
        if len(values) != len(labels) or len(values) == 0:
            raise ValueError("features and targets must contain the same non-zero row count")
        if not np.isfinite(values).all() or not np.isfinite(labels).all():
            raise ValueError("training data contains non-finite values")
        return values, labels
