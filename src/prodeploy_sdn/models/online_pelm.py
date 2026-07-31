from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass
class KnowledgeEntry:
    beta: np.ndarray
    reliability: float | None
    created_step: int


class OnlineParallelELMRegressor:
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 48,
        output_size: int = 3,
        workers: int = 2,
        knowledge_base_size: int = 20,
        ridge: float = 1e-3,
        recency_decay: float = 0.96,
        under_prediction_weight: float = 2.5,
        activation: str = "sigmoid",
        random_state: int = 42,
    ) -> None:
        if input_size < 1 or hidden_size < 1 or output_size < 1:
            raise ValueError("Model dimensions must be positive")
        if workers < 1:
            raise ValueError("workers must be positive")
        if knowledge_base_size < 1:
            raise ValueError("knowledge_base_size must be positive")
        if not 0 < recency_decay <= 1:
            raise ValueError("recency_decay must be in (0, 1]")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.workers = workers
        self.knowledge_base_size = knowledge_base_size
        self.ridge = ridge
        self.recency_decay = recency_decay
        self.under_prediction_weight = under_prediction_weight
        self.activation = activation
        self.random_state = random_state

        self.input_weights: np.ndarray | None = None
        self.biases: np.ndarray | None = None
        self.entries: list[KnowledgeEntry] = []
        self.global_beta: np.ndarray | None = None
        self.step = 0

    @property
    def is_ready(self) -> bool:
        return self.global_beta is not None

    def _initialize_hidden_layer(self, x: np.ndarray) -> None:
        augmented = np.column_stack([x, np.ones(len(x))])
        _, _, vh = np.linalg.svd(augmented, full_matrices=False)
        directions = vh.T
        repeats = int(np.ceil(self.hidden_size / directions.shape[1]))
        parameters = np.tile(directions, (1, repeats))[:, : self.hidden_size]

        # Repeated SVD directions receive a small deterministic offset.
        if repeats > 1:
            rng = np.random.default_rng(self.random_state)
            parameters = parameters + rng.normal(0.0, 0.01, size=parameters.shape)

        self.input_weights = parameters[:-1]
        self.biases = parameters[-1]

    def _activate(self, values: np.ndarray) -> np.ndarray:
        if self.activation == "sigmoid":
            values = np.clip(values, -60.0, 60.0)
            return 1.0 / (1.0 + np.exp(-values))
        if self.activation == "relu":
            return np.maximum(0.0, values)
        if self.activation == "tanh":
            return np.tanh(values)
        if self.activation == "linear":
            return values
        raise ValueError(f"Unsupported activation: {self.activation}")

    def _hidden_output(self, x: np.ndarray) -> np.ndarray:
        if self.input_weights is None or self.biases is None:
            raise RuntimeError("The hidden layer has not been initialized")
        return self._activate(x @ self.input_weights + self.biases)

    def _prepare_batch(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        features = np.asarray(x, dtype=float)
        targets = np.asarray(y, dtype=float)
        if features.ndim != 2 or features.shape[1] != self.input_size:
            raise ValueError(f"Expected X with shape (n, {self.input_size})")
        if targets.ndim == 1:
            targets = targets.reshape(-1, 1)
        if targets.ndim != 2 or targets.shape[1] != self.output_size:
            raise ValueError(f"Expected y with shape (n, {self.output_size})")
        if len(features) != len(targets):
            raise ValueError("X and y must contain the same number of rows")
        if len(features) == 0:
            raise ValueError("Empty batches are not supported")
        if not np.isfinite(features).all() or not np.isfinite(targets).all():
            raise ValueError("Training data contains non-finite values")
        return features, targets

    def _solve_beta(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        hidden = self._hidden_output(x)
        identity = np.eye(hidden.shape[1])

        # The first pass estimates which rows would be under-predicted.
        base_beta = np.linalg.solve(
            hidden.T @ hidden + self.ridge * identity,
            hidden.T @ y,
        )
        residual = y - hidden @ base_beta
        row_weights = np.where(
            np.max(residual, axis=1) > 0.0,
            self.under_prediction_weight,
            1.0,
        )

        weighted_hidden = hidden * row_weights[:, None]
        return np.linalg.solve(
            hidden.T @ weighted_hidden + self.ridge * identity,
            hidden.T @ (y * row_weights[:, None]),
        )

    def _candidate_reliability(
        self,
        beta: np.ndarray,
        validation: tuple[np.ndarray, np.ndarray] | None,
    ) -> float | None:
        if validation is None:
            return None
        x_validation, y_validation = self._prepare_batch(*validation)
        prediction = self._hidden_output(x_validation) @ beta
        error = y_validation - prediction
        weights = np.where(error > 0.0, self.under_prediction_weight, 1.0)
        asymmetric_mae = float(np.mean(np.abs(error) * weights))
        return 1.0 / (1.0 + asymmetric_mae)

    def learn_batches(
        self,
        x_batches: Sequence[np.ndarray],
        y_batches: Sequence[np.ndarray],
        validation: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        if len(x_batches) != len(y_batches):
            raise ValueError("x_batches and y_batches must have the same length")
        if not x_batches:
            return

        prepared = [self._prepare_batch(x, y) for x, y in zip(x_batches, y_batches, strict=True)]
        if self.input_weights is None:
            self._initialize_hidden_layer(prepared[0][0])

        worker_count = min(self.workers, len(prepared))
        if worker_count == 1:
            betas = [self._solve_beta(x, y) for x, y in prepared]
        else:
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                betas = list(executor.map(lambda batch: self._solve_beta(*batch), prepared))

        for beta in betas:
            reliability = self._candidate_reliability(beta, validation)
            self._add_entry(beta, reliability)

    def learn_batch(
        self,
        x: np.ndarray,
        y: np.ndarray,
        validation: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        self.learn_batches([x], [y], validation=validation)

    def _entry_weight(self, entry: KnowledgeEntry) -> float:
        age = max(0, self.step - entry.created_step)
        reliability = entry.reliability if entry.reliability is not None else 1.0
        return max(1e-9, reliability * (self.recency_decay**age))

    def _add_entry(self, beta: np.ndarray, reliability: float | None) -> None:
        self.step += 1
        self.entries.append(KnowledgeEntry(beta=beta, reliability=reliability, created_step=self.step))
        if len(self.entries) > self.knowledge_base_size:
            removal_index = int(np.argmin([self._entry_weight(entry) for entry in self.entries]))
            self.entries.pop(removal_index)
        self._refresh_global_beta()

    def _refresh_global_beta(self) -> None:
        weights = np.asarray([self._entry_weight(entry) for entry in self.entries], dtype=float)
        betas = np.stack([entry.beta for entry in self.entries])
        self.global_beta = np.average(betas, axis=0, weights=weights)

    def predict(self, x: np.ndarray, return_std: bool = False):
        features = np.asarray(x, dtype=float)
        if features.ndim != 2 or features.shape[1] != self.input_size:
            raise ValueError(f"Expected X with shape (n, {self.input_size})")
        if self.global_beta is None:
            raise RuntimeError("The model has not learned an initial batch")

        hidden = self._hidden_output(features)
        prediction = hidden @ self.global_beta
        if not return_std:
            return prediction

        member_predictions = np.stack([hidden @ entry.beta for entry in self.entries])
        uncertainty = np.std(member_predictions, axis=0)
        return prediction, uncertainty

    def save(self, path: str | Path) -> None:
        if self.input_weights is None or self.biases is None or not self.entries:
            raise RuntimeError("Cannot save an untrained model")

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            destination,
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            output_size=self.output_size,
            workers=self.workers,
            knowledge_base_size=self.knowledge_base_size,
            ridge=self.ridge,
            recency_decay=self.recency_decay,
            under_prediction_weight=self.under_prediction_weight,
            activation=self.activation,
            random_state=self.random_state,
            input_weights=self.input_weights,
            biases=self.biases,
            betas=np.stack([entry.beta for entry in self.entries]),
            reliabilities=np.asarray(
                [np.nan if entry.reliability is None else entry.reliability for entry in self.entries]
            ),
            created_steps=np.asarray([entry.created_step for entry in self.entries]),
            step=self.step,
        )

    @classmethod
    def load(cls, path: str | Path) -> "OnlineParallelELMRegressor":
        stored = np.load(Path(path), allow_pickle=False)
        model = cls(
            input_size=int(stored["input_size"]),
            hidden_size=int(stored["hidden_size"]),
            output_size=int(stored["output_size"]),
            workers=int(stored["workers"]),
            knowledge_base_size=int(stored["knowledge_base_size"]),
            ridge=float(stored["ridge"]),
            recency_decay=float(stored["recency_decay"]),
            under_prediction_weight=float(stored["under_prediction_weight"]),
            activation=str(stored["activation"]),
            random_state=int(stored["random_state"]),
        )
        model.input_weights = stored["input_weights"]
        model.biases = stored["biases"]
        model.step = int(stored["step"])

        reliabilities = stored["reliabilities"]
        model.entries = [
            KnowledgeEntry(
                beta=beta,
                reliability=None if np.isnan(reliability) else float(reliability),
                created_step=int(created_step),
            )
            for beta, reliability, created_step in zip(
                stored["betas"], reliabilities, stored["created_steps"], strict=True
            )
        ]
        model._refresh_global_beta()
        return model

