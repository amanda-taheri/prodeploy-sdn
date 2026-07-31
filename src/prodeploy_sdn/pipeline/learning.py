from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np

from prodeploy_sdn.data.dataset import CsvDatasetWriter, StreamingDatasetBuilder
from prodeploy_sdn.domain import DeploymentIntent, PathSnapshot
from prodeploy_sdn.models.online_pelm import OnlineParallelELMRegressor


class OnlineLearningCoordinator:
    def __init__(
        self,
        model: OnlineParallelELMRegressor,
        dataset_builder: StreamingDatasetBuilder,
        dataset_writer: CsvDatasetWriter | None = None,
        evaluation_log: str | Path | None = None,
        validation_batches: int = 3,
        initial_batch_size: int = 32,
        update_batch_size: int = 16,
    ) -> None:
        if initial_batch_size < 2 or update_batch_size < 1:
            raise ValueError("Learning batch sizes must be positive")
        self.model = model
        self.dataset_builder = dataset_builder
        self.dataset_writer = dataset_writer
        self.evaluation_log = Path(evaluation_log) if evaluation_log else None
        self.validation_window: deque[tuple[np.ndarray, np.ndarray]] = deque(
            maxlen=validation_batches
        )
        self.initial_batch_size = initial_batch_size
        self.update_batch_size = update_batch_size
        self.pending_features: list[np.ndarray] = []
        self.pending_targets: list[np.ndarray] = []

    def observe(
        self,
        snapshots: list[PathSnapshot],
        intent: DeploymentIntent,
        deployment_path_id: str | None,
    ) -> int:
        rows = self.dataset_builder.add(
            snapshots,
            intent,
            deployment_path_id=deployment_path_id,
        )
        if not rows:
            return 0
        if self.dataset_writer:
            self.dataset_writer.append(rows)

        feature_names = self.dataset_builder.encoder.names
        target_names = self.dataset_builder.target_names
        x = np.asarray([[float(row[name]) for name in feature_names] for row in rows])
        y = np.asarray([[float(row[name]) for name in target_names] for row in rows])

        # Current rows are scored before they are used for an update.
        if self.model.is_ready:
            prediction = self.model.predict(x)
            self._log_evaluation(rows, y, prediction)

        self.pending_features.append(x)
        self.pending_targets.append(y)
        self._train_ready_batches()
        return len(rows)

    def _train_ready_batches(self) -> None:
        while self.pending_features:
            required = self.update_batch_size if self.model.is_ready else self.initial_batch_size
            row_count = sum(len(batch) for batch in self.pending_features)
            if row_count < required:
                return

            features = np.vstack(self.pending_features)
            targets = np.vstack(self.pending_targets)
            current = (features[:required], targets[:required])
            remaining_x = features[required:]
            remaining_y = targets[required:]
            self.pending_features = [remaining_x] if len(remaining_x) else []
            self.pending_targets = [remaining_y] if len(remaining_y) else []

            # Reliability is measured on a batch observed before the current update.
            validation = self.validation_window[-1] if self.validation_window else None
            self.model.learn_batch(*current, validation=validation)
            self.validation_window.append(current)

    def _log_evaluation(
        self,
        rows: list[dict[str, float | str]],
        targets: np.ndarray,
        predictions: np.ndarray,
    ) -> None:
        if self.evaluation_log is None:
            return
        self.evaluation_log.parent.mkdir(parents=True, exist_ok=True)
        with self.evaluation_log.open("a", encoding="utf-8") as stream:
            for row, target, prediction in zip(rows, targets, predictions, strict=True):
                record = {
                    "timestamp": row["timestamp"],
                    "path_id": row["path_id"],
                    "target": target.tolist(),
                    "prediction": prediction.tolist(),
                }
                stream.write(json.dumps(record, separators=(",", ":")) + "\n")
