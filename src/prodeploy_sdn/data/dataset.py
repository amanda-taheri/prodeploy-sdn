from __future__ import annotations

import csv
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from prodeploy_sdn.data.features import FeatureEncoder
from prodeploy_sdn.domain import DeploymentIntent, PathSnapshot


@dataclass(frozen=True)
class ObservedFrame:
    snapshot: PathSnapshot
    intent: DeploymentIntent


class StreamingDatasetBuilder:
    def __init__(
        self,
        encoder: FeatureEncoder,
        horizon_steps: tuple[int, ...] = (1, 2, 3),
        history_size: int = 64,
    ) -> None:
        if not horizon_steps or min(horizon_steps) < 1:
            raise ValueError("horizon_steps must contain positive integers")
        required = max(horizon_steps) + max(encoder.lag_steps) + 1
        if history_size < required:
            raise ValueError(f"history_size must be at least {required}")

        self.encoder = encoder
        self.horizon_steps = tuple(sorted(set(horizon_steps)))
        self.history = defaultdict(lambda: deque(maxlen=history_size))
        self.last_emitted_timestamp: dict[str, str] = {}

    @property
    def target_names(self) -> tuple[str, ...]:
        return tuple(f"utilization_h{step}" for step in self.horizon_steps)

    @property
    def columns(self) -> tuple[str, ...]:
        return ("timestamp", "path_id", *self.encoder.names, *self.target_names)

    def add(
        self,
        snapshots: Iterable[PathSnapshot],
        intent: DeploymentIntent,
        deployment_path_id: str | None = None,
    ) -> list[dict[str, float | str]]:
        rows: list[dict[str, float | str]] = []
        for snapshot in snapshots:
            # Only the selected route carries deployment intent features.
            path_intent = (
                intent
                if deployment_path_id == snapshot.path_id
                else DeploymentIntent.idle(timestamp=snapshot.timestamp)
            )
            frames = self.history[snapshot.path_id]
            frames.append(ObservedFrame(snapshot=snapshot, intent=path_intent))
            row = self._build_latest_complete_row(snapshot.path_id)
            if row is not None:
                rows.append(row)
        return rows

    def _build_latest_complete_row(self, path_id: str) -> dict[str, float | str] | None:
        frames = list(self.history[path_id])
        anchor_index = len(frames) - max(self.horizon_steps) - 1
        if anchor_index < max(self.encoder.lag_steps):
            return None

        anchor = frames[anchor_index]
        timestamp = anchor.snapshot.timestamp.isoformat()
        if self.last_emitted_timestamp.get(path_id) == timestamp:
            return None

        # The feature window stops at the anchor; later frames are labels only.
        path_history = [item.snapshot for item in frames[: anchor_index + 1]]
        features = self.encoder.encode(path_history, anchor.intent)
        row: dict[str, float | str] = {
            "timestamp": timestamp,
            "path_id": path_id,
        }
        row.update(dict(zip(self.encoder.names, features, strict=True)))
        for step, name in zip(self.horizon_steps, self.target_names, strict=True):
            row[name] = float(frames[anchor_index + step].snapshot.utilization)

        self.last_emitted_timestamp[path_id] = timestamp
        return row


class CsvDatasetWriter:
    def __init__(self, path: str | Path, columns: tuple[str, ...]) -> None:
        self.path = Path(path)
        self.columns = columns

    def append(self, rows: Iterable[dict[str, float | str]]) -> int:
        records = list(rows)
        if not records:
            return 0

        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self.path.exists() or self.path.stat().st_size == 0
        with self.path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.columns, lineterminator="\n")
            if write_header:
                writer.writeheader()
            writer.writerows(records)
        return len(records)
