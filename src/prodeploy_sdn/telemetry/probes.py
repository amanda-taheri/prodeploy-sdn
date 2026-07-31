from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProbeResult:
    rtt_ms: float = 0.0
    loss_percent: float = 0.0


class ProbeFileStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def read(self) -> dict[str, ProbeResult]:
        if not self.path.exists():
            return {}
        try:
            with self.path.open("r", encoding="utf-8") as stream:
                data = json.load(stream)
        except (OSError, json.JSONDecodeError):
            return {}

        results: dict[str, ProbeResult] = {}
        for path_id, item in data.items():
            results[str(path_id)] = ProbeResult(
                rtt_ms=float(item.get("rtt_ms", 0.0)),
                loss_percent=float(item.get("loss_percent", 0.0)),
            )
        return results

