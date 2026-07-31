from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any, Iterable

import numpy as np


_SIZE_PATTERN = re.compile(r"^\s*([0-9.]+)\s*([KMGT]?i?B)\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class IperfMetrics:
    completed: bool
    duration_seconds: float
    bytes_sent: int
    bytes_received: int
    throughput_bps: float
    retransmissions: int
    mean_rtt_ms: float
    error: str = ""

    def to_dict(self) -> dict[str, int | float | bool | str]:
        return asdict(self)


def parse_iperf_result(payload: dict[str, Any]) -> IperfMetrics:
    error = str(payload.get("error", ""))
    end = payload.get("end", {})
    sent = end.get("sum_sent", {})
    received = end.get("sum_received", {})
    streams = end.get("streams", [])

    mean_rtt_values: list[float] = []
    for stream in streams:
        sender = stream.get("sender", {})
        if sender.get("mean_rtt") is not None:
            mean_rtt_values.append(float(sender["mean_rtt"]) / 1000.0)

    duration = float(received.get("seconds", sent.get("seconds", 0.0)) or 0.0)
    bytes_sent = int(sent.get("bytes", 0) or 0)
    bytes_received = int(received.get("bytes", 0) or 0)
    throughput = float(received.get("bits_per_second", 0.0) or 0.0)
    retransmissions = int(sent.get("retransmits", 0) or 0)
    completed = not error and duration > 0.0 and bytes_received > 0
    return IperfMetrics(
        completed=completed,
        duration_seconds=duration,
        bytes_sent=bytes_sent,
        bytes_received=bytes_received,
        throughput_bps=throughput,
        retransmissions=retransmissions,
        mean_rtt_ms=float(np.mean(mean_rtt_values)) if mean_rtt_values else 0.0,
        error=error,
    )


def telemetry_summary(
    rows: Iterable[dict[str, Any]],
    safe_utilization: float,
    interval_seconds: float,
) -> dict[str, float | int]:
    records = list(rows)
    if not records:
        return {
            "telemetry_samples": 0,
            "mean_peak_utilization": 0.0,
            "p95_peak_utilization": 0.0,
            "overload_rate": 0.0,
            "overload_time_seconds": 0.0,
        }

    by_sample: dict[int, list[float]] = {}
    for row in records:
        by_sample.setdefault(int(row["sample_index"]), []).append(float(row["utilization"]))
    peaks = np.asarray([max(values) for values in by_sample.values()], dtype=float)
    overloaded = peaks > safe_utilization
    return {
        "telemetry_samples": int(len(peaks)),
        "mean_peak_utilization": float(np.mean(peaks)),
        "p95_peak_utilization": float(np.percentile(peaks, 95)),
        "overload_rate": float(np.mean(overloaded)),
        "overload_time_seconds": float(np.sum(overloaded) * interval_seconds),
    }


def memory_size_mib(value: str) -> float:
    match = _SIZE_PATTERN.match(value)
    if not match:
        raise ValueError(f"Unknown memory size: {value}")
    amount = float(match.group(1))
    unit = match.group(2).lower()
    factors = {
        "b": 1.0 / (1024.0**2),
        "kb": 1.0 / 1024.0,
        "kib": 1.0 / 1024.0,
        "mb": 1.0,
        "mib": 1.0,
        "gb": 1024.0,
        "gib": 1024.0,
        "tb": 1024.0**2,
        "tib": 1024.0**2,
    }
    return amount * factors[unit]
