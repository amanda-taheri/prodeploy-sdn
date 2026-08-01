from datetime import datetime, timezone

from prodeploy_sdn.experiments.reactive_sensitivity import replay_switches


def telemetry_row(sample: int, phase: str, path_id: str, utilization: float) -> dict[str, str]:
    return {
        "sample_index": str(sample),
        "phase": phase,
        "timestamp": datetime(2026, 1, 1, tzinfo=timezone.utc).isoformat(),
        "path_id": path_id,
        "throughput_bps": str(utilization * 20_000_000),
        "utilization": str(utilization),
        "rtt_ms": "1.0",
        "loss_percent": "0.0",
        "active_flows": "1",
    }


def test_replay_respects_margin_and_cooldown() -> None:
    rows = [
        telemetry_row(0, "warmup", "upper", 0.2),
        telemetry_row(0, "warmup", "lower", 0.4),
        telemetry_row(1, "transfer", "upper", 0.7),
        telemetry_row(1, "transfer", "lower", 0.2),
        telemetry_row(2, "transfer", "upper", 0.7),
        telemetry_row(2, "transfer", "lower", 0.2),
    ]

    blocked = replay_switches(rows, 20_000_000, 0.8, 0.08, 15.0, 5.0)
    permitted = replay_switches(rows, 20_000_000, 0.8, 0.08, 10.0, 5.0)

    assert blocked == 0
    assert permitted == 1
