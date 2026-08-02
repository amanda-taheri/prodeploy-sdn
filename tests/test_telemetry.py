from __future__ import annotations

import unittest

from prodeploy_sdn.config import PathSettings, TelemetryPort
from prodeploy_sdn.telemetry.collector import OnosTelemetryCollector
from prodeploy_sdn.telemetry.onos import OnosRequestError


class FakeOnosClient:
    def delta_port_statistics(self):
        return {
            "statistics": [
                {
                    "device": "s1",
                    "ports": [
                        {
                            "port": "2",
                            "bytesReceived": 1_000_000,
                            "bytesSent": 1_500_000,
                        }
                    ],
                }
            ]
        }

    def flows(self, device_id=None):
        return [
            {
                "id": "1",
                "selector": {"criteria": [{"type": "IN_PORT", "port": "2"}]},
                "treatment": {"instructions": []},
            },
            {
                "id": "2",
                "selector": {"criteria": []},
                "treatment": {"instructions": [{"type": "OUTPUT", "port": "2"}]},
            },
            {
                "id": "3",
                "selector": {"criteria": [{"type": "IN_PORT", "port": "9"}]},
                "treatment": {"instructions": []},
            },
        ]


class CumulativeFallbackClient:
    def __init__(self) -> None:
        self.bytes_received = 1_000
        self.delta_calls = 0

    def delta_port_statistics(self):
        self.delta_calls += 1
        raise OnosRequestError("delta codec failed")

    def port_statistics(self):
        return {
            "statistics": [
                {
                    "device": "s1",
                    "ports": [
                        {
                            "port": "2",
                            "bytesReceived": self.bytes_received,
                            "bytesSent": 0,
                            "durationSec": 10,
                        }
                    ],
                }
            ]
        }

    def flows(self, device_id=None):
        return []


class TelemetryTests(unittest.TestCase):
    def test_collector_normalizes_bytes_by_interval_and_capacity(self) -> None:
        path = PathSettings(
            path_id="upper",
            capacity_bps=20_000_000,
            telemetry_ports=(TelemetryPort("s1", 2),),
            flows=(),
        )
        collector = OnosTelemetryCollector(
            FakeOnosClient(),
            (path,),
            sample_interval_seconds=5.0,
        )
        result = collector.collect()[0]

        self.assertEqual(result.throughput_bps, 4_000_000)
        self.assertEqual(result.utilization, 0.2)
        self.assertEqual(result.active_flows, 2)

    def test_collector_falls_back_to_cumulative_port_deltas(self) -> None:
        path = PathSettings(
            path_id="upper",
            capacity_bps=20_000_000,
            telemetry_ports=(TelemetryPort("s1", 2),),
            flows=(),
        )
        client = CumulativeFallbackClient()
        collector = OnosTelemetryCollector(client, (path,), sample_interval_seconds=5.0)

        first = collector.collect()[0]
        client.bytes_received += 1_250_000
        second = collector.collect()[0]

        self.assertEqual(first.throughput_bps, 0.0)
        self.assertEqual(second.throughput_bps, 2_000_000.0)
        self.assertEqual(client.delta_calls, 1)


if __name__ == "__main__":
    unittest.main()
