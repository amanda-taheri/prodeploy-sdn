from __future__ import annotations

import unittest

from prodeploy_sdn.config import PathSettings, TelemetryPort
from prodeploy_sdn.telemetry.collector import OnosTelemetryCollector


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


if __name__ == "__main__":
    unittest.main()
