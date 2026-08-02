from __future__ import annotations

import unittest

from prodeploy_sdn.experiments.live_metrics import (
    memory_size_mib,
    parse_iperf_result,
    telemetry_summary,
)


class LiveMetricTests(unittest.TestCase):
    def test_iperf_parser_reads_tcp_summary(self) -> None:
        result = parse_iperf_result(
            {
                "end": {
                    "sum_sent": {"bytes": 1200, "seconds": 2.0, "retransmits": 3},
                    "sum_received": {"bytes": 1100, "seconds": 2.1, "bits_per_second": 4190.0},
                    "streams": [{"sender": {"mean_rtt": 2500}}],
                }
            }
        )

        self.assertTrue(result.completed)
        self.assertEqual(result.retransmissions, 3)
        self.assertEqual(result.mean_rtt_ms, 2.5)

    def test_telemetry_summary_uses_one_peak_per_tick(self) -> None:
        rows = [
            {"sample_index": 0, "utilization": 0.5},
            {"sample_index": 0, "utilization": 0.9},
            {"sample_index": 1, "utilization": 0.7},
            {"sample_index": 1, "utilization": 0.6},
        ]

        result = telemetry_summary(rows, safe_utilization=0.8, interval_seconds=5.0)

        self.assertEqual(result["telemetry_samples"], 2)
        self.assertEqual(result["overload_rate"], 0.5)
        self.assertEqual(result["overload_time_seconds"], 5.0)

    def test_memory_size_parser_normalizes_docker_units(self) -> None:
        self.assertEqual(memory_size_mib("768MiB"), 768.0)
        self.assertEqual(memory_size_mib("1.5GiB"), 1536.0)


if __name__ == "__main__":
    unittest.main()
