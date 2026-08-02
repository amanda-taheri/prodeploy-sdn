import csv
import tempfile
import unittest
from pathlib import Path

from prodeploy_sdn.experiments.live_analysis import (
    all_pairwise_comparisons,
    controller_action_metrics,
    resource_metrics,
)


class LiveAnalysisTests(unittest.TestCase):
    def test_all_policy_pairs_are_compared(self) -> None:
        rows = []
        policies = (
            "static",
            "reactive",
            "predictive_path",
            "predictive_path_delay",
            "predictive_full",
        )
        for seed in (1, 2):
            for index, policy in enumerate(policies):
                rows.append(
                    {
                        "scenario": "mixed",
                        "policy": policy,
                        "seed": str(seed),
                        "request_to_completion_seconds": str(10 + index),
                        "retransmissions": str(index),
                        "overload_rate": str(index / 10),
                        "overload_time_seconds": str(index),
                        "p95_peak_utilization": str(index / 10),
                        "path_switches": str(index),
                    }
                )

        comparisons = all_pairwise_comparisons(rows, samples=100)

        # Five policies produce ten pairs, each evaluated on six metrics.
        self.assertEqual(len(comparisons), 60)
        self.assertTrue(all(row["n_pairs"] == 2 for row in comparisons))

    def test_failed_attempt_resource_samples_are_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            failed = root / "failed" / "case-attempt-01"
            failed.mkdir(parents=True)
            self._write_rows(
                failed / "telemetry.csv",
                [
                    {"timestamp": "2026-01-01T00:00:10+00:00"},
                    {"timestamp": "2026-01-01T00:00:20+00:00"},
                ],
            )
            self._write_rows(
                root / "resource_samples.csv",
                [
                    self._resource_row("2026-01-01T00:00:00+00:00", 10),
                    self._resource_row("2026-01-01T00:00:15+00:00", 99),
                    self._resource_row("2026-01-01T00:00:30+00:00", 20),
                ],
            )

            metrics = resource_metrics(root)

        cpu = next(row for row in metrics if row["metric"] == "onos_cpu_percent")
        self.assertEqual(cpu["n"], 2)
        self.assertEqual(cpu["excluded_failed_attempt_samples"], 1)
        self.assertEqual(cpu["mean"], 15.0)

    def test_controller_actions_count_only_activated_changes(self) -> None:
        rows = [
            {
                "policy": "predictive_full",
                "selected_path": "upper",
                "selected_delay_seconds": "0",
                "selected_parallelism": "3",
                "requested_parallelism": "3",
            },
            {
                "policy": "predictive_full",
                "selected_path": "lower",
                "selected_delay_seconds": "5",
                "selected_parallelism": "2",
                "requested_parallelism": "3",
            },
        ]

        actions = controller_action_metrics(rows)

        self.assertEqual(actions[0]["delayed_cases"], 1)
        self.assertEqual(actions[0]["parallelism_reduction_cases"], 1)
        self.assertEqual(actions[0]["lower_path_cases"], 1)

    @staticmethod
    def _resource_row(timestamp: str, value: float) -> dict[str, object]:
        return {
            "timestamp": timestamp,
            "onos_cpu_percent": value,
            "onos_memory_mib": value,
            "runner_rss_mib": value,
        }

    @staticmethod
    def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
        fields = list(rows[0])
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    unittest.main()
