from __future__ import annotations

import unittest

from prodeploy_sdn.config import load_config
from prodeploy_sdn.experiments.synthetic_benchmark import run_synthetic_benchmark


class ColdModel:
    output_size = 3
    is_ready = False


class BenchmarkTests(unittest.TestCase):
    def test_benchmark_runs_all_ablation_policies(self) -> None:
        reports = run_synthetic_benchmark(
            config=load_config("config/default.json"),
            model=ColdModel(),
            deployments=1,
            random_state=99,
        )

        self.assertEqual(
            [report.policy for report in reports],
            [
                "static",
                "reactive",
                "predictive_path",
                "predictive_path_delay",
                "predictive_full",
            ],
        )
        self.assertTrue(all(report.completed_deployments == 1 for report in reports))


if __name__ == "__main__":
    unittest.main()
