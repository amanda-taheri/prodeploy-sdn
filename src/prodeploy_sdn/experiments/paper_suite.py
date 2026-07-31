from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from prodeploy_sdn.config import AppConfig
from prodeploy_sdn.data.dataset import CsvDatasetWriter, StreamingDatasetBuilder
from prodeploy_sdn.data.evaluation import (
    blocked_train_test,
    prequential_test_then_learn,
    regression_metrics,
)
from prodeploy_sdn.data.features import FeatureEncoder
from prodeploy_sdn.domain import DeploymentIntent
from prodeploy_sdn.experiments.paper_plots import create_paper_figures
from prodeploy_sdn.experiments.synthetic_benchmark import run_synthetic_benchmark
from prodeploy_sdn.models.online_pelm import OnlineParallelELMRegressor
from prodeploy_sdn.traffic.synthetic import SyntheticNetwork


POLICY_LABELS = {
    "static": "Static",
    "reactive": "Reactive",
    "predictive_path": "Predictive path",
    "predictive_path_delay": "Predictive path + delay",
    "predictive_full": "Predictive full",
}

SCENARIO_LABELS = {
    "mixed": "Mixed workload",
    "burst_stress": "Burst-stress workload",
}

OUTCOME_METRICS = (
    "mean_completion_seconds",
    "p95_completion_seconds",
    "deadline_miss_rate",
    "overload_rate",
    "overload_time_seconds",
    "mean_peak_utilization",
    "p95_peak_utilization",
    "mean_peak_rtt_ms",
    "p95_peak_rtt_ms",
    "mean_peak_loss_percent",
    "p95_peak_loss_percent",
    "path_switches",
)

ACTION_METRICS = (
    "deferred_deployments",
    "reduced_parallelism_deployments",
    "mean_selected_delay_seconds",
    "mean_selected_parallelism",
)


def run_paper_suite(
    config: AppConfig,
    config_path: str | Path,
    dataset_path: str | Path,
    output_dir: str | Path,
    dataset_samples: int = 2400,
    dataset_seed: int = 42,
    benchmark_seeds: Sequence[int] = tuple(range(3101, 3121)),
    deployments_per_seed: int = 30,
    batch_size: int = 32,
    bootstrap_samples: int = 10_000,
    benchmark_scenarios: Sequence[str] = ("mixed", "burst_stress"),
    overwrite: bool = False,
) -> dict:
    started = time.perf_counter()
    dataset = Path(dataset_path)
    destination = Path(output_dir)
    if destination.exists() and any(destination.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output directory is not empty: {destination}. Use --overwrite to replace outputs."
        )
    destination.mkdir(parents=True, exist_ok=True)

    row_count = generate_synthetic_dataset(
        config=config,
        output_path=dataset,
        samples=dataset_samples,
        random_state=dataset_seed,
        overwrite=overwrite,
    )
    encoder = FeatureEncoder(config.telemetry.lag_steps)
    targets = tuple(f"utilization_h{step}" for step in config.telemetry.horizon_steps)
    features, labels, groups = load_dataset(dataset, encoder, targets)

    forecast_rows, prediction_rows = evaluate_forecasts(
        config=config,
        features=features,
        targets=labels,
        groups=groups,
        batch_size=batch_size,
    )
    benchmark_model = build_model(config, encoder)
    train_chronologically(
        benchmark_model,
        features,
        labels,
        groups,
        batch_size=batch_size,
    )

    raw_policy_rows: list[dict] = []
    for scenario in benchmark_scenarios:
        if scenario not in SCENARIO_LABELS:
            raise ValueError(f"Unknown paper benchmark scenario: {scenario}")
        for seed in benchmark_seeds:
            for report in run_synthetic_benchmark(
                config=config,
                model=benchmark_model,
                deployments=deployments_per_seed,
                random_state=int(seed),
                scenario=scenario,
            ):
                raw_policy_rows.append(
                    {"seed": int(seed), "scenario": scenario, **report.to_dict()}
                )

    summary_rows = aggregate_policy_metrics(
        raw_policy_rows,
        bootstrap_samples=bootstrap_samples,
        random_state=dataset_seed + 800,
    )
    comparison_rows = paired_policy_comparisons(
        raw_policy_rows,
        reference_policy="predictive_full",
        resamples=bootstrap_samples,
        random_state=dataset_seed + 1600,
    )

    _write_csv(destination / "forecast_metrics.csv", forecast_rows)
    _write_csv(destination / "forecast_predictions.csv", prediction_rows)
    _write_csv(destination / "policy_metrics_raw.csv", raw_policy_rows)
    _write_csv(destination / "policy_metrics_summary.csv", summary_rows)
    _write_csv(destination / "paired_comparisons.csv", comparison_rows)

    create_paper_figures(
        dataset_path=dataset,
        forecast_rows=forecast_rows,
        raw_policy_rows=raw_policy_rows,
        summary_rows=summary_rows,
        output_dir=destination / "figures",
        safe_utilization=config.controller.safe_utilization,
    )
    _write_latex_tables(destination / "tables", forecast_rows, summary_rows, comparison_rows)
    _write_results_report(destination, forecast_rows, summary_rows, comparison_rows)
    _write_figure_captions(destination / "figure_captions.md")

    dataset_hash = _sha256(dataset)
    config_hash = _sha256(Path(config_path))
    dataset_manifest = {
        "dataset": dataset.name,
        "sha256": dataset_hash,
        "rows": row_count,
        "samples_requested": dataset_samples,
        "generator_seed": dataset_seed,
        "sample_interval_seconds": config.telemetry.sample_interval_seconds,
        "horizon_steps": list(config.telemetry.horizon_steps),
        "lag_steps": list(config.telemetry.lag_steps),
        "synthetic_only": True,
    }
    dataset.parent.mkdir(parents=True, exist_ok=True)
    (dataset.parent / "manifest.json").write_text(
        json.dumps(dataset_manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_dataset_card(dataset.parent / "DATASET_CARD.md", dataset_manifest)

    manifest = {
        "stage": 8,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_commit": _git_commit(),
        "config": str(config_path),
        "config_sha256": config_hash,
        "dataset": str(dataset),
        "dataset_sha256": dataset_hash,
        "dataset_rows": row_count,
        "dataset_seed": dataset_seed,
        "benchmark_seeds": [int(seed) for seed in benchmark_seeds],
        "deployments_per_seed": deployments_per_seed,
        "benchmark_scenarios": list(benchmark_scenarios),
        "policies": list(POLICY_LABELS),
        "bootstrap_samples": bootstrap_samples,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "synthetic_only": True,
    }
    (destination / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_stage_readme(destination / "README.md", manifest)
    return manifest


def generate_synthetic_dataset(
    config: AppConfig,
    output_path: str | Path,
    samples: int,
    random_state: int,
    overwrite: bool = False,
) -> int:
    if samples < 100:
        raise ValueError("At least 100 samples are required for the paper dataset")
    output = Path(output_path)
    if output.exists() and not overwrite:
        raise FileExistsError(f"Dataset already exists: {output}. Use --overwrite to replace it.")
    if output.exists():
        output.unlink()

    encoder = FeatureEncoder(config.telemetry.lag_steps)
    builder = StreamingDatasetBuilder(
        encoder=encoder,
        horizon_steps=config.telemetry.horizon_steps,
        history_size=config.telemetry.history_size,
    )
    writer = CsvDatasetWriter(output, builder.columns)
    network = SyntheticNetwork(
        path_capacities={path.path_id: path.capacity_bps for path in config.paths},
        interval_seconds=config.telemetry.sample_interval_seconds,
        random_state=random_state,
        started_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    rng = np.random.default_rng(random_state)
    path_ids = [path.path_id for path in config.paths]
    rows_written = 0
    deployment_number = 0

    for step in range(samples):
        if network.active_path_id is None and step % 17 == 4:
            replicas = int(rng.choice([2, 4, 6, 8]))
            requested_parallelism = int(rng.choice([1, 2, 4, 6]))
            intent = DeploymentIntent(
                deployment_id=f"paper-train-{deployment_number + 1:04d}",
                artifact_bytes=int(rng.choice([20, 40, 80, 120, 250])) * 1024 * 1024,
                replicas=replicas,
                parallelism=min(requested_parallelism, replicas),
                source_host="h1",
                target_hosts=tuple(f"node-{index + 1}" for index in range(replicas)),
                rollout=str(rng.choice(["rolling", "canary", "full"])),
                deadline_seconds=float(rng.choice([120, 180, 240, 300])),
                requested_at=network.timestamp,
            )
            network.start_deployment(intent, path_ids[deployment_number % len(path_ids)])
            deployment_number += 1

        active_intent = network.active_intent
        active_path = network.active_path_id
        snapshots = network.advance()
        rows = builder.add(snapshots, active_intent, deployment_path_id=active_path)
        rows_written += writer.append(rows)
    return rows_written


def load_dataset(
    path: str | Path,
    encoder: FeatureEncoder,
    target_names: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with Path(path).open("r", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    rows.sort(key=lambda row: (row["timestamp"], row["path_id"]))
    features = np.asarray(
        [[float(row[name]) for name in encoder.names] for row in rows],
        dtype=float,
    )
    targets = np.asarray(
        [[float(row[name]) for name in target_names] for row in rows],
        dtype=float,
    )
    groups = np.asarray([row["timestamp"] for row in rows])
    return features, targets, groups


def build_model(config: AppConfig, encoder: FeatureEncoder) -> OnlineParallelELMRegressor:
    settings = config.model
    return OnlineParallelELMRegressor(
        input_size=encoder.size,
        hidden_size=settings.hidden_size,
        output_size=len(config.telemetry.horizon_steps),
        workers=settings.workers,
        knowledge_base_size=settings.knowledge_base_size,
        ridge=settings.ridge,
        recency_decay=settings.recency_decay,
        under_prediction_weight=settings.under_prediction_weight,
        random_state=settings.random_state,
    )


def train_chronologically(
    model: OnlineParallelELMRegressor,
    features: np.ndarray,
    targets: np.ndarray,
    groups: np.ndarray,
    batch_size: int,
) -> None:
    previous_batch = None
    start = 0
    while start < len(features):
        end = _complete_group_end(groups, min(len(features), start + batch_size), len(features))
        current = (features[start:end], targets[start:end])
        model.learn_batch(*current, validation=previous_batch)
        previous_batch = current
        start = end


def evaluate_forecasts(
    config: AppConfig,
    features: np.ndarray,
    targets: np.ndarray,
    groups: np.ndarray,
    batch_size: int,
) -> tuple[list[dict], list[dict]]:
    encoder = FeatureEncoder(config.telemetry.lag_steps)
    blocked_model = build_model(config, encoder)
    blocked = blocked_train_test(
        blocked_model,
        features,
        targets,
        train_fraction=0.7,
        batch_size=batch_size,
        groups=groups,
    )
    prequential_model = build_model(config, encoder)
    warmup_rows = min(max(128, batch_size * 4), len(features) // 3)
    prequential = prequential_test_then_learn(
        prequential_model,
        features,
        targets,
        warmup_rows=warmup_rows,
        batch_size=max(8, batch_size // 2),
        groups=groups,
    )

    metric_rows: list[dict] = []
    prediction_rows: list[dict] = []
    for mode, result in (("blocked", blocked), ("prequential", prequential)):
        timestamps = groups[-len(result.targets) :]
        overall = regression_metrics(result.targets, result.predictions)
        metric_rows.append(
            {
                "mode": mode,
                "horizon_step": 0,
                "horizon_seconds": 0.0,
                "rows_evaluated": len(result.targets),
                **overall.__dict__,
            }
        )
        for index, step in enumerate(config.telemetry.horizon_steps):
            metrics = regression_metrics(result.targets[:, index], result.predictions[:, index])
            metric_rows.append(
                {
                    "mode": mode,
                    "horizon_step": step,
                    "horizon_seconds": step * config.telemetry.sample_interval_seconds,
                    "rows_evaluated": len(result.targets),
                    **metrics.__dict__,
                }
            )
            for timestamp, target, prediction in zip(
                timestamps,
                result.targets[:, index],
                result.predictions[:, index],
                strict=True,
            ):
                prediction_rows.append(
                    {
                        "mode": mode,
                        "timestamp": timestamp,
                        "horizon_step": step,
                        "horizon_seconds": step * config.telemetry.sample_interval_seconds,
                        "target": float(target),
                        "prediction": float(prediction),
                        "absolute_error": float(abs(target - prediction)),
                        "under_prediction": int(prediction < target),
                    }
                )
    return metric_rows, prediction_rows


def aggregate_policy_metrics(
    raw_rows: Sequence[dict],
    bootstrap_samples: int,
    random_state: int,
) -> list[dict]:
    summary: list[dict] = []
    scenarios = tuple(dict.fromkeys(str(row["scenario"]) for row in raw_rows))
    for scenario in scenarios:
        for policy in POLICY_LABELS:
            policy_rows = [
                row
                for row in raw_rows
                if row["scenario"] == scenario and row["policy"] == policy
            ]
            for metric in (*OUTCOME_METRICS, *ACTION_METRICS):
                values = np.asarray([float(row[metric]) for row in policy_rows], dtype=float)
                low, high = _bootstrap_mean_interval(
                    values,
                    bootstrap_samples,
                    _stable_seed(random_state, scenario, policy, metric),
                )
                summary.append(
                    {
                        "scenario": scenario,
                        "scenario_label": SCENARIO_LABELS[scenario],
                        "policy": policy,
                        "policy_label": POLICY_LABELS[policy],
                        "metric": metric,
                        "n": len(values),
                        "mean": float(np.mean(values)),
                        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                        "median": float(np.median(values)),
                        "ci95_low": low,
                        "ci95_high": high,
                    }
                )
    return summary


def paired_policy_comparisons(
    raw_rows: Sequence[dict],
    reference_policy: str,
    resamples: int,
    random_state: int,
) -> list[dict]:
    by_scenario_policy_seed = {
        (str(row["scenario"]), str(row["policy"]), int(row["seed"])): row
        for row in raw_rows
    }
    comparisons: list[dict] = []
    scenarios = tuple(dict.fromkeys(str(row["scenario"]) for row in raw_rows))
    for scenario in scenarios:
        seeds = sorted(
            int(row["seed"])
            for row in raw_rows
            if row["scenario"] == scenario and row["policy"] == reference_policy
        )
        for policy in POLICY_LABELS:
            if policy == reference_policy:
                continue
            for metric in OUTCOME_METRICS:
                baseline = np.asarray(
                    [
                        float(by_scenario_policy_seed[(scenario, policy, seed)][metric])
                        for seed in seeds
                    ]
                )
                reference = np.asarray(
                    [
                        float(
                            by_scenario_policy_seed[
                                (scenario, reference_policy, seed)
                            ][metric]
                        )
                        for seed in seeds
                    ]
                )
                # Positive values mean that the full predictive policy improved the outcome.
                improvement = baseline - reference
                low, high = _bootstrap_mean_interval(
                    improvement,
                    resamples,
                    _stable_seed(random_state, scenario, policy, metric, "bootstrap"),
                )
                p_value = _paired_sign_flip_p_value(
                    improvement,
                    resamples,
                    _stable_seed(random_state, scenario, policy, metric, "permutation"),
                )
                baseline_mean = float(np.mean(baseline))
                difference_std = (
                    float(np.std(improvement, ddof=1)) if len(improvement) > 1 else 0.0
                )
                comparisons.append(
                    {
                        "scenario": scenario,
                        "scenario_label": SCENARIO_LABELS[scenario],
                        "baseline_policy": policy,
                        "baseline_label": POLICY_LABELS[policy],
                        "reference_policy": reference_policy,
                        "reference_label": POLICY_LABELS[reference_policy],
                        "metric": metric,
                        "n_pairs": len(improvement),
                        "mean_improvement": float(np.mean(improvement)),
                        "ci95_low": low,
                        "ci95_high": high,
                        "relative_improvement_percent": (
                            float(np.mean(improvement) / baseline_mean * 100.0)
                            if abs(baseline_mean) > 1e-12
                            else 0.0
                        ),
                        "paired_cohens_dz": (
                            float(np.mean(improvement) / difference_std)
                            if difference_std > 1e-12
                            else 0.0
                        ),
                        "sign_flip_p_value": p_value,
                    }
                )
    return comparisons


def _bootstrap_mean_interval(
    values: np.ndarray,
    samples: int,
    random_state: int,
) -> tuple[float, float]:
    if len(values) == 0:
        raise ValueError("Cannot bootstrap an empty sample")
    if len(values) == 1:
        return float(values[0]), float(values[0])
    rng = np.random.default_rng(random_state)
    indexes = rng.integers(0, len(values), size=(samples, len(values)))
    bootstrap_means = np.mean(values[indexes], axis=1)
    return (
        float(np.percentile(bootstrap_means, 2.5)),
        float(np.percentile(bootstrap_means, 97.5)),
    )


def _paired_sign_flip_p_value(
    differences: np.ndarray,
    samples: int,
    random_state: int,
) -> float:
    if np.allclose(differences, 0.0):
        return 1.0
    rng = np.random.default_rng(random_state)
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=(samples, len(differences)))
    null_means = np.mean(signs * differences, axis=1)
    observed = abs(float(np.mean(differences)))
    return float((np.count_nonzero(np.abs(null_means) >= observed) + 1) / (samples + 1))


def _complete_group_end(groups: np.ndarray, end: int, limit: int) -> int:
    if end <= 0 or end >= limit:
        return end
    while end < limit and groups[end] == groups[end - 1]:
        end += 1
    return end


def _stable_seed(base: int, *parts: str) -> int:
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    return (base + int.from_bytes(digest[:4], "big")) % (2**32)


def _write_csv(path: Path, rows: Sequence[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows were produced for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(rows[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _summary_lookup(
    summary_rows: Iterable[dict],
    scenario: str,
    policy: str,
    metric: str,
) -> dict:
    return next(
        row
        for row in summary_rows
        if row["scenario"] == scenario
        and row["policy"] == policy
        and row["metric"] == metric
    )


def _forecast_lookup(forecast_rows: Iterable[dict], mode: str, step: int) -> dict:
    return next(
        row
        for row in forecast_rows
        if row["mode"] == mode and int(row["horizon_step"]) == step
    )


def _comparison_lookup(
    comparison_rows: Iterable[dict],
    scenario: str,
    baseline_policy: str,
    metric: str,
) -> dict:
    return next(
        row
        for row in comparison_rows
        if row["scenario"] == scenario
        and row["baseline_policy"] == baseline_policy
        and row["metric"] == metric
    )


def _write_results_report(
    destination: Path,
    forecast_rows: Sequence[dict],
    summary_rows: Sequence[dict],
    comparison_rows: Sequence[dict],
) -> None:
    lines = [
        "# Stage 8 synthetic results",
        "",
        "> These results are generated by the deterministic synthetic testbed. They support method development and ablation analysis, but they must not be presented as live ONOS/Mininet evidence.",
        "",
        "## Forecast accuracy",
        "",
        "| Mode | Horizon | MAE | RMSE | sMAPE | Under-prediction rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    horizon_steps = sorted(
        {int(row["horizon_step"]) for row in forecast_rows if int(row["horizon_step"]) > 0}
    )
    for mode in ("blocked", "prequential"):
        for step in horizon_steps:
            row = _forecast_lookup(forecast_rows, mode, step)
            lines.append(
                f"| {mode.title()} | {float(row['horizon_seconds']):.0f} s | "
                f"{float(row['mae']):.4f} | {float(row['rmse']):.4f} | "
                f"{float(row['smape']):.4f} | {float(row['under_prediction_rate']):.3f} |"
            )

    lines.extend(
        [
            "",
            "## Controller ablation",
            "",
            "Values are means across paired held-out seeds; brackets show the bootstrap 95% confidence interval.",
        ]
    )
    scenarios = tuple(dict.fromkeys(str(row["scenario"]) for row in summary_rows))
    for scenario in scenarios:
        lines.extend(
            [
                "",
                f"### {SCENARIO_LABELS[scenario]}",
                "",
                "| Policy | Completion time (s) | Overload rate | Deadline miss rate | Path switches |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for policy, label in POLICY_LABELS.items():
            completion = _summary_lookup(
                summary_rows, scenario, policy, "mean_completion_seconds"
            )
            overload = _summary_lookup(summary_rows, scenario, policy, "overload_rate")
            deadline = _summary_lookup(
                summary_rows, scenario, policy, "deadline_miss_rate"
            )
            switches = _summary_lookup(summary_rows, scenario, policy, "path_switches")
            lines.append(
                f"| {label} | {completion['mean']:.2f} [{completion['ci95_low']:.2f}, {completion['ci95_high']:.2f}] | "
                f"{overload['mean']:.3f} [{overload['ci95_low']:.3f}, {overload['ci95_high']:.3f}] | "
                f"{deadline['mean']:.3f} [{deadline['ci95_low']:.3f}, {deadline['ci95_high']:.3f}] | "
                f"{switches['mean']:.1f} [{switches['ci95_low']:.1f}, {switches['ci95_high']:.1f}] |"
            )

    lines.extend(
        [
            "",
            "## Paired comparison with the full predictive policy",
            "",
            "A positive improvement means the full policy reduced the metric. The p-value comes from a two-sided paired sign-flip test.",
            "",
            "| Scenario | Baseline | Metric | Mean improvement | Relative improvement | 95% CI | p-value | Cohen's dz |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    report_metrics = {"mean_completion_seconds", "overload_rate", "path_switches"}
    for row in comparison_rows:
        if row["metric"] not in report_metrics:
            continue
        lines.append(
            f"| {row['scenario_label']} | {row['baseline_label']} | {row['metric']} | {row['mean_improvement']:.4f} | "
            f"{row['relative_improvement_percent']:.2f}% | "
            f"[{row['ci95_low']:.4f}, {row['ci95_high']:.4f}] | "
            f"{row['sign_flip_p_value']:.4f} | {row['paired_cohens_dz']:.3f} |"
        )

    lines.extend(["", "## Paper-ready interpretation", ""])
    if "mixed" in scenarios:
        mixed_static_completion = _comparison_lookup(
            comparison_rows, "mixed", "static", "mean_completion_seconds"
        )
        mixed_static_overload = _comparison_lookup(
            comparison_rows, "mixed", "static", "overload_rate"
        )
        mixed_static_deadline = _comparison_lookup(
            comparison_rows, "mixed", "static", "deadline_miss_rate"
        )
        mixed_reactive_completion = _comparison_lookup(
            comparison_rows, "mixed", "reactive", "mean_completion_seconds"
        )
        mixed_reactive_overload = _comparison_lookup(
            comparison_rows, "mixed", "reactive", "overload_rate"
        )
        mixed_reactive_switches = _comparison_lookup(
            comparison_rows, "mixed", "reactive", "path_switches"
        )
        mixed_path_completion = _comparison_lookup(
            comparison_rows, "mixed", "predictive_path", "mean_completion_seconds"
        )
        mixed_path_overload = _comparison_lookup(
            comparison_rows, "mixed", "predictive_path", "overload_rate"
        )
        lines.extend(
            [
                f"- Against static routing in the mixed workload, the full predictive policy reduced mean completion time by {mixed_static_completion['relative_improvement_percent']:.2f}%, safe-limit violations by {mixed_static_overload['relative_improvement_percent']:.2f}%, and deadline misses by {mixed_static_deadline['relative_improvement_percent']:.2f}%.",
                f"- Against reactive routing, it reduced safe-limit violations by {mixed_reactive_overload['relative_improvement_percent']:.2f}% and path switches by {mixed_reactive_switches['relative_improvement_percent']:.2f}%, while mean completion time increased by {abs(mixed_reactive_completion['relative_improvement_percent']):.2f}%.",
                f"- Relative to predictive path-only routing, the full action space reduced safe-limit violations by {mixed_path_overload['relative_improvement_percent']:.2f}% (paired sign-flip p={mixed_path_overload['sign_flip_p_value']:.4f}) with a {abs(mixed_path_completion['relative_improvement_percent']):.2f}% completion-time cost.",
            ]
        )
    if "burst_stress" in scenarios:
        burst_delay = _summary_lookup(
            summary_rows,
            "burst_stress",
            "predictive_full",
            "deferred_deployments",
        )
        burst_reduction = _summary_lookup(
            summary_rows,
            "burst_stress",
            "predictive_full",
            "reduced_parallelism_deployments",
        )
        lines.append(
            f"- In the burst-stress workload, the full policy selected {burst_delay['mean']:.2f} deferrals and {burst_reduction['mean']:.2f} parallelism reductions per seed on average. The resulting equivalence with path-only control is a null result and limits claims about scheduling gains."
        )

    lines.extend(
        [
            "",
            "## Reporting boundary",
            "",
            "The synthetic suite demonstrates internal validity, chronology, and controller ablations. Final paper claims about packet loss during switching, ONOS overhead, and real deployment throughput require the live experiment described in `docs/EXPERIMENTS.md`.",
            "",
        ]
    )
    (destination / "paper_results.md").write_text("\n".join(lines), encoding="utf-8")


def _write_latex_tables(
    directory: Path,
    forecast_rows: Sequence[dict],
    summary_rows: Sequence[dict],
    comparison_rows: Sequence[dict],
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    forecast_lines = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Mode & Horizon & MAE & RMSE & sMAPE & Underprediction \\",
        r"\midrule",
    ]
    for row in forecast_rows:
        if int(row["horizon_step"]) == 0:
            continue
        forecast_lines.append(
            f"{str(row['mode']).title()} & {float(row['horizon_seconds']):.0f} s & "
            f"{float(row['mae']):.4f} & {float(row['rmse']):.4f} & "
            f"{float(row['smape']):.4f} & {float(row['under_prediction_rate']):.3f} \\\\"
        )
    forecast_lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    (directory / "forecast_metrics.tex").write_text(
        "\n".join(forecast_lines), encoding="utf-8"
    )

    policy_lines = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Scenario & Policy & Completion (s) & Overload rate & Deadline miss & Switches \\",
        r"\midrule",
    ]
    scenarios = tuple(dict.fromkeys(str(row["scenario"]) for row in summary_rows))
    for scenario in scenarios:
        for policy, label in POLICY_LABELS.items():
            values = {
                metric: _summary_lookup(summary_rows, scenario, policy, metric)["mean"]
                for metric in (
                    "mean_completion_seconds",
                    "overload_rate",
                    "deadline_miss_rate",
                    "path_switches",
                )
            }
            policy_lines.append(
                f"{SCENARIO_LABELS[scenario]} & {label} & "
                f"{values['mean_completion_seconds']:.2f} & "
                f"{values['overload_rate']:.3f} & {values['deadline_miss_rate']:.3f} & "
                f"{values['path_switches']:.1f} \\\\"
            )
    policy_lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    (directory / "policy_summary.tex").write_text(
        "\n".join(policy_lines), encoding="utf-8"
    )

    comparison_lines = [
        r"\begin{tabular}{lllrrr}",
        r"\toprule",
        r"Scenario & Baseline & Metric & Improvement & 95\% CI & $p$ \\",
        r"\midrule",
    ]
    for row in comparison_rows:
        if row["metric"] not in {"mean_completion_seconds", "overload_rate", "path_switches"}:
            continue
        metric = str(row["metric"]).replace("_", r"\_")
        comparison_lines.append(
            f"{row['scenario_label']} & {row['baseline_label']} & {metric} & "
            f"{row['mean_improvement']:.4f} & "
            f"[{row['ci95_low']:.4f}, {row['ci95_high']:.4f}] & "
            f"{row['sign_flip_p_value']:.4f} \\\\"
        )
    comparison_lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    (directory / "paired_comparisons.tex").write_text(
        "\n".join(comparison_lines), encoding="utf-8"
    )


def _write_figure_captions(path: Path) -> None:
    captions = """# Suggested figure captions

1. **Dataset overview.** Capacity-normalized utilization of the two candidate paths in a representative segment of the synthetic training trace. Shaded intervals indicate active deployment traffic.
2. **Forecast accuracy.** MAE and RMSE of the online P-ELM at 5–60 s horizons under blocked and prequential test-then-learn evaluation.
3. **Network safety ablation.** Mean safe-utilization violation rate and p95 peak utilization for the mixed and burst-stress scenarios. Error bars denote bootstrap 95% confidence intervals across paired held-out seeds.
4. **Deployment performance ablation.** Mean completion time and deadline-miss rate for static, reactive, and predictive variants in both synthetic scenarios. Error bars denote bootstrap 95% confidence intervals.
5. **Control stability and actions.** Route switches, deferred deployments, and parallelism reductions by scenario and controller variant. Lower switching indicates greater route stability.
6. **Safety–speed trade-off.** Mean deployment completion time versus safe-utilization violation rate in each scenario. The preferred region is toward the lower-left corner.
7. **Outcome distributions.** Per-seed distributions of completion time, overload rate, and path switches by scenario and controller variant.

All stage-8 figures are synthetic results and should be labeled as such in the paper.
"""
    path.write_text(captions, encoding="utf-8")


def _write_dataset_card(path: Path, manifest: dict) -> None:
    content = f"""# Synthetic training dataset card

## Purpose

This dataset trains and evaluates the online multi-horizon traffic predictor before live ONOS/Mininet collection is available.

## Generation

- Generator seed: `{manifest['generator_seed']}`
- Rows: `{manifest['rows']}`
- Sampling interval: `{manifest['sample_interval_seconds']}` seconds
- Horizon steps: `{manifest['horizon_steps']}`
- Lag steps: `{manifest['lag_steps']}`
- SHA-256: `{manifest['sha256']}`

The trace combines periodic background load, bursts, ramps, concept drift, and deployment transfers with varied artifact sizes, replicas, rollout modes, deadlines, and parallelism.

## Limitations

The data is synthetic and does not contain measured ONOS control latency, packet-level switching loss, or real host contention. It is suitable for method development, leakage checks, and controlled ablations, but final external-validity claims require the live testbed.
"""
    path.write_text(content, encoding="utf-8")


def _write_stage_readme(path: Path, manifest: dict) -> None:
    content = f"""# Stage 8 paper artifacts

This directory contains the reproducible synthetic evidence package generated from `{manifest['code_commit']}`.

## Contents

- `forecast_metrics.csv`: aggregate and per-horizon prediction metrics.
- `forecast_predictions.csv`: prediction-level targets and errors.
- `policy_metrics_raw.csv`: one row per scenario, policy, and held-out seed.
- `policy_metrics_summary.csv`: mean, standard deviation, median, and bootstrap confidence intervals.
- `paired_comparisons.csv`: paired improvements, confidence intervals, effect sizes, and sign-flip p-values.
- `paper_results.md`: English results tables and the reporting boundary.
- `tables/`: LaTeX tables ready for manuscript integration.
- `figures/`: matching 300 dpi PNG and vector SVG figures.
- `run_manifest.json`: seeds, hashes, environment, and runtime metadata.

The final run covers these scenarios: `{manifest['benchmark_scenarios']}`.

## Reproduce

```bash
prodeploy --config config/paper.json paper-suite \\
  --dataset data/paper/synthetic_train.csv \\
  --output-dir results/stage8 \\
  --scenarios mixed burst_stress \\
  --overwrite
```

The generated results are synthetic-only and must remain separate from later live ONOS/Mininet results.
"""
    path.write_text(content, encoding="utf-8")
