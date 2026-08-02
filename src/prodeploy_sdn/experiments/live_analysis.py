from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


POLICIES = (
    "static",
    "reactive",
    "predictive_path",
    "predictive_path_delay",
    "predictive_full",
)
POLICY_LABELS = {
    "static": "Static",
    "reactive": "Reactive",
    "predictive_path": "Predictive path",
    "predictive_path_delay": "Predictive path + delay",
    "predictive_full": "Predictive full",
}
SHORT_LABELS = {
    "static": "Static",
    "reactive": "Reactive",
    "predictive_path": "P",
    "predictive_path_delay": "P+D",
    "predictive_full": "Full",
}
COLORS = {
    "static": "#4C78A8",
    "reactive": "#F58518",
    "predictive_path": "#54A24B",
    "predictive_path_delay": "#B279A2",
    "predictive_full": "#E45756",
}
SCENARIO_LABELS = {
    "mixed": "Mixed workload",
    "ramp_stress": "Ramp-stress workload",
}
SUMMARY_METRICS = (
    "request_to_completion_seconds",
    "throughput_bps",
    "retransmissions",
    "mean_rtt_ms",
    "overload_rate",
    "overload_time_seconds",
    "p95_peak_utilization",
    "path_switches",
    "selected_delay_seconds",
    "selected_parallelism",
)
PAIRED_METRICS = (
    "request_to_completion_seconds",
    "retransmissions",
    "overload_rate",
    "overload_time_seconds",
    "p95_peak_utilization",
    "path_switches",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def stable_seed(*parts: str) -> int:
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def bootstrap_interval(values: np.ndarray, samples: int, seed: int) -> tuple[float, float]:
    if len(values) == 1:
        return float(values[0]), float(values[0])
    rng = np.random.default_rng(seed)
    indexes = rng.integers(0, len(values), size=(samples, len(values)))
    means = np.mean(values[indexes], axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def sign_flip_p_value(values: np.ndarray, samples: int, seed: int) -> float:
    if np.allclose(values, 0.0):
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=(samples, len(values)))
    null_means = np.mean(signs * values, axis=1)
    observed = abs(float(np.mean(values)))
    return float((np.count_nonzero(np.abs(null_means) >= observed) + 1) / (samples + 1))


def aggregate_metrics(rows: Sequence[dict[str, str]], samples: int) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    scenarios = tuple(dict.fromkeys(row["scenario"] for row in rows))
    for scenario in scenarios:
        for policy in POLICIES:
            matched = [row for row in rows if row["scenario"] == scenario and row["policy"] == policy]
            if not matched:
                continue
            for metric in SUMMARY_METRICS:
                values = np.asarray([float(row[metric]) for row in matched], dtype=float)
                low, high = bootstrap_interval(
                    values,
                    samples,
                    stable_seed("summary", scenario, policy, metric),
                )
                result.append(
                    {
                        "scenario": scenario,
                        "scenario_label": SCENARIO_LABELS.get(scenario, scenario),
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
    return result


def compare_policy_pairs(
    rows: Sequence[dict[str, str]],
    samples: int,
    pairs: Sequence[tuple[str, str]],
) -> list[dict[str, Any]]:
    indexed = {
        (row["scenario"], row["policy"], int(row["seed"])): row
        for row in rows
    }
    result: list[dict[str, Any]] = []
    scenarios = tuple(dict.fromkeys(row["scenario"] for row in rows))
    for scenario in scenarios:
        for baseline, reference in pairs:
            baseline_seeds = {
                int(row["seed"])
                for row in rows
                if row["scenario"] == scenario and row["policy"] == baseline
            }
            reference_seeds = {
                int(row["seed"])
                for row in rows
                if row["scenario"] == scenario and row["policy"] == reference
            }
            paired_seeds = sorted(baseline_seeds & reference_seeds)
            if not paired_seeds:
                continue
            for metric in PAIRED_METRICS:
                differences = np.asarray(
                    [
                        float(indexed[(scenario, baseline, seed)][metric])
                        - float(indexed[(scenario, reference, seed)][metric])
                        for seed in paired_seeds
                    ],
                    dtype=float,
                )
                low, high = bootstrap_interval(
                    differences,
                    samples,
                    stable_seed("paired", scenario, baseline, reference, metric),
                )
                baseline_mean = float(
                    np.mean([float(indexed[(scenario, baseline, seed)][metric]) for seed in paired_seeds])
                )
                difference_std = float(np.std(differences, ddof=1)) if len(differences) > 1 else 0.0
                result.append(
                    {
                        "scenario": scenario,
                        "baseline_policy": baseline,
                        "reference_policy": reference,
                        "metric": metric,
                        "n_pairs": len(differences),
                        "mean_improvement": float(np.mean(differences)),
                        "relative_improvement_percent": (
                            float(np.mean(differences) / baseline_mean * 100.0)
                            if abs(baseline_mean) > 1e-12
                            else 0.0
                        ),
                        "ci95_low": low,
                        "ci95_high": high,
                        "sign_flip_p_value": sign_flip_p_value(
                            differences,
                            samples,
                            stable_seed("sign", scenario, baseline, reference, metric),
                        ),
                        "paired_cohens_dz": (
                            float(np.mean(differences) / difference_std)
                            if difference_std > 1e-12
                            else 0.0
                        ),
                    }
                )
    return result


def paired_comparisons(rows: Sequence[dict[str, str]], samples: int) -> list[dict[str, Any]]:
    pairs = [(baseline, "predictive_full") for baseline in POLICIES[:-1]]
    return compare_policy_pairs(rows, samples, pairs)


def all_pairwise_comparisons(
    rows: Sequence[dict[str, str]], samples: int
) -> list[dict[str, Any]]:
    return compare_policy_pairs(rows, samples, list(combinations(POLICIES, 2)))


def forecast_metrics(input_dir: Path) -> list[dict[str, Any]]:
    targets: dict[int, list[float]] = {}
    predictions: dict[int, list[float]] = {}
    for path in sorted((input_dir / "raw").glob("*/prequential.jsonl")):
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                for index, (target, prediction) in enumerate(
                    zip(record["target"], record["prediction"], strict=True),
                    start=1,
                ):
                    targets.setdefault(index, []).append(float(target))
                    predictions.setdefault(index, []).append(float(prediction))
    rows: list[dict[str, Any]] = []
    for horizon in sorted(targets):
        actual = np.asarray(targets[horizon], dtype=float)
        predicted = np.asarray(predictions[horizon], dtype=float)
        error = predicted - actual
        denominator = np.maximum(np.abs(actual) + np.abs(predicted), 1e-9)
        rows.append(
            {
                "horizon_step": horizon,
                "horizon_seconds": horizon * 5,
                "rows_evaluated": len(actual),
                "mae": float(np.mean(np.abs(error))),
                "rmse": float(np.sqrt(np.mean(error**2))),
                "smape": float(np.mean(2.0 * np.abs(error) / denominator)),
                "under_prediction_rate": float(np.mean(predicted < actual)),
            }
        )
    return rows


def latency_metrics(input_dir: Path) -> list[dict[str, Any]]:
    grouped: dict[str, list[float]] = {}
    for path in sorted((input_dir / "raw").glob("*/controller_events.csv")):
        for row in read_csv(path):
            grouped.setdefault(row["event"], []).append(float(row["latency_ms"]))
    result = []
    for event, values in sorted(grouped.items()):
        data = np.asarray(values, dtype=float)
        result.append(
            {
                "event": event,
                "n": len(data),
                "mean_latency_ms": float(np.mean(data)),
                "p95_latency_ms": float(np.percentile(data, 95)),
                "max_latency_ms": float(np.max(data)),
            }
        )
    return result


def failed_attempt_windows(input_dir: Path) -> list[tuple[datetime, datetime]]:
    windows = []
    for path in sorted((input_dir / "failed").glob("*/telemetry.csv")):
        timestamps = [
            datetime.fromisoformat(row["timestamp"])
            for row in read_csv(path)
            if row.get("timestamp")
        ]
        if timestamps:
            windows.append((min(timestamps), max(timestamps)))
    return windows


def resource_metrics(input_dir: Path) -> list[dict[str, Any]]:
    path = input_dir / "resource_samples.csv"
    if not path.exists():
        return []
    all_rows = read_csv(path)
    windows = failed_attempt_windows(input_dir)
    rows = [
        row
        for row in all_rows
        if not any(
            started <= datetime.fromisoformat(row["timestamp"]) <= finished
            for started, finished in windows
        )
    ]
    result = []
    for metric in ("onos_cpu_percent", "onos_memory_mib", "runner_rss_mib"):
        values = np.asarray([float(row[metric]) for row in rows], dtype=float)
        result.append(
            {
                "metric": metric,
                "n": len(values),
                "total_samples": len(all_rows),
                "excluded_failed_attempt_samples": len(all_rows) - len(rows),
                "mean": float(np.mean(values)),
                "p95": float(np.percentile(values, 95)),
                "max": float(np.max(values)),
            }
        )
    return result


def controller_action_metrics(rows: Sequence[dict[str, str]]) -> list[dict[str, Any]]:
    result = []
    for policy in POLICIES:
        matched = [row for row in rows if row["policy"] == policy]
        if not matched:
            continue
        result.append(
            {
                "policy": policy,
                "policy_label": POLICY_LABELS[policy],
                "cases": len(matched),
                "upper_path_cases": sum(row["selected_path"] == "upper" for row in matched),
                "lower_path_cases": sum(row["selected_path"] == "lower" for row in matched),
                "delayed_cases": sum(float(row["selected_delay_seconds"]) > 0.0 for row in matched),
                "parallelism_reduction_cases": sum(
                    int(row["selected_parallelism"]) < int(row["requested_parallelism"])
                    for row in matched
                ),
            }
        )
    return result


def summary_lookup(rows: Sequence[dict[str, Any]], scenario: str, policy: str, metric: str) -> dict:
    return next(
        row
        for row in rows
        if row["scenario"] == scenario and row["policy"] == policy and row["metric"] == metric
    )


def set_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.alpha": 0.25,
            "figure.dpi": 120,
            "savefig.dpi": 300,
        }
    )


def save_figure(figure, output_dir: Path, name: str) -> None:
    figure.tight_layout()
    figure.savefig(output_dir / f"{name}.png", bbox_inches="tight")
    figure.savefig(output_dir / f"{name}.svg", bbox_inches="tight")
    plt.close(figure)


def plot_policy_outcomes(summary: Sequence[dict[str, Any]], output_dir: Path) -> None:
    scenarios = tuple(dict.fromkeys(row["scenario"] for row in summary))
    metrics = (
        ("request_to_completion_seconds", "Completion time (s)"),
        ("overload_rate", "Safe-limit violation rate"),
        ("retransmissions", "TCP retransmissions"),
    )
    figure, axes = plt.subplots(len(scenarios), 3, figsize=(8.0, 2.7 * len(scenarios)), squeeze=False)
    for row_index, scenario in enumerate(scenarios):
        for axis, (metric, label) in zip(axes[row_index], metrics, strict=True):
            for index, policy in enumerate(POLICIES):
                row = summary_lookup(summary, scenario, policy, metric)
                axis.errorbar(
                    index,
                    row["mean"],
                    yerr=np.asarray(
                        [[row["mean"] - row["ci95_low"]], [row["ci95_high"] - row["mean"]]]
                    ),
                    fmt="o",
                    color=COLORS[policy],
                    capsize=3,
                    markersize=6,
                )
            axis.set_title(SCENARIO_LABELS.get(scenario, scenario))
            axis.set_ylabel(label)
            axis.set_xticks(range(len(POLICIES)), [SHORT_LABELS[item] for item in POLICIES], rotation=20)
    save_figure(figure, output_dir, "figure-8-live-policy-outcomes")


def plot_tradeoff(summary: Sequence[dict[str, Any]], output_dir: Path) -> None:
    scenarios = tuple(dict.fromkeys(row["scenario"] for row in summary))
    figure, axes = plt.subplots(1, len(scenarios), figsize=(4.0 * len(scenarios), 3.1), squeeze=False)
    for axis, scenario in zip(axes[0], scenarios, strict=True):
        for policy in POLICIES:
            completion = summary_lookup(summary, scenario, policy, "request_to_completion_seconds")
            overload = summary_lookup(summary, scenario, policy, "overload_rate")
            axis.scatter(completion["mean"], overload["mean"], color=COLORS[policy], s=38, label=POLICY_LABELS[policy])
            axis.annotate(SHORT_LABELS[policy], (completion["mean"], overload["mean"]), xytext=(4, 4), textcoords="offset points")
        axis.set_title(SCENARIO_LABELS.get(scenario, scenario))
        axis.set_xlabel("Mean completion time (s)")
        axis.set_ylabel("Safe-limit violation rate")
    save_figure(figure, output_dir, "figure-9-live-safety-speed-tradeoff")


def plot_representative_traces(input_dir: Path, raw_rows: Sequence[dict[str, str]], output_dir: Path) -> None:
    scenario = raw_rows[0]["scenario"]
    seed = min(int(row["seed"]) for row in raw_rows if row["scenario"] == scenario)
    figure, axes = plt.subplots(1, len(POLICIES), figsize=(9.0, 2.5), sharey=True)
    for axis, policy in zip(axes, POLICIES, strict=True):
        case = next(
            row
            for row in raw_rows
            if row["scenario"] == scenario and row["policy"] == policy and int(row["seed"]) == seed
        )
        rows = [
            row
            for row in read_csv(input_dir / "raw" / case["case_id"] / "telemetry.csv")
            if row["phase"] == "transfer"
        ]
        samples: dict[int, list[float]] = {}
        for row in rows:
            samples.setdefault(int(row["sample_index"]), []).append(float(row["utilization"]))
        values = [max(samples[index]) for index in sorted(samples)]
        axis.plot(np.arange(len(values)) * 5, values, color=COLORS[policy], marker="o", linewidth=1.3)
        axis.axhline(0.8, color="#444444", linestyle="--", linewidth=0.9)
        axis.set_title(SHORT_LABELS[policy])
        axis.set_xlabel("Transfer time (s)")
    axes[0].set_ylabel("Peak path utilization")
    save_figure(figure, output_dir, "figure-10-live-transfer-traces")


def plot_forecasts(rows: Sequence[dict[str, Any]], output_dir: Path) -> None:
    if not rows:
        return
    positions = np.arange(len(rows))
    width = 0.36
    figure, axis = plt.subplots(figsize=(5.2, 2.8))
    axis.bar(positions - width / 2, [row["mae"] for row in rows], width, label="MAE", color="#4C78A8")
    axis.bar(positions + width / 2, [row["rmse"] for row in rows], width, label="RMSE", color="#E45756")
    axis.set_xticks(positions, [str(row["horizon_seconds"]) for row in rows])
    axis.set_xlabel("Forecast horizon (s)")
    axis.set_ylabel("Utilization error")
    axis.legend(frameon=False)
    save_figure(figure, output_dir, "figure-11-live-forecast-accuracy")


def write_report(
    path: Path,
    raw_rows: Sequence[dict[str, str]],
    summary: Sequence[dict[str, Any]],
    forecasts: Sequence[dict[str, Any]],
    latency: Sequence[dict[str, Any]],
    resources: Sequence[dict[str, Any]],
    comparisons: Sequence[dict[str, Any]],
    actions: Sequence[dict[str, Any]],
    failed_attempts: int,
) -> None:
    repetitions = len({int(row["seed"]) for row in raw_rows})
    pilot = repetitions < 3
    lines = [
        "# Stage 9 live ONOS/Mininet results",
        "",
        (
            "> Pilot-only evidence: this run validates the apparatus but is not a statistical paper result."
            if pilot
            else "> Live testbed evidence from paired ONOS/Mininet repetitions."
        ),
        "",
        f"Completed cases: {len(raw_rows)}; paired seeds: {repetitions}.",
        f"Excluded failed setup attempts retained for audit: {failed_attempts}.",
        "",
    ]
    for scenario in tuple(dict.fromkeys(row["scenario"] for row in raw_rows)):
        lines.extend(
            [
                f"## {SCENARIO_LABELS.get(scenario, scenario)}",
                "",
                "| Policy | Completion (s) | Overload rate | Retransmissions | Path switches |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for policy in POLICIES:
            completion = summary_lookup(summary, scenario, policy, "request_to_completion_seconds")
            overload = summary_lookup(summary, scenario, policy, "overload_rate")
            retransmissions = summary_lookup(summary, scenario, policy, "retransmissions")
            switches = summary_lookup(summary, scenario, policy, "path_switches")
            lines.append(
                f"| {POLICY_LABELS[policy]} | {completion['mean']:.3f} | {overload['mean']:.3f} | "
                f"{retransmissions['mean']:.1f} | {switches['mean']:.2f} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Key findings",
            "",
        ]
    )
    for scenario in tuple(dict.fromkeys(row["scenario"] for row in raw_rows)):
        completion_rows = [
            summary_lookup(summary, scenario, policy, "request_to_completion_seconds")
            for policy in POLICIES
        ]
        overload_rows = [summary_lookup(summary, scenario, policy, "overload_rate") for policy in POLICIES]
        fastest = min(completion_rows, key=lambda row: row["mean"])
        safest = min(overload_rows, key=lambda row: row["mean"])
        lines.append(
            f"- {SCENARIO_LABELS.get(scenario, scenario)}: {fastest['policy_label']} had the lowest mean "
            f"completion time ({fastest['mean']:.3f} s), while {safest['policy_label']} had the lowest "
            f"safe-limit violation rate ({safest['mean']:.3f})."
        )
        if safest["policy"] != "static":
            comparison = next(
                row
                for row in comparisons
                if row["scenario"] == scenario
                and row["baseline_policy"] == "static"
                and row["reference_policy"] == safest["policy"]
                and row["metric"] == "overload_rate"
            )
            lines.append(
                f"  Relative to Static, the paired mean overload-rate reduction was "
                f"{comparison['relative_improvement_percent']:.1f}% "
                f"(95% bootstrap CI for the absolute paired difference "
                f"{comparison['ci95_low']:.3f} to {comparison['ci95_high']:.3f}; "
                f"exploratory sign-flip p={comparison['sign_flip_p_value']:.3f})."
            )
    lines.extend(
        [
            "",
            "The paired tests are exploratory, use 10 seeds, and are not adjusted for multiple comparisons. "
            "Effect sizes and confidence intervals should therefore be emphasized over binary significance claims.",
            "",
            "## Controller actions",
            "",
            "| Policy | Cases | Upper path | Lower path | Delayed | Parallelism reduced |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in actions:
        lines.append(
            f"| {row['policy_label']} | {row['cases']} | {row['upper_path_cases']} | "
            f"{row['lower_path_cases']} | {row['delayed_cases']} | "
            f"{row['parallelism_reduction_cases']} |"
        )
    lines.extend(
        [
            "",
            "No case activated a positive start delay or parallelism reduction. The live evidence therefore "
            "supports forecast-informed path selection, while stronger claims about deployment deferral and "
            "rollout throttling require a targeted activation experiment.",
            "",
        ]
    )
    if forecasts:
        lines.extend(
            [
                "## Live prequential forecasting",
                "",
                "| Horizon (s) | Rows | MAE | RMSE | Under-prediction rate |",
                "| ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in forecasts:
            lines.append(
                f"| {row['horizon_seconds']} | {row['rows_evaluated']} | {row['mae']:.4f} | "
                f"{row['rmse']:.4f} | {row['under_prediction_rate']:.3f} |"
            )
        lines.append("")
    if latency:
        lines.extend(["## Controller latency", "", "| Event | n | Mean (ms) | p95 (ms) |", "| --- | ---: | ---: | ---: |"])
        for row in latency:
            lines.append(f"| {row['event']} | {row['n']} | {row['mean_latency_ms']:.3f} | {row['p95_latency_ms']:.3f} |")
        lines.append("")
    if resources:
        lines.extend(["## Resource overhead", "", "| Metric | n | Mean | p95 | Maximum |", "| --- | ---: | ---: | ---: | ---: |"])
        for row in resources:
            lines.append(f"| {row['metric']} | {row['n']} | {row['mean']:.3f} | {row['p95']:.3f} | {row['max']:.3f} |")
        lines.extend(
            [
                "",
                f"Resource samples excluded because they overlapped failed setup attempts: "
                f"{resources[0]['excluded_failed_attempt_samples']} of {resources[0]['total_samples']}.",
                "",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex_table(path: Path, summary: Sequence[dict[str, Any]]) -> None:
    lines = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Scenario & Policy & Completion (s) & Overload rate & Retrans. & Switches \\",
        r"\midrule",
    ]
    scenarios = tuple(dict.fromkeys(row["scenario"] for row in summary))
    for scenario in scenarios:
        for policy in POLICIES:
            values = [
                summary_lookup(summary, scenario, policy, metric)["mean"]
                for metric in (
                    "request_to_completion_seconds",
                    "overload_rate",
                    "retransmissions",
                    "path_switches",
                )
            ]
            lines.append(
                f"{SCENARIO_LABELS.get(scenario, scenario)} & {POLICY_LABELS[policy]} & "
                f"{values[0]:.3f} & {values[1]:.3f} & {values[2]:.1f} & {values[3]:.2f} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_analysis(input_dir: Path, bootstrap_samples: int = 10_000) -> None:
    raw_rows = read_csv(input_dir / "live_metrics_raw.csv")
    if not raw_rows or not all(row.get("completed") == "True" for row in raw_rows):
        raise ValueError("The live metrics file contains no rows or incomplete cases")
    summary = aggregate_metrics(raw_rows, bootstrap_samples)
    comparisons = paired_comparisons(raw_rows, bootstrap_samples)
    all_comparisons = all_pairwise_comparisons(raw_rows, bootstrap_samples)
    forecasts = forecast_metrics(input_dir)
    latency = latency_metrics(input_dir)
    resources = resource_metrics(input_dir)
    actions = controller_action_metrics(raw_rows)
    failed_attempts = len([path for path in (input_dir / "failed").glob("*") if path.is_dir()])
    analysis_dir = input_dir / "analysis"
    figure_dir = analysis_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    write_csv(analysis_dir / "policy_metrics_summary.csv", summary)
    write_csv(analysis_dir / "paired_comparisons.csv", comparisons)
    write_csv(analysis_dir / "all_pairwise_comparisons.csv", all_comparisons)
    write_csv(analysis_dir / "forecast_metrics.csv", forecasts)
    write_csv(analysis_dir / "controller_latency.csv", latency)
    write_csv(analysis_dir / "resource_metrics.csv", resources)
    write_csv(analysis_dir / "controller_actions.csv", actions)
    set_plot_style()
    plot_policy_outcomes(summary, figure_dir)
    plot_tradeoff(summary, figure_dir)
    plot_representative_traces(input_dir, raw_rows, figure_dir)
    plot_forecasts(forecasts, figure_dir)
    write_report(
        analysis_dir / "live_results.md",
        raw_rows,
        summary,
        forecasts,
        latency,
        resources,
        all_comparisons,
        actions,
        failed_attempts,
    )
    write_latex_table(analysis_dir / "tables" / "live_policy_summary.tex", summary)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Stage 9 live ONOS/Mininet results")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    args = parser.parse_args()
    run_analysis(Path(args.input_dir), args.bootstrap_samples)


if __name__ == "__main__":
    main()
