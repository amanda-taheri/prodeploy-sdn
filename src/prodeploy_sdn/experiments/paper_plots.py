from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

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

LABELS = {
    "static": "Static",
    "reactive": "Reactive",
    "predictive_path": "Pred. path",
    "predictive_path_delay": "Pred. path + delay",
    "predictive_full": "Pred. full",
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

HATCHES = {
    "static": "//",
    "reactive": "\\\\",
    "predictive_path": "..",
    "predictive_path_delay": "xx",
    "predictive_full": "",
}

SCENARIO_LABELS = {
    "mixed": "Mixed workload",
    "burst_stress": "Burst-stress workload",
}


def create_paper_figures(
    dataset_path: str | Path,
    forecast_rows: Sequence[dict],
    raw_policy_rows: Sequence[dict],
    summary_rows: Sequence[dict],
    output_dir: str | Path,
    safe_utilization: float,
) -> None:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    _set_style()
    _plot_dataset_overview(Path(dataset_path), destination, safe_utilization)
    _plot_forecast_accuracy(forecast_rows, destination)
    _plot_network_safety(summary_rows, destination, safe_utilization)
    _plot_deployment_performance(summary_rows, destination)
    _plot_control_actions(summary_rows, destination)
    _plot_tradeoff(summary_rows, destination)
    _plot_outcome_distributions(raw_policy_rows, destination)


def _set_style() -> None:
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
            "grid.linewidth": 0.6,
            "figure.dpi": 120,
            "savefig.dpi": 300,
        }
    )


def _plot_dataset_overview(
    dataset_path: Path,
    destination: Path,
    safe_utilization: float,
) -> None:
    with dataset_path.open("r", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    timestamps = sorted({row["timestamp"] for row in rows})[:240]
    timestamp_index = {timestamp: index for index, timestamp in enumerate(timestamps)}
    series: dict[str, list[float]] = {}
    deployment_active = np.zeros(len(timestamps), dtype=bool)
    for row in rows:
        timestamp = row["timestamp"]
        if timestamp not in timestamp_index:
            continue
        index = timestamp_index[timestamp]
        path_id = row["path_id"]
        series.setdefault(path_id, [np.nan] * len(timestamps))[index] = (
            float(row["utilization_lag_0"]) * 2.0
        )
        deployment_active[index] |= float(row["artifact_size"]) > 0.0

    fig, axis = plt.subplots(figsize=(7.2, 3.1))
    path_colors = ["#4C78A8", "#E45756"]
    for color, (path_id, values) in zip(path_colors, sorted(series.items()), strict=False):
        axis.plot(values, label=path_id.title(), color=color, linewidth=1.4)
    for start, end in _active_intervals(deployment_active):
        axis.axvspan(start, end, color="#B279A2", alpha=0.14, linewidth=0)
    axis.axhline(
        safe_utilization,
        color="#444444",
        linestyle="--",
        linewidth=1.0,
        label="Safe limit",
    )
    axis.set_xlabel("Sample index (5 s interval)")
    axis.set_ylabel("Path utilization")
    axis.set_ylim(0.0, max(1.1, axis.get_ylim()[1]))
    axis.legend(ncol=3, frameon=False, loc="upper right")
    _save(fig, destination, "figure-1-dataset-overview")


def _plot_forecast_accuracy(rows: Sequence[dict], destination: Path) -> None:
    horizons = sorted(
        {int(row["horizon_seconds"]) for row in rows if int(row["horizon_step"]) > 0}
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharex=True)
    width = 0.36
    positions = np.arange(len(horizons))
    modes = (("blocked", "Blocked", "#4C78A8", "//"), ("prequential", "Prequential", "#E45756", ""))
    for axis, metric, ylabel in zip(
        axes,
        ("mae", "rmse"),
        ("Mean absolute error", "Root mean squared error"),
        strict=True,
    ):
        for mode_index, (mode, label, color, hatch) in enumerate(modes):
            values = [
                float(
                    next(
                        row[metric]
                        for row in rows
                        if row["mode"] == mode and int(row["horizon_seconds"]) == horizon
                    )
                )
                for horizon in horizons
            ]
            offset = (mode_index - 0.5) * width
            axis.bar(
                positions + offset,
                values,
                width=width,
                label=label,
                color=color,
                edgecolor="#333333",
                linewidth=0.5,
                hatch=hatch,
            )
        axis.set_xlabel("Forecast horizon (s)")
        axis.set_ylabel(ylabel)
        axis.set_xticks(positions, [str(value) for value in horizons])
    axes[0].legend(frameon=False)
    _save(fig, destination, "figure-2-forecast-accuracy")


def _plot_network_safety(
    summary_rows: Sequence[dict],
    destination: Path,
    safe_utilization: float,
) -> None:
    scenarios = _scenarios(summary_rows)
    fig, axes = plt.subplots(len(scenarios), 2, figsize=(7.2, 2.7 * len(scenarios)), squeeze=False)
    for row_index, scenario in enumerate(scenarios):
        _point_interval_plot(
            axes[row_index, 0],
            summary_rows,
            scenario,
            "overload_rate",
            "Safe-limit violation rate",
            percent=True,
        )
        _point_interval_plot(
            axes[row_index, 1],
            summary_rows,
            scenario,
            "p95_peak_utilization",
            "p95 peak utilization",
        )
        axes[row_index, 0].set_title(SCENARIO_LABELS[scenario])
        axes[row_index, 1].set_title(SCENARIO_LABELS[scenario])
        axes[row_index, 1].axhline(
            safe_utilization,
            color="#444444",
            linestyle="--",
            linewidth=1.0,
            label="Safe limit",
        )
        axes[row_index, 1].legend(frameon=False, loc="upper left")
    _save(fig, destination, "figure-3-network-safety")


def _plot_deployment_performance(rows: Sequence[dict], destination: Path) -> None:
    scenarios = _scenarios(rows)
    fig, axes = plt.subplots(len(scenarios), 2, figsize=(7.2, 2.7 * len(scenarios)), squeeze=False)
    for row_index, scenario in enumerate(scenarios):
        _point_interval_plot(
            axes[row_index, 0],
            rows,
            scenario,
            "mean_completion_seconds",
            "Mean completion time (s)",
        )
        _point_interval_plot(
            axes[row_index, 1],
            rows,
            scenario,
            "deadline_miss_rate",
            "Deadline-miss rate",
            percent=True,
        )
        axes[row_index, 0].set_title(SCENARIO_LABELS[scenario])
        axes[row_index, 1].set_title(SCENARIO_LABELS[scenario])
    _save(fig, destination, "figure-4-deployment-performance")


def _plot_control_actions(rows: Sequence[dict], destination: Path) -> None:
    scenarios = _scenarios(rows)
    fig, axes = plt.subplots(len(scenarios), 3, figsize=(8.0, 2.7 * len(scenarios)), squeeze=False)
    metrics = (
        ("path_switches", "Path switches"),
        ("deferred_deployments", "Deferred deployments"),
        ("reduced_parallelism_deployments", "Parallelism reductions"),
    )
    for row_index, scenario in enumerate(scenarios):
        for axis, (metric, ylabel) in zip(axes[row_index], metrics, strict=True):
            values = [
                _summary(rows, scenario, policy, metric)["mean"] for policy in POLICIES
            ]
            bars = axis.bar(
                np.arange(len(POLICIES)),
                values,
                color=[COLORS[policy] for policy in POLICIES],
                edgecolor="#333333",
                linewidth=0.5,
            )
            for bar, policy in zip(bars, POLICIES, strict=True):
                bar.set_hatch(HATCHES[policy])
            axis.set_title(SCENARIO_LABELS[scenario])
            axis.set_ylabel(ylabel)
            axis.set_xticks(
                np.arange(len(POLICIES)),
                [SHORT_LABELS[policy] for policy in POLICIES],
            )
            axis.tick_params(axis="x", rotation=20)
            for label in axis.get_xticklabels():
                label.set_horizontalalignment("right")
            if max(values, default=0.0) == 0.0:
                axis.set_ylim(0.0, 1.0)
    _save(fig, destination, "figure-5-control-actions")


def _plot_tradeoff(rows: Sequence[dict], destination: Path) -> None:
    scenarios = _scenarios(rows)
    fig, axes = plt.subplots(1, len(scenarios), figsize=(7.2, 3.2), squeeze=False)
    for axis, scenario in zip(axes[0], scenarios, strict=True):
        for policy in POLICIES:
            completion = _summary(rows, scenario, policy, "mean_completion_seconds")
            overload = _summary(rows, scenario, policy, "overload_rate")
            axis.errorbar(
                completion["mean"],
                overload["mean"],
                xerr=np.asarray(
                    [[completion["mean"] - completion["ci95_low"]], [completion["ci95_high"] - completion["mean"]]]
                ),
                yerr=np.asarray(
                    [[overload["mean"] - overload["ci95_low"]], [overload["ci95_high"] - overload["mean"]]]
                ),
                fmt="o",
                color=COLORS[policy],
                capsize=2.5,
                markersize=5.5,
                label=LABELS[policy],
            )
        axis.set_title(SCENARIO_LABELS[scenario])
        axis.set_xlabel("Mean completion time (s)")
        axis.set_ylabel("Safe-limit violation rate")
        axis.legend(frameon=False, loc="best")
    _save(fig, destination, "figure-6-safety-speed-tradeoff")


def _plot_outcome_distributions(rows: Sequence[dict], destination: Path) -> None:
    scenarios = _scenarios(rows)
    fig, axes = plt.subplots(len(scenarios), 3, figsize=(8.0, 2.8 * len(scenarios)), squeeze=False)
    metrics = (
        ("mean_completion_seconds", "Completion time (s)"),
        ("overload_rate", "Violation rate"),
        ("path_switches", "Path switches"),
    )
    for row_index, scenario in enumerate(scenarios):
        for axis, (metric, ylabel) in zip(axes[row_index], metrics, strict=True):
            data = [
                [
                    float(row[metric])
                    for row in rows
                    if row["scenario"] == scenario and row["policy"] == policy
                ]
                for policy in POLICIES
            ]
            boxplot = axis.boxplot(
                data,
                tick_labels=[SHORT_LABELS[policy] for policy in POLICIES],
                patch_artist=True,
                widths=0.65,
                showfliers=True,
                medianprops={"color": "#222222", "linewidth": 1.2},
                whiskerprops={"linewidth": 0.8},
                capprops={"linewidth": 0.8},
            )
            for patch, policy in zip(boxplot["boxes"], POLICIES, strict=True):
                patch.set_facecolor(COLORS[policy])
                patch.set_alpha(0.75)
                patch.set_hatch(HATCHES[policy])
                patch.set_edgecolor("#333333")
            axis.set_title(SCENARIO_LABELS[scenario])
            axis.set_ylabel(ylabel)
            axis.tick_params(axis="x", rotation=20)
            for label in axis.get_xticklabels():
                label.set_horizontalalignment("right")
    _save(fig, destination, "figure-7-outcome-distributions")


def _point_interval_plot(
    axis,
    rows: Sequence[dict],
    scenario: str,
    metric: str,
    ylabel: str,
    percent: bool = False,
) -> None:
    positions = np.arange(len(POLICIES))
    for position, policy in zip(positions, POLICIES, strict=True):
        row = _summary(rows, scenario, policy, metric)
        scale = 100.0 if percent else 1.0
        mean = row["mean"] * scale
        low = row["ci95_low"] * scale
        high = row["ci95_high"] * scale
        axis.errorbar(
            position,
            mean,
            yerr=np.asarray([[mean - low], [high - mean]]),
            fmt="o",
            color=COLORS[policy],
            capsize=3,
            markersize=5.5,
        )
    axis.set_ylabel(f"{ylabel} (%)" if percent else ylabel)
    axis.set_xticks(positions, [LABELS[policy] for policy in POLICIES])
    axis.tick_params(axis="x", rotation=35)


def _summary(rows: Sequence[dict], scenario: str, policy: str, metric: str) -> dict:
    row = next(
        item
        for item in rows
        if item["scenario"] == scenario
        and item["policy"] == policy
        and item["metric"] == metric
    )
    return {key: float(value) if key in {"mean", "ci95_low", "ci95_high"} else value for key, value in row.items()}


def _scenarios(rows: Sequence[dict]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(str(row["scenario"]) for row in rows))


def _active_intervals(values: np.ndarray) -> list[tuple[int, int]]:
    intervals: list[tuple[int, int]] = []
    start: int | None = None
    for index, active in enumerate(values):
        if active and start is None:
            start = index
        if not active and start is not None:
            intervals.append((start, index - 1))
            start = None
    if start is not None:
        intervals.append((start, len(values) - 1))
    return intervals


def _save(fig, destination: Path, stem: str) -> None:
    fig.tight_layout(pad=0.8)
    fig.savefig(destination / f"{stem}.png", bbox_inches="tight", dpi=300)
    fig.savefig(destination / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)
