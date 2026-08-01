from __future__ import annotations

import argparse
import csv
import json
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from prodeploy_sdn.config import AppConfig, load_config
from prodeploy_sdn.data.evaluation import prequential_test_then_learn, regression_metrics
from prodeploy_sdn.data.features import FeatureEncoder
from prodeploy_sdn.models.baselines import (
    OnlineRidgeRegressor,
    moving_average_prediction,
    persistence_prediction,
)
from prodeploy_sdn.models.online_pelm import OnlineParallelELMRegressor


MODEL_LABELS = {
    "persistence": "Persistence",
    "moving_average": "Moving average",
    "linear_frozen": "Linear regression",
    "linear_online": "Online linear regression",
    "online_pelm": "Online P-ELM",
    "online_pelm_logged": "Logged P-ELM",
    "online_pelm_replay": "Continuous-replay P-ELM",
}


@dataclass(frozen=True)
class PredictionSet:
    dataset: str
    model: str
    targets: np.ndarray
    predictions: np.ndarray
    groups: np.ndarray
    active_intent: np.ndarray
    horizon_steps: tuple[int, ...]
    interval_seconds: float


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


def build_pelm(config: AppConfig, encoder: FeatureEncoder) -> OnlineParallelELMRegressor:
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


def build_pelm_with_output_size(
    config: AppConfig,
    encoder: FeatureEncoder,
    output_size: int,
) -> OnlineParallelELMRegressor:
    settings = config.model
    return OnlineParallelELMRegressor(
        input_size=encoder.size,
        hidden_size=settings.hidden_size,
        output_size=output_size,
        workers=settings.workers,
        knowledge_base_size=settings.knowledge_base_size,
        ridge=settings.ridge,
        recency_decay=settings.recency_decay,
        under_prediction_weight=settings.under_prediction_weight,
        random_state=settings.random_state,
    )


def load_training_data(
    dataset_path: Path,
    config: AppConfig,
) -> tuple[list[dict[str, str]], np.ndarray, np.ndarray, np.ndarray, FeatureEncoder]:
    rows = read_csv(dataset_path)
    rows.sort(key=lambda row: (row["timestamp"], row["path_id"]))
    encoder = FeatureEncoder(config.telemetry.lag_steps)
    target_names = tuple(
        f"utilization_h{step}" for step in config.telemetry.horizon_steps
    )
    features = np.asarray(
        [[float(row[name]) for name in encoder.names] for row in rows],
        dtype=float,
    )
    targets = np.asarray(
        [[float(row[name]) for name in target_names] for row in rows],
        dtype=float,
    )
    groups = np.asarray([row["timestamp"] for row in rows])
    return rows, features, targets, groups, encoder


def complete_group_end(groups: np.ndarray, end: int, limit: int) -> int:
    if end <= 0 or end >= limit:
        return end
    while end < limit and groups[end] == groups[end - 1]:
        end += 1
    return end


def online_ridge_predictions(
    model: OnlineRidgeRegressor,
    features: np.ndarray,
    targets: np.ndarray,
    groups: np.ndarray,
    start: int,
    batch_size: int,
) -> np.ndarray:
    predictions: list[np.ndarray] = []
    cursor = start
    while cursor < len(features):
        end = complete_group_end(groups, min(len(features), cursor + batch_size), len(features))
        current_x = features[cursor:end]
        current_y = targets[cursor:end]

        # The batch is scored before it updates the expanding linear model.
        predictions.append(model.predict(current_x))
        model.partial_fit(current_x, current_y)
        cursor = end
    return np.vstack(predictions)


def train_pelm_chronologically(
    model: OnlineParallelELMRegressor,
    features: np.ndarray,
    targets: np.ndarray,
    groups: np.ndarray,
    batch_size: int = 32,
) -> None:
    previous_batch: tuple[np.ndarray, np.ndarray] | None = None
    cursor = 0
    while cursor < len(features):
        end = complete_group_end(groups, min(len(features), cursor + batch_size), len(features))
        current = (features[cursor:end], targets[cursor:end])
        model.learn_batch(*current, validation=previous_batch)
        previous_batch = current
        cursor = end


def continuous_live_predictions(
    model: OnlineParallelELMRegressor,
    linear: OnlineRidgeRegressor,
    feature_batches: Sequence[np.ndarray],
    target_batches: Sequence[np.ndarray],
    update_batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray, int]:
    pelm_predictions: list[np.ndarray] = []
    linear_predictions: list[np.ndarray] = []
    pending_features: list[np.ndarray] = []
    pending_targets: list[np.ndarray] = []
    validation_window: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=3)
    updates = 0

    for features, targets in zip(feature_batches, target_batches, strict=True):
        pelm_predictions.append(model.predict(features))
        linear_predictions.append(linear.predict(features))
        pending_features.append(features)
        pending_targets.append(targets)

        while sum(len(batch) for batch in pending_features) >= update_batch_size:
            combined_x = np.vstack(pending_features)
            combined_y = np.vstack(pending_targets)
            current_x = combined_x[:update_batch_size]
            current_y = combined_y[:update_batch_size]
            remaining_x = combined_x[update_batch_size:]
            remaining_y = combined_y[update_batch_size:]
            pending_features = [remaining_x] if len(remaining_x) else []
            pending_targets = [remaining_y] if len(remaining_y) else []

            validation = validation_window[-1] if validation_window else None
            model.learn_batch(current_x, current_y, validation=validation)
            linear.partial_fit(current_x, current_y)
            validation_window.append((current_x, current_y))
            updates += 1

    return np.vstack(pelm_predictions), np.vstack(linear_predictions), updates


def synthetic_prediction_sets(
    rows: Sequence[dict[str, str]],
    features: np.ndarray,
    targets: np.ndarray,
    groups: np.ndarray,
    encoder: FeatureEncoder,
    config: AppConfig,
    warmup_rows: int,
    batch_size: int,
) -> list[PredictionSet]:
    warmup_end = complete_group_end(groups, warmup_rows, len(features))
    pelm_result = prequential_test_then_learn(
        build_pelm(config, encoder),
        features,
        targets,
        warmup_rows=warmup_rows,
        batch_size=batch_size,
        groups=groups,
    )
    evaluation_rows = rows[warmup_end:]
    evaluation_features = features[warmup_end:]
    evaluation_targets = targets[warmup_end:]
    evaluation_groups = groups[warmup_end:]
    active = np.asarray([float(row["artifact_size"]) > 0.0 for row in evaluation_rows])
    lag_indexes = tuple(
        encoder.names.index(f"utilization_lag_{lag}") for lag in encoder.lag_steps
    )

    frozen_linear = OnlineRidgeRegressor(
        input_size=encoder.size,
        output_size=targets.shape[1],
        ridge=config.model.ridge,
    )
    frozen_linear.fit(features[:warmup_end], targets[:warmup_end])

    online_linear = frozen_linear.clone()
    online_prediction = online_ridge_predictions(
        online_linear,
        features,
        targets,
        groups,
        start=warmup_end,
        batch_size=batch_size,
    )
    predictions = {
        "persistence": persistence_prediction(evaluation_features, targets.shape[1]),
        "moving_average": moving_average_prediction(
            evaluation_features,
            lag_indexes,
            targets.shape[1],
        ),
        "linear_frozen": frozen_linear.predict(evaluation_features),
        "linear_online": online_prediction,
        "online_pelm": pelm_result.predictions,
    }
    if len(pelm_result.targets) != len(evaluation_targets):
        raise ValueError("P-ELM evaluation rows do not match the shared baseline window")
    return [
        PredictionSet(
            dataset="synthetic_prequential",
            model=model,
            targets=evaluation_targets,
            predictions=np.clip(prediction, 0.0, 2.0),
            groups=evaluation_groups,
            active_intent=active,
            horizon_steps=config.telemetry.horizon_steps,
            interval_seconds=config.telemetry.sample_interval_seconds,
        )
        for model, prediction in predictions.items()
    ]


def live_prediction_sets(
    live_results_dir: Path,
    training_rows: Sequence[dict[str, str]],
    training_features: np.ndarray,
    encoder: FeatureEncoder,
    config: AppConfig,
) -> list[PredictionSet]:
    target_steps = (1, 2, 3)
    target_names = tuple(f"utilization_h{step}" for step in target_steps)
    training_targets = np.asarray(
        [[float(row[name]) for name in target_names] for row in training_rows],
        dtype=float,
    )
    linear = OnlineRidgeRegressor(
        input_size=encoder.size,
        output_size=len(target_steps),
        ridge=config.model.ridge,
    )
    linear.fit(training_features, training_targets)
    lag_indexes = tuple(
        encoder.names.index(f"utilization_lag_{lag}") for lag in encoder.lag_steps
    )

    grouped_targets: list[np.ndarray] = []
    grouped_active: list[np.ndarray] = []
    grouped_cases: list[np.ndarray] = []
    predictions: dict[str, list[np.ndarray]] = {
        "persistence": [],
        "moving_average": [],
        "linear_frozen": [],
        "online_pelm_logged": [],
    }
    case_payloads = []
    for dataset_path in (live_results_dir / "raw").glob("*/live_dataset.csv"):
        case_id = dataset_path.parent.name
        evaluation_path = dataset_path.with_name("prequential.jsonl")
        if not evaluation_path.is_file():
            continue
        rows = read_csv(dataset_path)
        with evaluation_path.open("r", encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream if line.strip()]
        if len(rows) != len(records):
            raise ValueError(f"Live rows and P-ELM records differ for {case_id}")
        features = np.asarray(
            [[float(row[name]) for name in encoder.names] for row in rows],
            dtype=float,
        )
        targets = np.asarray(
            [[float(row[name]) for name in target_names] for row in rows],
            dtype=float,
        )
        pelm_prediction = np.asarray([record["prediction"] for record in records], dtype=float)
        for row, record in zip(rows, records, strict=True):
            if row["timestamp"] != record["timestamp"] or row["path_id"] != record["path_id"]:
                raise ValueError(f"Live evaluation order differs for {case_id}")

        case_payloads.append(
            (
                rows[0]["timestamp"],
                case_id,
                rows,
                features,
                targets,
                pelm_prediction,
            )
        )

    case_payloads.sort(key=lambda item: item[0])
    continuous_feature_batches: list[np.ndarray] = []
    continuous_target_batches: list[np.ndarray] = []
    for _, case_id, rows, features, targets, pelm_prediction in case_payloads:
        grouped_targets.append(targets)
        grouped_active.append(
            np.asarray([float(row["artifact_size"]) > 0.0 for row in rows])
        )
        grouped_cases.append(np.asarray([case_id] * len(rows)))
        predictions["persistence"].append(
            persistence_prediction(features, len(target_steps))
        )
        predictions["moving_average"].append(
            moving_average_prediction(features, lag_indexes, len(target_steps))
        )
        predictions["linear_frozen"].append(np.clip(linear.predict(features), 0.0, 2.0))
        predictions["online_pelm_logged"].append(np.clip(pelm_prediction, 0.0, 2.0))

        timestamps = np.asarray([row["timestamp"] for row in rows])
        cursor = 0
        while cursor < len(rows):
            end = cursor + 1
            while end < len(rows) and timestamps[end] == timestamps[cursor]:
                end += 1
            continuous_feature_batches.append(features[cursor:end])
            continuous_target_batches.append(targets[cursor:end])
            cursor = end

    if not grouped_targets:
        raise FileNotFoundError(f"No live evaluation rows found under {live_results_dir}")
    all_targets = np.vstack(grouped_targets)
    all_active = np.concatenate(grouped_active)
    all_cases = np.concatenate(grouped_cases)

    continuous_pelm = build_pelm_with_output_size(config, encoder, len(target_steps))
    train_pelm_chronologically(
        continuous_pelm,
        training_features,
        training_targets,
        np.asarray([row["timestamp"] for row in training_rows]),
    )
    continuous_linear = linear.clone()
    pelm_replay, linear_replay, _ = continuous_live_predictions(
        continuous_pelm,
        continuous_linear,
        continuous_feature_batches,
        continuous_target_batches,
    )
    predictions["online_pelm_replay"] = [np.clip(pelm_replay, 0.0, 2.0)]
    predictions["linear_online"] = [np.clip(linear_replay, 0.0, 2.0)]
    return [
        PredictionSet(
            dataset="live_replay",
            model=model,
            targets=all_targets,
            predictions=np.vstack(model_predictions),
            groups=all_cases,
            active_intent=all_active,
            horizon_steps=target_steps,
            interval_seconds=5.0,
        )
        for model, model_predictions in predictions.items()
    ]


def metric_rows(prediction_sets: Sequence[PredictionSet]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in prediction_sets:
        for subset, mask in (
            ("all", np.ones(len(item.targets), dtype=bool)),
            ("active_intent", item.active_intent),
        ):
            if not np.any(mask):
                continue
            overall = regression_metrics(item.targets[mask], item.predictions[mask])
            rows.append(
                {
                    "dataset": item.dataset,
                    "subset": subset,
                    "model": item.model,
                    "model_label": MODEL_LABELS[item.model],
                    "horizon_step": 0,
                    "horizon_seconds": 0.0,
                    "rows_evaluated": int(np.count_nonzero(mask)),
                    **asdict(overall),
                }
            )
            for index, step in enumerate(item.horizon_steps):
                metrics = regression_metrics(
                    item.targets[mask, index],
                    item.predictions[mask, index],
                )
                rows.append(
                    {
                        "dataset": item.dataset,
                        "subset": subset,
                        "model": item.model,
                        "model_label": MODEL_LABELS[item.model],
                        "horizon_step": step,
                        "horizon_seconds": step * item.interval_seconds,
                        "rows_evaluated": int(np.count_nonzero(mask)),
                        **asdict(metrics),
                    }
                )
    return rows


def bootstrap_interval(values: np.ndarray, seed: int, samples: int = 10_000) -> tuple[float, float]:
    if len(values) == 1:
        return float(values[0]), float(values[0])
    rng = np.random.default_rng(seed)
    indexes = rng.integers(0, len(values), size=(samples, len(values)))
    means = np.mean(values[indexes], axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summary_rows(prediction_sets: Sequence[PredictionSet]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item_index, item in enumerate(prediction_sets):
        for subset, mask in (
            ("all", np.ones(len(item.targets), dtype=bool)),
            ("active_intent", item.active_intent),
        ):
            if not np.any(mask):
                continue
            row_error = np.mean(np.abs(item.targets - item.predictions), axis=1)
            selected_groups = item.groups[mask]
            selected_error = row_error[mask]
            group_values = np.asarray(
                [
                    float(np.mean(selected_error[selected_groups == group]))
                    for group in dict.fromkeys(selected_groups.tolist())
                ],
                dtype=float,
            )
            low, high = bootstrap_interval(group_values, seed=2026 + item_index * 7)
            rows.append(
                {
                    "dataset": item.dataset,
                    "subset": subset,
                    "model": item.model,
                    "model_label": MODEL_LABELS[item.model],
                    "rows_evaluated": int(np.count_nonzero(mask)),
                    "independent_units": len(group_values),
                    "mae": float(np.mean(group_values)),
                    "ci95_low": low,
                    "ci95_high": high,
                }
            )
    return rows


def write_report(path: Path, summaries: Sequence[dict[str, Any]]) -> None:
    lines = [
        "# Forecast model comparison",
        "",
        "All models use the same chronological feature rows. The synthetic online models "
        "score each batch before learning from it. Live logged P-ELM predictions are the "
        "original controller outputs. Continuous-replay P-ELM and online linear regression "
        "carry 16-row test-then-learn updates across the recorded live case sequence; these "
        "replay models did not control the executed flows. The frozen linear model is fitted "
        "only on the disclosed synthetic training set. Predictions are bounded to the "
        "controller's [0, 2] utilization "
        "domain. Confidence intervals resample timestamps for synthetic data and "
        "complete cases for live data.",
        "",
    ]
    for dataset in ("synthetic_prequential", "live_replay"):
        lines.extend(
            [
                f"## {dataset.replace('_', ' ').title()}",
                "",
                "| Subset | Model | Rows | Units | MAE | 95% CI |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in summaries:
            if row["dataset"] != dataset:
                continue
            lines.append(
                f"| {row['subset']} | {row['model_label']} | {row['rows_evaluated']} | "
                f"{row['independent_units']} | {row['mae']:.4f} | "
                f"[{row['ci95_low']:.4f}, {row['ci95_high']:.4f}] |"
            )
        lines.append("")

    for dataset in ("synthetic_prequential", "live_replay"):
        all_rows = [
            row for row in summaries
            if row["dataset"] == dataset and row["subset"] == "all"
        ]
        if not all_rows:
            continue
        best = min(all_rows, key=lambda row: row["mae"])
        pelm_key = "online_pelm" if dataset == "synthetic_prequential" else "online_pelm_replay"
        pelm = next(row for row in all_rows if row["model"] == pelm_key)
        relation = (
            "equal to"
            if np.isclose(pelm["mae"], best["mae"])
            else "lower than" if pelm["mae"] < best["mae"] else "higher than"
        )
        lines.append(
            f"For {dataset.replace('_', ' ')}, {best['model_label']} had the lowest overall "
            f"MAE ({best['mae']:.4f}); {pelm['model_label']} was {pelm['mae']:.4f}, "
            f"which is {relation} the best result."
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_comparison(
    config_path: Path,
    training_dataset: Path,
    live_results_dir: Path,
    output_dir: Path,
    warmup_rows: int = 128,
    batch_size: int = 16,
) -> dict[str, int]:
    config = load_config(config_path)
    rows, features, targets, groups, encoder = load_training_data(training_dataset, config)
    sets = synthetic_prediction_sets(
        rows,
        features,
        targets,
        groups,
        encoder,
        config,
        warmup_rows,
        batch_size,
    )
    sets.extend(
        live_prediction_sets(
            live_results_dir,
            rows,
            features,
            encoder,
            config,
        )
    )
    metrics = metric_rows(sets)
    summaries = summary_rows(sets)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "forecast_model_metrics.csv", metrics)
    write_csv(output_dir / "forecast_model_summary.csv", summaries)
    write_report(output_dir / "forecast_model_comparison.md", summaries)
    return {
        "prediction_sets": len(sets),
        "metric_rows": len(metrics),
        "summary_rows": len(summaries),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare P-ELM with simple traffic forecasters")
    parser.add_argument("--config", default="config/paper.json")
    parser.add_argument("--training-dataset", default="data/paper/synthetic_train.csv")
    parser.add_argument("--live-results", default="results/stage9-live-final-v3")
    parser.add_argument(
        "--output-dir",
        default="results/stage9-live-final-v3/analysis/model-comparison",
    )
    parser.add_argument("--warmup-rows", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    result = run_comparison(
        Path(args.config),
        Path(args.training_dataset),
        Path(args.live_results),
        Path(args.output_dir),
        warmup_rows=args.warmup_rows,
        batch_size=args.batch_size,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
