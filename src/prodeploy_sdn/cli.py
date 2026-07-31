from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path

import numpy as np

from prodeploy_sdn.config import AppConfig, load_config
from prodeploy_sdn.controllers.predictive import PredictiveController
from prodeploy_sdn.controllers.reactive import ReactiveController
from prodeploy_sdn.data.dataset import CsvDatasetWriter, StreamingDatasetBuilder
from prodeploy_sdn.data.evaluation import blocked_train_test, prequential_test_then_learn
from prodeploy_sdn.data.features import FeatureEncoder
from prodeploy_sdn.domain import DeploymentIntent
from prodeploy_sdn.experiments.synthetic_benchmark import run_synthetic_benchmark
from prodeploy_sdn.models.online_pelm import OnlineParallelELMRegressor
from prodeploy_sdn.pipeline.gate import DeploymentGateService
from prodeploy_sdn.pipeline.learning import OnlineLearningCoordinator
from prodeploy_sdn.pipeline.server import serve
from prodeploy_sdn.sdn.flow_manager import OnosFlowManager
from prodeploy_sdn.telemetry.collector import OnosTelemetryCollector
from prodeploy_sdn.telemetry.onos import OnosClient
from prodeploy_sdn.telemetry.probes import ProbeFileStore
from prodeploy_sdn.traffic.synthetic import SyntheticNetwork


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


def build_live_service(
    config: AppConfig,
    model_path: Path | None,
    dataset_path: Path,
) -> tuple[DeploymentGateService, OnlineParallelELMRegressor]:
    encoder = FeatureEncoder(config.telemetry.lag_steps)
    model = (
        OnlineParallelELMRegressor.load(model_path)
        if model_path and model_path.exists()
        else build_model(config, encoder)
    )
    if model.input_size != encoder.size:
        raise ValueError("Stored model input size does not match the configured feature schema")
    if model.output_size != len(config.telemetry.horizon_steps):
        raise ValueError("Stored model output size does not match the configured horizons")
    client = OnosClient(config.onos)
    collector = OnosTelemetryCollector(
        client=client,
        paths=config.paths,
        sample_interval_seconds=config.telemetry.sample_interval_seconds,
        probe_store=ProbeFileStore("run/probes.json"),
    )
    flow_manager = OnosFlowManager(client, config.paths)
    dataset_builder = StreamingDatasetBuilder(
        encoder=encoder,
        horizon_steps=config.telemetry.horizon_steps,
        history_size=config.telemetry.history_size,
    )
    learning = OnlineLearningCoordinator(
        model=model,
        dataset_builder=dataset_builder,
        dataset_writer=CsvDatasetWriter(dataset_path, dataset_builder.columns),
        evaluation_log="run/prequential.jsonl",
    )
    controller_settings = config.controller
    controller = PredictiveController(
        model=model,
        encoder=encoder,
        horizon_steps=config.telemetry.horizon_steps,
        sample_interval_seconds=config.telemetry.sample_interval_seconds,
        history_size=config.telemetry.history_size,
        safe_utilization=controller_settings.safe_utilization,
        uncertainty_multiplier=controller_settings.uncertainty_multiplier,
        max_defer_seconds=controller_settings.max_defer_seconds,
        switch_cost=controller_settings.switch_cost,
        defer_cost_per_second=controller_settings.defer_cost_per_second,
        rollout_reduction_cost=controller_settings.rollout_reduction_cost,
        deadline_penalty_weight=controller_settings.deadline_penalty_weight,
    )
    return DeploymentGateService(collector, controller, flow_manager, learning), model


def synthetic_dataset(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists: {output}. Use --overwrite to replace it.")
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
        random_state=args.seed,
    )
    rng = np.random.default_rng(args.seed)
    path_ids = [path.path_id for path in config.paths]
    rows_written = 0

    for step in range(args.samples):
        if network.active_path_id is None and step % 23 == 4:
            size_mb = int(rng.choice([25, 50, 100, 250]))
            replicas = int(rng.choice([1, 2, 4, 8]))
            parallelism = int(rng.choice([1, 2, 4]))
            intent = DeploymentIntent(
                deployment_id=f"synthetic-{step:05d}",
                artifact_bytes=size_mb * 1024 * 1024,
                replicas=replicas,
                parallelism=min(parallelism, replicas),
                source_host="h1",
                target_hosts=tuple(f"node-{index}" for index in range(replicas)),
                rollout=str(rng.choice(["rolling", "canary", "full"])),
                requested_at=network.timestamp,
            )
            network.start_deployment(intent, path_ids[(step // 23) % len(path_ids)])

        current_intent = network.active_intent
        current_path = network.active_path_id
        snapshots = network.advance()
        rows = builder.add(snapshots, current_intent, deployment_path_id=current_path)
        rows_written += writer.append(rows)

    print(json.dumps({"output": str(output), "rows": rows_written}, indent=2))


def load_dataset(path: str | Path, encoder: FeatureEncoder, targets: tuple[str, ...]):
    with Path(path).open("r", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    rows.sort(key=lambda row: (row["timestamp"], row["path_id"]))
    x = np.asarray([[float(row[name]) for name in encoder.names] for row in rows])
    y = np.asarray([[float(row[name]) for name in targets] for row in rows])
    groups = np.asarray([row["timestamp"] for row in rows])
    return x, y, groups


def evaluate(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    encoder = FeatureEncoder(config.telemetry.lag_steps)
    targets = tuple(f"utilization_h{step}" for step in config.telemetry.horizon_steps)
    x, y, groups = load_dataset(args.dataset, encoder, targets)
    model = build_model(config, encoder)
    if args.mode == "blocked":
        result = blocked_train_test(
            model,
            x,
            y,
            train_fraction=args.train_fraction,
            groups=groups,
        )
    else:
        result = prequential_test_then_learn(
            model,
            x,
            y,
            warmup_rows=args.warmup_rows,
            groups=groups,
        )

    if args.model_output:
        model.save(args.model_output)
    print(json.dumps(result.metrics.__dict__, indent=2))


def benchmark(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    encoder = FeatureEncoder(config.telemetry.lag_steps)
    targets = tuple(f"utilization_h{step}" for step in config.telemetry.horizon_steps)
    x, y, groups = load_dataset(args.dataset, encoder, targets)
    model = build_model(config, encoder)

    previous_batch = None
    # Training stays chronological; each reliability batch comes from the past.
    start = 0
    while start < len(x):
        end = min(len(x), start + args.batch_size)
        while end < len(x) and groups[end] == groups[end - 1]:
            end += 1
        current = (x[start:end], y[start:end])
        model.learn_batch(*current, validation=previous_batch)
        previous_batch = current
        start = end

    reports = run_synthetic_benchmark(
        config=config,
        model=model,
        deployments=args.deployments,
        random_state=args.seed,
    )
    print(json.dumps({report.policy: report.to_dict() for report in reports}, indent=2))


def paper_suite(args: argparse.Namespace) -> None:
    # Matplotlib remains an optional dependency for non-paper commands.
    from prodeploy_sdn.experiments.paper_suite import run_paper_suite

    config = load_config(args.config)
    seeds = tuple(range(args.seed_start, args.seed_start + args.seeds))
    manifest = run_paper_suite(
        config=config,
        config_path=args.config,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        dataset_samples=args.samples,
        dataset_seed=args.dataset_seed,
        benchmark_seeds=seeds,
        deployments_per_seed=args.deployments,
        batch_size=args.batch_size,
        bootstrap_samples=args.bootstrap_samples,
        benchmark_scenarios=tuple(args.scenarios),
        overwrite=args.overwrite,
    )
    print(json.dumps(manifest, indent=2))


def run_server(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    model_path = Path(args.model) if args.model else None
    service, model = build_live_service(config, model_path, Path(args.dataset))

    def save_model() -> None:
        if args.save_model and model.is_ready:
            model.save(args.save_model)

    serve(
        service=service,
        host=args.host,
        port=args.port,
        interval_seconds=config.telemetry.sample_interval_seconds,
        on_shutdown=save_model,
    )


def collect(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    service, model = build_live_service(config, None, Path(args.dataset))
    rows_written = 0
    for round_number in range(args.rounds):
        rows_written += service.telemetry_tick()
        print(
            json.dumps(
                {
                    "round": round_number + 1,
                    "rows_written": rows_written,
                    "model_ready": model.is_ready,
                }
            )
        )
        if round_number + 1 < args.rounds:
            time.sleep(config.telemetry.sample_interval_seconds)

    if args.save_model and model.is_ready:
        model.save(args.save_model)


def reactive(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    client = OnosClient(config.onos)
    collector = OnosTelemetryCollector(
        client,
        config.paths,
        config.telemetry.sample_interval_seconds,
    )
    flows = OnosFlowManager(client, config.paths)
    settings = config.controller
    controller = ReactiveController(
        safe_utilization=settings.safe_utilization,
        switch_margin=settings.switch_margin,
        cooldown_seconds=settings.cooldown_seconds,
    )
    for _ in range(args.rounds):
        decision = controller.choose(collector.collect())
        if decision.should_switch:
            flows.switch_path(decision.path_id)
        print(json.dumps(decision.__dict__))
        if args.rounds > 1:
            time.sleep(config.telemetry.sample_interval_seconds)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="prodeploy")
    parser.add_argument("--config", default="config/default.json")
    subparsers = parser.add_subparsers(dest="command", required=True)

    synthetic = subparsers.add_parser("synthetic-dataset")
    synthetic.add_argument("--samples", type=int, default=600)
    synthetic.add_argument("--seed", type=int, default=42)
    synthetic.add_argument("--output", default="data/collected/synthetic.csv")
    synthetic.add_argument("--overwrite", action="store_true")
    synthetic.set_defaults(handler=synthetic_dataset)

    evaluation = subparsers.add_parser("evaluate")
    evaluation.add_argument("--dataset", required=True)
    evaluation.add_argument("--mode", choices=["blocked", "prequential"], default="blocked")
    evaluation.add_argument("--train-fraction", type=float, default=0.7)
    evaluation.add_argument("--warmup-rows", type=int, default=64)
    evaluation.add_argument("--model-output")
    evaluation.set_defaults(handler=evaluate)

    comparison = subparsers.add_parser("benchmark")
    comparison.add_argument("--dataset", required=True)
    comparison.add_argument("--deployments", type=int, default=12)
    comparison.add_argument("--batch-size", type=int, default=32)
    comparison.add_argument("--seed", type=int, default=2026)
    comparison.set_defaults(handler=benchmark)

    paper = subparsers.add_parser("paper-suite")
    paper.add_argument("--dataset", default="data/paper/synthetic_train.csv")
    paper.add_argument("--output-dir", default="results/stage8")
    paper.add_argument("--samples", type=int, default=2400)
    paper.add_argument("--dataset-seed", type=int, default=42)
    paper.add_argument("--seed-start", type=int, default=3101)
    paper.add_argument("--seeds", type=int, default=20)
    paper.add_argument("--deployments", type=int, default=30)
    paper.add_argument("--batch-size", type=int, default=32)
    paper.add_argument("--bootstrap-samples", type=int, default=10000)
    paper.add_argument(
        "--scenarios",
        nargs="+",
        choices=["mixed", "burst_stress"],
        default=["mixed", "burst_stress"],
    )
    paper.add_argument("--overwrite", action="store_true")
    paper.set_defaults(handler=paper_suite)

    server = subparsers.add_parser("serve")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8090)
    server.add_argument("--model")
    server.add_argument("--save-model", default="models/online_pelm.npz")
    server.add_argument("--dataset", default="data/collected/live.csv")
    server.set_defaults(handler=run_server)

    collector = subparsers.add_parser("collect")
    collector.add_argument("--rounds", type=int, default=120)
    collector.add_argument("--dataset", default="data/collected/live.csv")
    collector.add_argument("--save-model", default="models/online_pelm.npz")
    collector.set_defaults(handler=collect)

    baseline = subparsers.add_parser("reactive")
    baseline.add_argument("--rounds", type=int, default=1)
    baseline.set_defaults(handler=reactive)
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = make_parser()
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
