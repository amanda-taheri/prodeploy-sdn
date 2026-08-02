#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for dependency_path in (PROJECT_ROOT / "vendor", PROJECT_ROOT / "src"):
    if str(dependency_path) not in sys.path:
        sys.path.insert(0, str(dependency_path))

import numpy as np
from mininet.link import TCLink
from mininet.log import setLogLevel
from mininet.net import Mininet
from mininet.node import OVSSwitch, RemoteController

from prodeploy_sdn.config import FlowSpec, PathSettings, load_config
from prodeploy_sdn.controllers.predictive import PredictiveController
from prodeploy_sdn.controllers.reactive import ReactiveController
from prodeploy_sdn.data.dataset import CsvDatasetWriter, StreamingDatasetBuilder
from prodeploy_sdn.data.features import FeatureEncoder
from prodeploy_sdn.domain import DeploymentIntent, PathSnapshot
from prodeploy_sdn.experiments.live_metrics import (
    memory_size_mib,
    parse_iperf_result,
    telemetry_summary,
)
from prodeploy_sdn.models.online_pelm import OnlineParallelELMRegressor
from prodeploy_sdn.pipeline.learning import OnlineLearningCoordinator
from prodeploy_sdn.sdn.flow_manager import OnosFlowManager
from prodeploy_sdn.telemetry.collector import OnosTelemetryCollector
from prodeploy_sdn.telemetry.onos import OnosClient, OnosRequestError

from prodeploy_topo import ProDeployTopo


POLICIES = (
    "static",
    "reactive",
    "predictive_path",
    "predictive_path_delay",
    "predictive_full",
)
SCENARIOS = ("mixed", "ramp_stress")


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    repetition: int
    seed: int
    scenario: str
    policy: str
    artifact_bytes: int
    replicas: int
    requested_parallelism: int
    deadline_seconds: float


class BackgroundSchedule:
    def __init__(self, source, target: str, port: int, phases: list[tuple[int, float]]) -> None:
        self.source = source
        self.target = target
        self.port = port
        self.phases = phases
        self.cancelled = threading.Event()
        self.process = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.cancelled.set()
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.thread.join(timeout=3)

    def _run(self) -> None:
        for duration, rate_mbps in self.phases:
            if self.cancelled.is_set():
                return
            self.process = self.source.popen(
                [
                    "iperf3",
                    "-c",
                    self.target,
                    "-p",
                    str(self.port),
                    "-u",
                    "-b",
                    f"{rate_mbps:.3f}M",
                    "-t",
                    str(duration),
                    "--connect-timeout",
                    "2000",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            while self.process.poll() is None and not self.cancelled.wait(0.2):
                pass
            if self.cancelled.is_set() and self.process.poll() is None:
                self.process.terminate()
                return


class ResourceSampler:
    def __init__(self, output_path: Path, interval_seconds: float = 10.0) -> None:
        self.output_path = output_path
        self.interval_seconds = interval_seconds
        self.cancelled = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.rows: list[dict[str, Any]] = []

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.cancelled.set()
        self.thread.join(timeout=self.interval_seconds + 3.0)
        write_csv(self.output_path, self.rows)

    def _run(self) -> None:
        while not self.cancelled.is_set():
            result = subprocess.run(
                [
                    "docker",
                    "stats",
                    "--no-stream",
                    "--format",
                    "{{.CPUPerc}}|{{.MemUsage}}",
                    "onos",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            onos_cpu = 0.0
            onos_memory = 0.0
            if result.returncode == 0 and "|" in result.stdout:
                cpu_text, memory_text = result.stdout.strip().split("|", 1)
                try:
                    onos_cpu = float(cpu_text.strip().rstrip("%"))
                    onos_memory = memory_size_mib(memory_text.split("/", 1)[0].strip())
                except ValueError:
                    pass
            self.rows.append(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "onos_cpu_percent": onos_cpu,
                    "onos_memory_mib": onos_memory,
                    "runner_cpu_seconds": os.times().user + os.times().system,
                    "runner_rss_mib": process_rss_mib(),
                }
            )
            self.cancelled.wait(self.interval_seconds)


def process_rss_mib() -> float:
    try:
        with Path("/proc/self/status").open("r", encoding="utf-8") as stream:
            for line in stream:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run paired ONOS/Mininet deployment experiments")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config/default.json"))
    parser.add_argument(
        "--training-dataset",
        default=str(PROJECT_ROOT / "data/paper/synthetic_train.csv"),
    )
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "results/stage9-live"))
    parser.add_argument("--controller", default="127.0.0.1")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--seed-start", type=int, default=4101)
    parser.add_argument("--warmup-seconds", type=int, default=30)
    parser.add_argument("--settle-seconds", type=int, default=15)
    parser.add_argument("--case-timeout-seconds", type=int, default=120)
    parser.add_argument("--case-attempts", type=int, default=3)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES))
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed cases in an existing output directory",
    )
    return parser.parse_args()


def require_root() -> None:
    if os.geteuid() != 0:
        raise SystemExit("This experiment must run as root because Mininet creates network namespaces.")


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    records = list(rows)
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for record in records for key in record))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def prepare_output(path: Path, overwrite: bool, resume: bool = False) -> None:
    if overwrite and resume:
        raise ValueError("--overwrite and --resume cannot be used together")
    if resume:
        metrics_path = path / "live_metrics_raw.csv"
        if not metrics_path.is_file():
            raise FileNotFoundError(
                f"Cannot resume without an existing metrics file: {metrics_path}"
            )
        return
    if path.exists() and any(path.iterdir()) and not overwrite:
        raise FileExistsError(f"Output directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def train_seed_model(config, dataset_path: Path, destination: Path) -> None:
    encoder = FeatureEncoder(config.telemetry.lag_steps)
    target_names = tuple(f"utilization_h{step}" for step in config.telemetry.horizon_steps)
    with dataset_path.open("r", encoding="utf-8") as stream:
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
    settings = config.model
    model = OnlineParallelELMRegressor(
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

    previous_batch = None
    start = 0
    while start < len(features):
        end = min(len(features), start + 32)
        while end < len(features) and groups[end] == groups[end - 1]:
            end += 1
        current = (features[start:end], targets[start:end])
        model.learn_batch(*current, validation=previous_batch)
        previous_batch = current
        start = end
    model.save(destination)


def build_predictive(config, model: OnlineParallelELMRegressor) -> PredictiveController:
    settings = config.controller
    return PredictiveController(
        model=model,
        encoder=FeatureEncoder(config.telemetry.lag_steps),
        horizon_steps=config.telemetry.horizon_steps,
        sample_interval_seconds=config.telemetry.sample_interval_seconds,
        history_size=config.telemetry.history_size,
        safe_utilization=settings.safe_utilization,
        uncertainty_multiplier=settings.uncertainty_multiplier,
        max_defer_seconds=settings.max_defer_seconds,
        switch_cost=settings.switch_cost,
        defer_cost_per_second=settings.defer_cost_per_second,
        rollout_reduction_cost=settings.rollout_reduction_cost,
        deadline_penalty_weight=settings.deadline_penalty_weight,
    )


def background_paths(config) -> tuple[PathSettings, PathSettings]:
    capacity = config.paths[0].capacity_bps
    upper = PathSettings(
        path_id="upper-background",
        capacity_bps=capacity,
        telemetry_ports=(),
        flows=(
            FlowSpec("of:0000000000000002", 3, 2, "10.0.0.12/32"),
            FlowSpec("of:0000000000000004", 2, 4, "10.0.0.12/32"),
            FlowSpec("of:0000000000000004", 4, 2, "10.0.0.11/32"),
            FlowSpec("of:0000000000000002", 2, 3, "10.0.0.11/32"),
        ),
    )
    lower = PathSettings(
        path_id="lower-background",
        capacity_bps=capacity,
        telemetry_ports=(),
        flows=(
            FlowSpec("of:0000000000000003", 3, 2, "10.0.0.22/32"),
            FlowSpec("of:0000000000000004", 3, 5, "10.0.0.22/32"),
            FlowSpec("of:0000000000000004", 5, 3, "10.0.0.21/32"),
            FlowSpec("of:0000000000000003", 2, 3, "10.0.0.21/32"),
        ),
    )
    return upper, lower


def wait_for_onos(client: OnosClient, timeout_seconds: int = 120) -> None:
    deadline = time.monotonic() + timeout_seconds
    last_error = ""
    while time.monotonic() < deadline:
        try:
            devices = [item for item in client.devices() if item.get("available")]
            if len(devices) >= 4 and len(client.links()) >= 8:
                return
            last_error = (
                f"discovered {len(devices)} available device(s) and "
                f"{len(client.links())} directed link(s)"
            )
        except OnosRequestError as error:
            # ONOS may accept OpenFlow connections before its REST API is ready.
            last_error = str(error)
        time.sleep(2)
    detail = f"; last observation: {last_error}" if last_error else ""
    raise RuntimeError(
        "ONOS did not discover four devices and eight directed links" + detail
    )


def clear_application_flows(client: OnosClient, app_ids: set[str]) -> None:
    for flow in client.flows():
        if flow.get("appId") not in app_ids:
            continue
        device_id = flow.get("deviceId")
        flow_id = flow.get("id")
        if device_id and flow_id:
            client.delete_flow(str(device_id), str(flow_id))


def wait_for_application_flows_absent(
    client: OnosClient,
    app_id: str,
    timeout_seconds: float = 30.0,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if not any(flow.get("appId") == app_id for flow in client.flows()):
            time.sleep(1.0)
            return
        time.sleep(0.5)
    remaining = sum(flow.get("appId") == app_id for flow in client.flows())
    raise RuntimeError(f"ONOS still reports {remaining} flow(s) for {app_id}")


def archive_failed_case(output_dir: Path, case_id: str, attempt: int) -> None:
    source = output_dir / "raw" / case_id
    if not source.exists():
        return
    destination_root = output_dir / "failed"
    destination_root.mkdir(parents=True, exist_ok=True)
    archive_number = attempt
    destination = destination_root / f"{case_id}-attempt-{archive_number:02d}"
    while destination.exists():
        archive_number += 1
        destination = destination_root / f"{case_id}-attempt-{archive_number:02d}"
    source.rename(destination)


def workload_phases(scenario: str, seed: int, duration: int) -> tuple[list, list]:
    rng = random.Random(seed)
    if scenario == "mixed":
        high = 12.0 + rng.uniform(0.0, 2.0)
        low = 3.5 + rng.uniform(0.0, 1.5)
        if seed % 2:
            upper = [(duration, high)]
            lower = [(duration, low)]
        else:
            upper = [(duration, low)]
            lower = [(duration, high)]
        return upper, lower

    rising = [2.5 + rng.uniform(0.0, 0.5), 5.0, 8.0, 15.5]
    steady = 9.5 + rng.uniform(0.0, 1.0)
    first = [(10, rising[0]), (10, rising[1]), (10, rising[2]), (duration, rising[3])]
    second = [(duration + 30, steady)]
    return (first, second) if seed % 2 else (second, first)


def make_case_specs(args: argparse.Namespace) -> list[CaseSpec]:
    cases: list[CaseSpec] = []
    for repetition in range(1, args.repetitions + 1):
        seed = args.seed_start + repetition - 1
        rng = random.Random(seed + 90_000)
        artifact_mb = rng.choice([8, 12, 16])
        replicas = rng.choice([2, 3])
        requested_parallelism = min(replicas, rng.choice([2, 3]))
        deadline = float(rng.choice([45, 60, 75]))
        for scenario in args.scenarios:
            for policy in args.policies:
                cases.append(
                    CaseSpec(
                        case_id=f"r{repetition:02d}-{scenario}-{policy}",
                        repetition=repetition,
                        seed=seed,
                        scenario=scenario,
                        policy=policy,
                        artifact_bytes=artifact_mb * 1024 * 1024,
                        replicas=replicas,
                        requested_parallelism=requested_parallelism,
                        deadline_seconds=deadline,
                    )
                )
    return cases


def enrich_probe(snapshot: PathSnapshot, rtt_ms: float, loss_percent: float) -> PathSnapshot:
    return replace(snapshot, rtt_ms=rtt_ms, loss_percent=loss_percent)


def probe_path(host, target: str) -> tuple[float, float]:
    output = host.cmd("ping -q -c 2 -W 1 " + target)
    loss = 100.0
    rtt = 0.0
    for line in output.splitlines():
        if "packet loss" in line:
            try:
                loss = float(line.split("%", 1)[0].rsplit(" ", 1)[-1])
            except ValueError:
                pass
        if "min/avg/max" in line:
            try:
                rtt = float(line.split("=", 1)[1].split("/", 2)[1])
            except (IndexError, ValueError):
                pass
    return rtt, loss


def require_deployment_connectivity(net: Mininet) -> None:
    _, loss = probe_path(net.get("h1"), "10.0.0.2")
    if loss >= 100.0:
        raise RuntimeError("The deployment path failed its pre-transfer connectivity probe")


def collect_snapshots(collector, net) -> list[PathSnapshot]:
    snapshots = collector.collect()
    upper_rtt, upper_loss = probe_path(net.get("u1"), "10.0.0.12")
    lower_rtt, lower_loss = probe_path(net.get("l1"), "10.0.0.22")
    probes = {
        "upper": (upper_rtt, upper_loss),
        "lower": (lower_rtt, lower_loss),
    }
    return [enrich_probe(item, *probes[item.path_id]) for item in snapshots]


def start_background_servers(net: Mininet) -> list:
    return [
        net.get("u2").popen(["iperf3", "-s", "-p", "5211"]),
        net.get("l2").popen(["iperf3", "-s", "-p", "5221"]),
    ]


def stop_processes(processes: Iterable) -> None:
    for process in processes:
        if process and process.poll() is None:
            process.terminate()
    for process in processes:
        if not process:
            continue
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()


def case_controller(config, spec, model, snapshots, history_snapshots, current_path):
    if spec.policy == "static":
        return "upper", 0, spec.requested_parallelism, None, 0.0

    if spec.policy == "reactive":
        reactive = ReactiveController(
            safe_utilization=config.controller.safe_utilization,
            switch_margin=config.controller.switch_margin,
            cooldown_seconds=config.controller.cooldown_seconds,
        )
        started = time.perf_counter()
        decision = reactive.choose(snapshots)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return decision.path_id, 0, spec.requested_parallelism, reactive, latency_ms

    predictive = build_predictive(config, model)
    predictive.update_history(history_snapshots)
    intent = DeploymentIntent(
        deployment_id=spec.case_id,
        artifact_bytes=spec.artifact_bytes,
        replicas=spec.replicas,
        parallelism=spec.requested_parallelism,
        source_host="h1",
        target_hosts=tuple(f"target-{index + 1}" for index in range(spec.replicas)),
        deadline_seconds=spec.deadline_seconds,
    )
    started = time.perf_counter()
    plan = predictive.plan(
        snapshots,
        intent,
        current_path,
        allow_delay=spec.policy in {"predictive_path_delay", "predictive_full"},
        allow_parallelism_reduction=spec.policy == "predictive_full",
    )
    latency_ms = (time.perf_counter() - started) * 1000.0
    return plan.path_id, plan.start_delay_seconds, plan.rollout_parallelism, predictive, latency_ms


def run_case(
    net: Mininet,
    client: OnosClient,
    config,
    spec: CaseSpec,
    seed_model_path: Path,
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    case_dir = output_dir / "raw" / spec.case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    model = OnlineParallelELMRegressor.load(seed_model_path)
    encoder = FeatureEncoder(config.telemetry.lag_steps)
    builder = StreamingDatasetBuilder(
        encoder=encoder,
        horizon_steps=config.telemetry.horizon_steps,
        history_size=config.telemetry.history_size,
    )
    coordinator = OnlineLearningCoordinator(
        model=model,
        dataset_builder=builder,
        dataset_writer=CsvDatasetWriter(case_dir / "live_dataset.csv", builder.columns),
        evaluation_log=case_dir / "prequential.jsonl",
    )
    collector = OnosTelemetryCollector(
        client,
        config.paths,
        config.telemetry.sample_interval_seconds,
    )
    flow_manager = OnosFlowManager(client, config.paths, verify_attempts=60)
    duration = args.warmup_seconds + args.case_timeout_seconds + args.settle_seconds + 30
    upper_phases, lower_phases = workload_phases(spec.scenario, spec.seed, duration)
    schedules = [
        BackgroundSchedule(net.get("u1"), "10.0.0.12", 5211, upper_phases),
        BackgroundSchedule(net.get("l1"), "10.0.0.22", 5221, lower_phases),
    ]
    for schedule in schedules:
        schedule.start()

    telemetry_rows: list[dict[str, Any]] = []
    decision_rows: list[dict[str, Any]] = []
    interval = config.telemetry.sample_interval_seconds
    requested_at = None
    selected_path = None
    selected_delay = 0
    selected_parallelism = spec.requested_parallelism
    controller = None
    path_switches = 0
    transfer = None
    transfer_server = None
    raw_output = ""
    sample_index = 0
    active_intent = DeploymentIntent.idle()
    current_path = None
    history_snapshots: list[PathSnapshot] = []

    try:
        warmup_deadline = time.monotonic() + args.warmup_seconds
        latest_snapshots: list[PathSnapshot] = []
        while time.monotonic() < warmup_deadline:
            tick_started = time.monotonic()
            latest_snapshots = collect_snapshots(collector, net)
            history_snapshots.extend(latest_snapshots)
            for snapshot in latest_snapshots:
                telemetry_rows.append(
                    {
                        "case_id": spec.case_id,
                        "sample_index": sample_index,
                        "phase": "warmup",
                        "timestamp": snapshot.timestamp.isoformat(),
                        "path_id": snapshot.path_id,
                        "throughput_bps": snapshot.throughput_bps,
                        "utilization": snapshot.utilization,
                        "rtt_ms": snapshot.rtt_ms,
                        "loss_percent": snapshot.loss_percent,
                        "active_flows": snapshot.active_flows,
                    }
                )
            update_started = time.perf_counter()
            coordinator.observe(latest_snapshots, DeploymentIntent.idle(), None)
            update_ms = (time.perf_counter() - update_started) * 1000.0
            decision_rows.append(
                {"sample_index": sample_index, "event": "online_update", "latency_ms": update_ms}
            )
            sample_index += 1
            time.sleep(max(0.0, interval - (time.monotonic() - tick_started)))

        selected_path, selected_delay, selected_parallelism, controller, decision_ms = case_controller(
            config, spec, model, latest_snapshots, history_snapshots, current_path
        )
        switched = flow_manager.switch_path(selected_path)
        path_switches += int(switched and current_path is not None)
        current_path = selected_path
        require_deployment_connectivity(net)
        requested_at = time.monotonic()
        decision_rows.append(
            {
                "sample_index": sample_index,
                "event": "deployment_plan",
                "latency_ms": decision_ms,
                "path_id": selected_path,
                "delay_seconds": selected_delay,
                "parallelism": selected_parallelism,
            }
        )
        active_intent = DeploymentIntent(
            deployment_id=spec.case_id,
            artifact_bytes=spec.artifact_bytes,
            replicas=spec.replicas,
            parallelism=selected_parallelism,
            source_host="h1",
            target_hosts=tuple(f"target-{index + 1}" for index in range(spec.replicas)),
            deadline_seconds=spec.deadline_seconds,
        )

        delay_deadline = time.monotonic() + selected_delay
        while time.monotonic() < delay_deadline:
            tick_started = time.monotonic()
            latest_snapshots = collect_snapshots(collector, net)
            if isinstance(controller, PredictiveController):
                controller.update_history(latest_snapshots)
            coordinator.observe(latest_snapshots, DeploymentIntent.idle(), None)
            for snapshot in latest_snapshots:
                telemetry_rows.append(
                    {
                        "case_id": spec.case_id,
                        "sample_index": sample_index,
                        "phase": "deferred",
                        "timestamp": snapshot.timestamp.isoformat(),
                        "path_id": snapshot.path_id,
                        "throughput_bps": snapshot.throughput_bps,
                        "utilization": snapshot.utilization,
                        "rtt_ms": snapshot.rtt_ms,
                        "loss_percent": snapshot.loss_percent,
                        "active_flows": snapshot.active_flows,
                    }
                )
            sample_index += 1
            time.sleep(max(0.0, interval - (time.monotonic() - tick_started)))

        # A one-off server prevents a timed-out client from blocking later cases.
        transfer_server = net.get("h2").popen(
            ["iperf3", "-s", "-1", "-p", "5201"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.5)
        total_bytes = spec.artifact_bytes * spec.replicas
        transfer = net.get("h1").popen(
            [
                "iperf3",
                "-c",
                "10.0.0.2",
                "-p",
                "5201",
                "-n",
                str(total_bytes),
                "-P",
                str(selected_parallelism),
                "-J",
                "--connect-timeout",
                "5000",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        transfer_deadline = time.monotonic() + args.case_timeout_seconds
        while transfer.poll() is None and time.monotonic() < transfer_deadline:
            tick_started = time.monotonic()
            latest_snapshots = collect_snapshots(collector, net)
            if isinstance(controller, ReactiveController):
                started = time.perf_counter()
                decision = controller.choose(latest_snapshots)
                latency_ms = (time.perf_counter() - started) * 1000.0
                if decision.should_switch and decision.path_id != current_path:
                    flow_manager.switch_path(decision.path_id)
                    current_path = decision.path_id
                    path_switches += 1
                decision_rows.append(
                    {
                        "sample_index": sample_index,
                        "event": "reactive_tick",
                        "latency_ms": latency_ms,
                        "path_id": current_path,
                    }
                )
            elif isinstance(controller, PredictiveController):
                controller.update_history(latest_snapshots)
            update_started = time.perf_counter()
            coordinator.observe(latest_snapshots, active_intent, current_path)
            update_ms = (time.perf_counter() - update_started) * 1000.0
            decision_rows.append(
                {"sample_index": sample_index, "event": "online_update", "latency_ms": update_ms}
            )
            for snapshot in latest_snapshots:
                telemetry_rows.append(
                    {
                        "case_id": spec.case_id,
                        "sample_index": sample_index,
                        "phase": "transfer",
                        "timestamp": snapshot.timestamp.isoformat(),
                        "path_id": snapshot.path_id,
                        "throughput_bps": snapshot.throughput_bps,
                        "utilization": snapshot.utilization,
                        "rtt_ms": snapshot.rtt_ms,
                        "loss_percent": snapshot.loss_percent,
                        "active_flows": snapshot.active_flows,
                    }
                )
            sample_index += 1
            time.sleep(max(0.0, interval - (time.monotonic() - tick_started)))

        if transfer.poll() is None:
            transfer.terminate()
            raw_output, _ = transfer.communicate(timeout=5)
            payload = {"error": "case timeout"}
        else:
            raw_output, _ = transfer.communicate(timeout=5)
            try:
                payload = json.loads(raw_output)
            except json.JSONDecodeError:
                payload = {"error": "iperf3 returned invalid JSON", "raw_output": raw_output}
        transfer_observed_at = time.monotonic()
        (case_dir / "iperf.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        settle_deadline = time.monotonic() + args.settle_seconds
        while time.monotonic() < settle_deadline:
            tick_started = time.monotonic()
            latest_snapshots = collect_snapshots(collector, net)
            coordinator.observe(latest_snapshots, DeploymentIntent.idle(), None)
            for snapshot in latest_snapshots:
                telemetry_rows.append(
                    {
                        "case_id": spec.case_id,
                        "sample_index": sample_index,
                        "phase": "settle",
                        "timestamp": snapshot.timestamp.isoformat(),
                        "path_id": snapshot.path_id,
                        "throughput_bps": snapshot.throughput_bps,
                        "utilization": snapshot.utilization,
                        "rtt_ms": snapshot.rtt_ms,
                        "loss_percent": snapshot.loss_percent,
                        "active_flows": snapshot.active_flows,
                    }
                )
            sample_index += 1
            time.sleep(max(0.0, interval - (time.monotonic() - tick_started)))

        write_csv(case_dir / "telemetry.csv", telemetry_rows)
        write_csv(case_dir / "controller_events.csv", decision_rows)
        (case_dir / "onos_flows.json").write_text(
            json.dumps({"flows": client.flows()}, indent=2) + "\n",
            encoding="utf-8",
        )
        ovs_dump = {}
        for switch in ("s1", "s2", "s3", "s4"):
            result = subprocess.run(
                ["ovs-ofctl", "-O", "OpenFlow13", "dump-flows", switch],
                capture_output=True,
                text=True,
                check=False,
            )
            ovs_dump[switch] = result.stdout
        (case_dir / "ovs_flows.json").write_text(
            json.dumps(ovs_dump, indent=2) + "\n",
            encoding="utf-8",
        )

        iperf = parse_iperf_result(payload)
        completion = selected_delay + iperf.duration_seconds
        observed_completion = transfer_observed_at - requested_at if requested_at else 0.0
        transfer_rows = [row for row in telemetry_rows if row["phase"] == "transfer"]
        network = telemetry_summary(
            transfer_rows,
            config.controller.safe_utilization,
            interval,
        )
        return {
            **asdict(spec),
            "selected_path": selected_path,
            "selected_delay_seconds": selected_delay,
            "selected_parallelism": selected_parallelism,
            "path_switches": path_switches,
            "request_to_completion_seconds": completion,
            "observed_request_to_completion_seconds": observed_completion,
            "deadline_missed": completion > spec.deadline_seconds,
            **iperf.to_dict(),
            **network,
        }
    finally:
        for schedule in schedules:
            schedule.stop()
        stop_processes((transfer, transfer_server))
        clear_application_flows(client, {"org.prodeploy.sdn"})
        wait_for_application_flows_absent(client, "org.prodeploy.sdn")


def start_topology(args: argparse.Namespace, config):
    subprocess.run(["mn", "-c"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    topology = ProDeployTopo(bandwidth=config.paths[0].capacity_bps / 1_000_000.0)
    net = Mininet(
        topo=topology,
        controller=None,
        switch=OVSSwitch,
        link=TCLink,
        autoSetMacs=False,
    )
    net.addController("onos", controller=RemoteController, ip=args.controller, port=6653)
    net.start()
    return net


def docker_snapshot() -> str:
    result = subprocess.run(
        ["docker", "stats", "--no-stream", "--format", "{{.Name}} {{.CPUPerc}} {{.MemUsage}}", "onos"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip()


def main() -> None:
    args = parse_args()
    require_root()
    output_dir = Path(args.output_dir).resolve()
    prepare_output(output_dir, args.overwrite, args.resume)
    config = load_config(args.config)
    seed_model_path = output_dir / "seed_model.npz"
    train_seed_model(config, Path(args.training_dataset), seed_model_path)
    client = OnosClient(config.onos)
    started_at = datetime.now(timezone.utc)
    cases = make_case_specs(args)
    metrics_path = output_dir / "live_metrics_raw.csv"
    results = read_csv_rows(metrics_path) if args.resume else []
    completed_case_ids = {str(row["case_id"]) for row in results}
    expected_case_ids = {spec.case_id for spec in cases}
    unexpected_case_ids = completed_case_ids - expected_case_ids
    if unexpected_case_ids:
        raise ValueError(
            "Existing metrics contain cases outside this experiment: "
            + ", ".join(sorted(unexpected_case_ids))
        )
    net = start_topology(args, config)
    servers = []
    resource_sampler = ResourceSampler(output_dir / "resource_samples.csv")
    if args.resume:
        resource_sampler.rows.extend(read_csv_rows(resource_sampler.output_path))
    resource_sampler.start()
    try:
        wait_for_onos(client)
        upper, lower = background_paths(config)
        OnosFlowManager(
            client,
            (upper,),
            app_id="org.prodeploy.background.upper",
            priority_base=30000,
            verify_attempts=60,
        ).switch_path(
            upper.path_id
        )
        OnosFlowManager(
            client,
            (lower,),
            app_id="org.prodeploy.background.lower",
            priority_base=30000,
            verify_attempts=60,
        ).switch_path(
            lower.path_id
        )
        servers = start_background_servers(net)
        time.sleep(2)
        for index, spec in enumerate(cases, start=1):
            if spec.case_id in completed_case_ids:
                print(f"SKIP {spec.case_id} already completed", flush=True)
                continue
            result = None
            for attempt in range(1, args.case_attempts + 1):
                print(
                    f"[{index}/{len(cases)}] {spec.case_id} attempt={attempt}",
                    flush=True,
                )
                try:
                    candidate = run_case(
                        net,
                        client,
                        config,
                        spec,
                        seed_model_path,
                        output_dir,
                        args,
                    )
                except Exception as error:
                    print(
                        f"ATTEMPT_FAILED {spec.case_id} attempt={attempt} "
                        f"error={type(error).__name__}:{error}",
                        flush=True,
                    )
                    archive_failed_case(output_dir, spec.case_id, attempt)
                    if attempt == args.case_attempts:
                        raise
                    time.sleep(5)
                    continue
                if candidate["completed"]:
                    result = candidate
                    break
                print(
                    f"ATTEMPT_FAILED {spec.case_id} attempt={attempt} "
                    f"error={candidate['error']}",
                    flush=True,
                )
                archive_failed_case(output_dir, spec.case_id, attempt)
                if attempt < args.case_attempts:
                    time.sleep(5)
            if result is None:
                raise RuntimeError(
                    f"Case {spec.case_id} failed after {args.case_attempts} attempt(s)"
                )
            results.append(result)
            write_csv(metrics_path, results)
            print(
                f"RESULT {spec.case_id} completed={result['completed']} "
                f"completion={result['request_to_completion_seconds']:.3f}s "
                f"overload={result['overload_rate']:.3f}",
                flush=True,
            )
            time.sleep(3)
    finally:
        try:
            stop_processes(servers)
        finally:
            try:
                clear_application_flows(
                    client,
                    {
                        "org.prodeploy.sdn",
                        "org.prodeploy.background.upper",
                        "org.prodeploy.background.lower",
                    },
                )
            except OnosRequestError as error:
                # Preserve the original failure if the controller is unavailable.
                print(f"CLEANUP_WARNING controller unavailable: {error}", flush=True)
            finally:
                try:
                    net.stop()
                finally:
                    resource_sampler.stop()

    manifest = {
        "stage": 9,
        "live_testbed": True,
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "topology": "four-switch dual-path Mininet topology",
        "controller": "ONOS 2.7.0",
        "link_capacity_mbps": config.paths[0].capacity_bps / 1_000_000.0,
        "sample_interval_seconds": config.telemetry.sample_interval_seconds,
        "safe_utilization": config.controller.safe_utilization,
        "repetitions": args.repetitions,
        "seeds": sorted({item.seed for item in cases}),
        "scenarios": args.scenarios,
        "policies": args.policies,
        "cases_completed": len(results),
        "onos_resources_at_end": docker_snapshot(),
        "pretrained_on_synthetic_dataset": str(args.training_dataset),
        "online_test_then_learn": True,
        "resumed": args.resume,
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    setLogLevel("warning")
    main()
