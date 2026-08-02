from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from prodeploy_sdn.config import PathSettings
from prodeploy_sdn.domain import PathSnapshot, PortMetric
from prodeploy_sdn.telemetry.onos import OnosClient, OnosRequestError
from prodeploy_sdn.telemetry.probes import ProbeFileStore


class OnosTelemetryCollector:
    def __init__(
        self,
        client: OnosClient,
        paths: tuple[PathSettings, ...],
        sample_interval_seconds: float,
        probe_store: ProbeFileStore | None = None,
    ) -> None:
        if sample_interval_seconds <= 0:
            raise ValueError("sample_interval_seconds must be positive")
        self.client = client
        self.paths = paths
        self.sample_interval_seconds = sample_interval_seconds
        self.probe_store = probe_store
        self.use_cumulative_statistics = False
        self.previous_port_counters: dict[tuple[str, int], dict[str, int | float]] = {}

    def collect(self) -> list[PathSnapshot]:
        timestamp = datetime.now(timezone.utc)
        statistics, cumulative = self._read_statistics()
        port_metrics = (
            self._parse_cumulative_port_metrics(statistics)
            if cumulative
            else self._parse_port_metrics(statistics)
        )
        flow_counts = self._path_flow_counts()
        probes = self.probe_store.read() if self.probe_store else {}

        snapshots: list[PathSnapshot] = []
        for path in self.paths:
            metrics = [
                port_metrics.get((port.device_id, port.port))
                for port in path.telemetry_ports
            ]
            available = [metric for metric in metrics if metric is not None]
            throughput = max((metric.bits_per_second for metric in available), default=0.0)
            utilization = min(2.0, throughput / path.capacity_bps)
            probe = probes.get(path.path_id)
            snapshots.append(
                PathSnapshot(
                    path_id=path.path_id,
                    timestamp=timestamp,
                    capacity_bps=path.capacity_bps,
                    throughput_bps=throughput,
                    utilization=utilization,
                    rtt_ms=probe.rtt_ms if probe else 0.0,
                    loss_percent=probe.loss_percent if probe else 0.0,
                    active_flows=flow_counts.get(path.path_id, 0),
                )
            )
        return snapshots

    def _read_statistics(self) -> tuple[dict[str, Any], bool]:
        if self.use_cumulative_statistics:
            return self.client.port_statistics(), True
        try:
            return self.client.delta_port_statistics(), False
        except OnosRequestError:
            # ONOS 2.7 can fail to encode delta statistics from newer OVS releases.
            self.use_cumulative_statistics = True
            return self.client.port_statistics(), True

    def _parse_cumulative_port_metrics(
        self,
        payload: dict[str, Any],
    ) -> dict[tuple[str, int], PortMetric]:
        result: dict[tuple[str, int], PortMetric] = {}
        counter_names = (
            "bytesReceived",
            "bytesSent",
            "packetsReceived",
            "packetsSent",
            "packetsRxDropped",
            "packetsTxDropped",
            "packetsRxErrors",
            "packetsTxErrors",
        )
        for device in payload.get("statistics", []):
            device_id = str(device.get("device", ""))
            for raw_port in device.get("ports", []):
                try:
                    port = int(raw_port.get("port"))
                except (TypeError, ValueError):
                    continue
                key = (device_id, port)
                current = {name: int(raw_port.get(name, 0) or 0) for name in counter_names}
                current["durationSec"] = float(raw_port.get("durationSec", 0.0) or 0.0)
                previous = self.previous_port_counters.get(key)
                self.previous_port_counters[key] = current
                if previous is None:
                    deltas = {name: 0 for name in counter_names}
                    interval = self.sample_interval_seconds
                else:
                    deltas = {
                        name: max(0, int(current[name]) - int(previous[name]))
                        for name in counter_names
                    }
                    duration_delta = float(current["durationSec"]) - float(previous["durationSec"])
                    interval = duration_delta if duration_delta > 0.0 else self.sample_interval_seconds
                result[key] = PortMetric(
                    device_id=device_id,
                    port=port,
                    interval_seconds=interval,
                    received_bytes=deltas["bytesReceived"],
                    sent_bytes=deltas["bytesSent"],
                    received_packets=deltas["packetsReceived"],
                    sent_packets=deltas["packetsSent"],
                    packets_dropped=deltas["packetsRxDropped"] + deltas["packetsTxDropped"],
                    packets_in_error=deltas["packetsRxErrors"] + deltas["packetsTxErrors"],
                )
        return result

    def _path_flow_counts(self) -> dict[str, int]:
        device_flows: dict[str, list[dict[str, Any]]] = {}
        counts: dict[str, int] = {}
        for path in self.paths:
            matched: set[tuple[str, str]] = set()
            for telemetry_port in path.telemetry_ports:
                if telemetry_port.device_id not in device_flows:
                    device_flows[telemetry_port.device_id] = self.client.flows(
                        telemetry_port.device_id
                    )
                flows = device_flows[telemetry_port.device_id]
                for index, flow in enumerate(flows):
                    if self._flow_uses_port(flow, telemetry_port.port):
                        flow_id = str(flow.get("id", index))
                        matched.add((telemetry_port.device_id, flow_id))
            counts[path.path_id] = len(matched)
        return counts

    @staticmethod
    def _flow_uses_port(flow: dict[str, Any], port: int) -> bool:
        expected = str(port)
        criteria = flow.get("selector", {}).get("criteria", [])
        instructions = flow.get("treatment", {}).get("instructions", [])
        input_match = any(
            item.get("type") == "IN_PORT" and str(item.get("port")) == expected
            for item in criteria
        )
        output_match = any(
            item.get("type") == "OUTPUT" and str(item.get("port")) == expected
            for item in instructions
        )
        return input_match or output_match

    def _parse_port_metrics(self, payload: dict[str, Any]) -> dict[tuple[str, int], PortMetric]:
        result: dict[tuple[str, int], PortMetric] = {}
        for device in payload.get("statistics", []):
            device_id = str(device.get("device", ""))
            for raw_port in device.get("ports", []):
                try:
                    port = int(raw_port.get("port"))
                except (TypeError, ValueError):
                    continue
                interval = self._read_interval(raw_port)
                metric = PortMetric(
                    device_id=device_id,
                    port=port,
                    interval_seconds=interval,
                    received_bytes=int(raw_port.get("bytesReceived", 0)),
                    sent_bytes=int(raw_port.get("bytesSent", 0)),
                    received_packets=int(raw_port.get("packetsReceived", 0)),
                    sent_packets=int(raw_port.get("packetsSent", 0)),
                    packets_dropped=int(raw_port.get("packetsRxDropped", 0))
                    + int(raw_port.get("packetsTxDropped", 0)),
                    packets_in_error=int(raw_port.get("packetsRxErrors", 0))
                    + int(raw_port.get("packetsTxErrors", 0)),
                )
                result[(device_id, port)] = metric
        return result

    def _read_interval(self, raw_port: dict[str, Any]) -> float:
        # ONOS durationSec is cumulative, so it cannot normalize delta counters.
        seconds = raw_port.get("intervalSeconds")
        if seconds is None:
            return self.sample_interval_seconds
        try:
            return max(1e-6, float(seconds))
        except (TypeError, ValueError):
            return self.sample_interval_seconds
