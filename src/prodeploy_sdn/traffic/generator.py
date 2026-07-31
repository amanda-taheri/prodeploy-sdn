from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from typing import Sequence

from prodeploy_sdn.domain import DeploymentIntent


@dataclass(frozen=True)
class TrafficProcess:
    name: str
    process: subprocess.Popen


@dataclass(frozen=True)
class TransferResult:
    bytes_sent: int
    seconds: float
    bits_per_second: float
    retransmits: int


class IperfCommandBuilder:
    @staticmethod
    def server(port: int = 5201, one_off: bool = False) -> list[str]:
        command = ["iperf3", "-s", "-p", str(port), "--json"]
        if one_off:
            command.append("-1")
        return command

    @staticmethod
    def deployment(target: str, intent: DeploymentIntent, port: int = 5201) -> list[str]:
        parallelism = max(1, min(intent.parallelism, intent.replicas))
        return [
            "iperf3",
            "-c",
            target,
            "-p",
            str(port),
            "-n",
            str(intent.artifact_bytes * intent.replicas),
            "-P",
            str(parallelism),
            "--json",
        ]

    @staticmethod
    def background(
        target: str,
        rate_mbps: float,
        duration_seconds: int,
        port: int = 5201,
        udp: bool = False,
    ) -> list[str]:
        command = [
            "iperf3",
            "-c",
            target,
            "-p",
            str(port),
            "-t",
            str(duration_seconds),
            "-b",
            f"{rate_mbps}M",
            "--json",
        ]
        if udp:
            command.append("-u")
        return command


class ProcessTrafficGenerator:
    def __init__(self) -> None:
        self.processes: list[TrafficProcess] = []

    def start_server(self, name: str, port: int = 5201) -> TrafficProcess:
        return self._start(name, IperfCommandBuilder.server(port=port))

    def start_background(
        self,
        name: str,
        target: str,
        rate_mbps: float,
        duration_seconds: int,
        port: int = 5201,
        udp: bool = False,
    ) -> TrafficProcess:
        command = IperfCommandBuilder.background(
            target=target,
            rate_mbps=rate_mbps,
            duration_seconds=duration_seconds,
            port=port,
            udp=udp,
        )
        return self._start(name, command)

    def run_deployment(
        self,
        target: str,
        intent: DeploymentIntent,
        port: int = 5201,
    ) -> TransferResult:
        completed = subprocess.run(
            IperfCommandBuilder.deployment(target, intent, port=port),
            check=True,
            capture_output=True,
            text=True,
        )
        return self._parse_result(completed.stdout)

    def stop_all(self) -> None:
        for item in reversed(self.processes):
            if item.process.poll() is None:
                item.process.terminate()
        for item in reversed(self.processes):
            if item.process.poll() is None:
                try:
                    item.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    item.process.kill()
        self.processes.clear()

    def _start(self, name: str, command: Sequence[str]) -> TrafficProcess:
        # Argument lists avoid shell parsing and make generated workloads reproducible.
        process = subprocess.Popen(
            list(command),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        item = TrafficProcess(name=name, process=process)
        self.processes.append(item)
        return item

    @staticmethod
    def _parse_result(raw: str) -> TransferResult:
        payload = json.loads(raw)
        summary = payload.get("end", {}).get("sum_sent", {})
        return TransferResult(
            bytes_sent=int(summary.get("bytes", 0)),
            seconds=float(summary.get("seconds", 0.0)),
            bits_per_second=float(summary.get("bits_per_second", 0.0)),
            retransmits=int(summary.get("retransmits", 0)),
        )

    def __enter__(self) -> "ProcessTrafficGenerator":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.stop_all()
