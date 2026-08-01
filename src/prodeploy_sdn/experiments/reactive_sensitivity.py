from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from prodeploy_sdn.config import load_config
from prodeploy_sdn.controllers.reactive import ReactiveController
from prodeploy_sdn.domain import PathSnapshot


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


def snapshot_group(
    rows: Sequence[dict[str, str]],
    capacity_bps: float,
) -> list[PathSnapshot]:
    return [
        PathSnapshot(
            path_id=row["path_id"],
            timestamp=datetime.fromisoformat(row["timestamp"]),
            capacity_bps=capacity_bps,
            throughput_bps=float(row["throughput_bps"]),
            utilization=float(row["utilization"]),
            rtt_ms=float(row["rtt_ms"]),
            loss_percent=float(row["loss_percent"]),
            active_flows=int(float(row["active_flows"])),
        )
        for row in rows
    ]


def replay_switches(
    telemetry_rows: Sequence[dict[str, str]],
    capacity_bps: float,
    safe_utilization: float,
    switch_margin: float,
    cooldown_seconds: float,
    sample_interval_seconds: float,
) -> int:
    grouped: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in telemetry_rows:
        grouped[int(row["sample_index"])].append(row)
    warmup_indexes = sorted(
        index for index, rows in grouped.items() if rows[0]["phase"] == "warmup"
    )
    transfer_indexes = sorted(
        index for index, rows in grouped.items() if rows[0]["phase"] == "transfer"
    )
    if not warmup_indexes or not transfer_indexes:
        return 0

    clock = [warmup_indexes[-1] * sample_interval_seconds]
    controller = ReactiveController(
        safe_utilization=safe_utilization,
        switch_margin=switch_margin,
        cooldown_seconds=cooldown_seconds,
        clock=lambda: clock[0],
    )
    controller.choose(snapshot_group(grouped[warmup_indexes[-1]], capacity_bps))

    switches = 0
    for sample_index in transfer_indexes:
        clock[0] = sample_index * sample_interval_seconds
        decision = controller.choose(snapshot_group(grouped[sample_index], capacity_bps))
        switches += int(decision.should_switch)
    return switches


def run_sensitivity(
    config_path: Path,
    live_results_dir: Path,
    output_dir: Path,
    margins: Sequence[float],
    cooldowns: Sequence[float],
) -> list[dict[str, Any]]:
    config = load_config(config_path)
    metrics = {
        row["case_id"]: row
        for row in read_csv(live_results_dir / "live_metrics_raw.csv")
        if row["policy"] == "reactive"
    }
    cases = []
    for telemetry_path in sorted((live_results_dir / "raw").glob("*-reactive/telemetry.csv")):
        case_id = telemetry_path.parent.name
        if case_id not in metrics:
            continue
        cases.append((case_id, read_csv(telemetry_path), metrics[case_id]))

    detail_rows: list[dict[str, Any]] = []
    for margin in margins:
        for cooldown in cooldowns:
            for case_id, telemetry, metric in cases:
                detail_rows.append(
                    {
                        "case_id": case_id,
                        "scenario": metric["scenario"],
                        "switch_margin": margin,
                        "cooldown_seconds": cooldown,
                        "replayed_switches": replay_switches(
                            telemetry,
                            config.paths[0].capacity_bps,
                            config.controller.safe_utilization,
                            margin,
                            cooldown,
                            config.telemetry.sample_interval_seconds,
                        ),
                        "observed_default_switches": int(float(metric["path_switches"])),
                    }
                )

    summary_rows: list[dict[str, Any]] = []
    scenarios = ("all", "mixed", "ramp_stress")
    for margin in margins:
        for cooldown in cooldowns:
            for scenario in scenarios:
                matched = [
                    row for row in detail_rows
                    if row["switch_margin"] == margin
                    and row["cooldown_seconds"] == cooldown
                    and (scenario == "all" or row["scenario"] == scenario)
                ]
                if not matched:
                    continue
                replayed = np.asarray([row["replayed_switches"] for row in matched], dtype=float)
                summary_rows.append(
                    {
                        "scenario": scenario,
                        "switch_margin": margin,
                        "cooldown_seconds": cooldown,
                        "cases": len(matched),
                        "mean_replayed_switches": float(np.mean(replayed)),
                        "cases_with_switch_rate": float(np.mean(replayed > 0)),
                    }
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "reactive_sensitivity_detail.csv", detail_rows)
    write_csv(output_dir / "reactive_sensitivity_summary.csv", summary_rows)
    write_report(output_dir / "reactive_sensitivity.md", summary_rows, detail_rows, config)
    return summary_rows


def write_report(
    path: Path,
    summary_rows: Sequence[dict[str, Any]],
    detail_rows: Sequence[dict[str, Any]],
    config,
) -> None:
    default_rows = [
        row for row in detail_rows
        if np.isclose(row["switch_margin"], config.controller.switch_margin)
        and np.isclose(row["cooldown_seconds"], config.controller.cooldown_seconds)
    ]
    replayed = np.asarray([row["replayed_switches"] for row in default_rows], dtype=float)
    observed = np.asarray([row["observed_default_switches"] for row in default_rows], dtype=float)
    agreement = float(np.mean(replayed == observed)) if len(replayed) else 0.0
    lines = [
        "# Reactive baseline sensitivity",
        "",
        "This is a post-hoc decision replay over the recorded reactive telemetry. It checks "
        "whether switch commands remain frequent when the margin and cooldown change. It "
        "does not estimate counterfactual completion time, retransmissions, or utilization, "
        "because a different switch would have changed the subsequent telemetry.",
        "",
        f"The executed setting used a {config.controller.switch_margin:.2f} utilization margin "
        f"and a {config.controller.cooldown_seconds:.0f} s cooldown. Replay matched the "
        f"observed per-case switch count in {agreement * 100:.1f}% of reactive cases.",
        "",
        "| Scenario | Margin | Cooldown (s) | Cases | Mean replayed switches | Any-switch rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['scenario']} | {row['switch_margin']:.2f} | "
            f"{row['cooldown_seconds']:.0f} | {row['cases']} | "
            f"{row['mean_replayed_switches']:.3f} | "
            f"{row['cases_with_switch_rate']:.3f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay reactive routing parameter settings")
    parser.add_argument("--config", default="config/default.json")
    parser.add_argument("--live-results", default="results/stage9-live-final-v3")
    parser.add_argument(
        "--output-dir",
        default="results/stage9-live-final-v3/analysis/reactive-sensitivity",
    )
    parser.add_argument("--margins", type=float, nargs="+", default=[0.04, 0.08, 0.12])
    parser.add_argument("--cooldowns", type=float, nargs="+", default=[5.0, 10.0, 15.0])
    args = parser.parse_args()
    rows = run_sensitivity(
        Path(args.config),
        Path(args.live_results),
        Path(args.output_dir),
        margins=args.margins,
        cooldowns=args.cooldowns,
    )
    print(json.dumps({"summary_rows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
