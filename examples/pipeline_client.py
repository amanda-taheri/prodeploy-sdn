#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path


def post_json(url: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["plan", "complete"])
    parser.add_argument("--gate-url", default="http://127.0.0.1:8090")
    parser.add_argument("--request", default="examples/deployment-request.json")
    parser.add_argument("--deployment-id")
    parser.add_argument("--output")
    args = parser.parse_args()

    if args.command == "plan":
        with Path(args.request).open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
        result = post_json(f"{args.gate_url}/v1/deployments/plan", payload)
    else:
        if not args.deployment_id:
            parser.error("--deployment-id is required for complete")
        result = post_json(
            f"{args.gate_url}/v1/deployments/complete",
            {"deployment_id": args.deployment_id},
        )

    serialized = json.dumps(result, indent=2)
    if args.output:
        Path(args.output).write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()

