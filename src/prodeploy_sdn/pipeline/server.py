from __future__ import annotations

import json
import logging
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

from prodeploy_sdn.domain import DeploymentIntent
from prodeploy_sdn.pipeline.gate import DeploymentBusyError, DeploymentGateService


class TelemetryLoop:
    def __init__(self, service: DeploymentGateService, interval_seconds: float) -> None:
        self.service = service
        self.interval_seconds = interval_seconds
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name="telemetry-loop", daemon=True)
        self.logger = logging.getLogger(__name__)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=self.interval_seconds + 1.0)

    def _run(self) -> None:
        while not self.stop_event.is_set():
            try:
                self.service.telemetry_tick()
            except Exception:
                self.logger.exception("Telemetry collection failed")
            self.stop_event.wait(self.interval_seconds)


def request_handler(service: DeploymentGateService) -> type[BaseHTTPRequestHandler]:
    class GateHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(HTTPStatus.OK, service.health())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            try:
                payload = self._read_json()
                if self.path == "/v1/deployments/plan":
                    intent = DeploymentIntent.from_dict(payload)
                    self._send_json(HTTPStatus.OK, service.plan(intent).to_dict())
                    return
                if self.path == "/v1/deployments/complete":
                    completed = service.complete(str(payload["deployment_id"]))
                    status = HTTPStatus.OK if completed else HTTPStatus.NOT_FOUND
                    self._send_json(status, {"completed": completed})
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            except DeploymentBusyError as error:
                self._send_json(HTTPStatus.CONFLICT, {"error": str(error)})
            except Exception as error:
                logging.getLogger(__name__).exception("Deployment gate request failed")
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(error)})

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                raise ValueError("request body is required")
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def _send_json(self, status: HTTPStatus, payload: dict) -> None:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(status.value)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format_string: str, *args) -> None:
            logging.getLogger("prodeploy.http").info(format_string, *args)

    return GateHandler


def serve(
    service: DeploymentGateService,
    host: str,
    port: int,
    interval_seconds: float,
    on_shutdown: Callable[[], None] | None = None,
) -> None:
    loop = TelemetryLoop(service, interval_seconds)
    server = ThreadingHTTPServer((host, port), request_handler(service))
    loop.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        loop.stop()
        if on_shutdown:
            on_shutdown()
