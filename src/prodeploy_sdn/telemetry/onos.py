from __future__ import annotations

import base64
import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

from prodeploy_sdn.config import OnosSettings


class OnosRequestError(RuntimeError):
    pass


@dataclass(frozen=True)
class OnosResponse:
    status: int
    headers: dict[str, str]
    body: dict[str, Any] | list[Any] | None


class OnosClient:
    def __init__(self, settings: OnosSettings) -> None:
        self.settings = settings

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        query: dict[str, str] | None = None,
    ) -> OnosResponse:
        url = f"{self.settings.base_url}/{path.lstrip('/')}"
        if query:
            url = f"{url}?{urllib.parse.urlencode(query)}"

        # ONOS REST uses HTTP Basic authentication in the default testbed setup.
        token = base64.b64encode(
            f"{self.settings.username}:{self.settings.password}".encode("utf-8")
        ).decode("ascii")
        headers = {
            "Authorization": f"Basic {token}",
            "Accept": "application/json",
        }
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"

        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(
                request,
                timeout=self.settings.request_timeout_seconds,
            ) as response:
                raw = response.read().decode("utf-8")
                body = json.loads(raw) if raw else None
                return OnosResponse(
                    status=response.status,
                    headers={key.lower(): value for key, value in response.headers.items()},
                    body=body,
                )
        except urllib.error.HTTPError as error:
            details = error.read().decode("utf-8", errors="replace")
            raise OnosRequestError(
                f"ONOS returned HTTP {error.code} for {method} {path}: {details}"
            ) from error
        except urllib.error.URLError as error:
            raise OnosRequestError(f"Cannot reach ONOS for {method} {path}: {error.reason}") from error

    def delta_port_statistics(self) -> dict[str, Any]:
        response = self._request("GET", "/statistics/delta/ports")
        return response.body if isinstance(response.body, dict) else {}

    def port_statistics(self) -> dict[str, Any]:
        response = self._request("GET", "/statistics/ports")
        return response.body if isinstance(response.body, dict) else {}

    def flows(self, device_id: str | None = None) -> list[dict[str, Any]]:
        path = f"/flows/{device_id}" if device_id else "/flows"
        response = self._request("GET", path)
        if not isinstance(response.body, dict):
            return []
        return list(response.body.get("flows", []))

    def install_flow(self, device_id: str, flow: dict[str, Any], app_id: str) -> OnosResponse:
        return self._request(
            "POST",
            f"/flows/{device_id}",
            payload=flow,
            query={"appId": app_id},
        )

    def delete_flow(self, device_id: str, flow_id: str) -> None:
        self._request("DELETE", f"/flows/{device_id}/{flow_id}")

    def devices(self) -> list[dict[str, Any]]:
        response = self._request("GET", "/devices")
        if not isinstance(response.body, dict):
            return []
        return list(response.body.get("devices", []))

    def links(self) -> list[dict[str, Any]]:
        response = self._request("GET", "/links")
        if not isinstance(response.body, dict):
            return []
        return list(response.body.get("links", []))
