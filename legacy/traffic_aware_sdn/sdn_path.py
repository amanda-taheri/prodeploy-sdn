import base64
import json
import sys
import time
import urllib.error
import urllib.request

ONOS_URL = "http://localhost:8181/onos/v1"
USERNAME = "onos"
PASSWORD = "rocks"

# Device IDs discovered by ONOS
S1 = "of:0000000000000001"
S2 = "of:0000000000000002"
S3 = "of:0000000000000003"
S4 = "of:0000000000000004"

PRIORITY = 45000


def request(method, path, data=None):
    """Send an HTTP request to ONOS REST API."""
    url = ONOS_URL + path
    headers = {
        "Authorization": "Basic " + base64.b64encode(f"{USERNAME}:{PASSWORD}".encode()).decode(),
        "Accept": "application/json",
    }

    body = None
    if data is not None:
        body = json.dumps(data).encode()
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=body, headers=headers, method=method)

    try:
        with urllib.request.urlopen(req) as response:
            content = response.read().decode()
            if content:
                return json.loads(content)
            return {}
    except urllib.error.HTTPError as e:
        print(f"HTTP error {e.code} for {method} {path}")
        print(e.read().decode())
        raise


def make_flow(device_id, in_port, out_port, eth_type, ipv4_dst=None):
    """Create one ONOS flow rule."""
    criteria = [
        {"type": "IN_PORT", "port": str(in_port)},
        {"type": "ETH_TYPE", "ethType": eth_type},
    ]

    if ipv4_dst:
        criteria.append({"type": "IPV4_DST", "ip": ipv4_dst})

    return {
        "priority": PRIORITY,
        "timeout": 0,
        "isPermanent": True,
        "deviceId": device_id,
        "treatment": {
            "instructions": [
                {"type": "OUTPUT", "port": str(out_port)}
            ]
        },
        "selector": {
            "criteria": criteria
        }
    }


def install_flow(device_id, flow):
    """Install a flow rule on one switch."""
    request("POST", f"/flows/{device_id}", flow)


def delete_old_rest_flows():
    """Delete old flow rules installed through ONOS REST API by this demo."""
    devices = [S1, S2, S3, S4]

    for device_id in devices:
        result = request("GET", f"/flows/{device_id}")
        flows = result.get("flows", [])

        for flow in flows:
            if flow.get("priority") == PRIORITY and flow.get("appId") == "org.onosproject.rest":
                flow_id = flow.get("id")
                if flow_id:
                    request("DELETE", f"/flows/{device_id}/{flow_id}")

    time.sleep(1)


def path_rules(path_name):
    """Return port mappings for the selected path."""
    if path_name == "upper":
        # h1 -> s1 -> s2 -> s4 -> h2
        return [
            (S1, 1, 2),  # s1: from h1 to s2
            (S2, 1, 2),  # s2: from s1 to s4
            (S4, 2, 1),  # s4: from s2 to h2

            (S4, 1, 2),  # s4: from h2 to s2
            (S2, 2, 1),  # s2: from s4 to s1
            (S1, 2, 1),  # s1: from s2 to h1
        ]

    if path_name == "lower":
        # h1 -> s1 -> s3 -> s4 -> h2
        return [
            (S1, 1, 3),  # s1: from h1 to s3
            (S3, 1, 2),  # s3: from s1 to s4
            (S4, 3, 1),  # s4: from s3 to h2

            (S4, 1, 3),  # s4: from h2 to s3
            (S3, 2, 1),  # s3: from s4 to s1
            (S1, 3, 1),  # s1: from s3 to h1
        ]

    raise ValueError("Path must be 'upper' or 'lower'.")


def install_path(path_name):
    """Install IPv4 and ARP forwarding rules for a selected path."""
    delete_old_rest_flows()

    for device_id, in_port, out_port in path_rules(path_name):
        # Install ARP rule
        arp_flow = make_flow(
            device_id=device_id,
            in_port=in_port,
            out_port=out_port,
            eth_type="0x0806"
        )
        install_flow(device_id, arp_flow)

        # Install IPv4 rule toward h2
        ipv4_to_h2 = make_flow(
            device_id=device_id,
            in_port=in_port,
            out_port=out_port,
            eth_type="0x0800",
            ipv4_dst="10.0.0.2/32"
        )
        install_flow(device_id, ipv4_to_h2)

        # Install IPv4 rule toward h1
        ipv4_to_h1 = make_flow(
            device_id=device_id,
            in_port=in_port,
            out_port=out_port,
            eth_type="0x0800",
            ipv4_dst="10.0.0.1/32"
        )
        install_flow(device_id, ipv4_to_h1)

    print(f"Installed {path_name} path successfully.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 sdn_path.py upper")
        print("   or: python3 sdn_path.py lower")
        sys.exit(1)

    selected_path = sys.argv[1].lower()
    install_path(selected_path)
