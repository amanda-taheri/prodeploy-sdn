import time

from sdn_path import request, install_path, S2, S3


def get_delta_port_load(device_id, port_number):
    """Read recent byte load for one switch port from ONOS delta port statistics."""
    stats = request("GET", "/statistics/delta/ports")

    for device in stats.get("statistics", []):
        if device.get("device") == device_id:
            for port in device.get("ports", []):
                if int(port.get("port")) == int(port_number):
                    bytes_received = int(port.get("bytesReceived", 0))
                    bytes_sent = int(port.get("bytesSent", 0))
                    return bytes_received + bytes_sent

    return 0


def choose_path():
    """Choose the less busy path based on recent port statistics."""
    upper_load = get_delta_port_load(S2, 2)  # Upper path: s2 -> s4
    lower_load = get_delta_port_load(S3, 2)  # Lower path: s3 -> s4

    print("Recent path load:")
    print(f"  Upper path load on s2-port2: {upper_load} bytes")
    print(f"  Lower path load on s3-port2: {lower_load} bytes")

    # If upper path is busier, move traffic to lower path.
    if upper_load > lower_load:
        selected_path = "lower"
    # If lower path is busier, move traffic to upper path.
    elif lower_load > upper_load:
        selected_path = "upper"
    # If both are equal or quiet, use upper as default.
    else:
        selected_path = "upper"

    print(f"Selected path: {selected_path}")
    return selected_path


if __name__ == "__main__":
    path = choose_path()
    install_path(path)
