import time

from sdn_path import install_path, S2, S3
from traffic_aware import get_delta_port_load


THRESHOLD_BYTES = 1_000_000
CHECK_INTERVAL = 5
ROUNDS = 6
COOLDOWN_ROUNDS = 2


def choose_less_busy_path():
    """Choose the less busy path using recent ONOS port statistics."""
    upper_load = get_delta_port_load(S2, 2)  # s2 port 2: upper path
    lower_load = get_delta_port_load(S3, 2)  # s3 port 2: lower path

    print("\nRecent path load:")
    print(f"  Upper path load: {upper_load} bytes")
    print(f"  Lower path load: {lower_load} bytes")

    if upper_load > lower_load + THRESHOLD_BYTES:
        return "lower"

    if lower_load > upper_load + THRESHOLD_BYTES:
        return "upper"

    return None


def main():
    """Monitor path load and reroute traffic with cooldown to avoid route flapping."""
    current_path = "upper"
    cooldown = 0

    print("Starting stable traffic-aware SDN routing demo...")
    print(f"Initial path: {current_path}")
    install_path(current_path)

    for round_number in range(1, ROUNDS + 1):
        print(f"\n--- Monitoring round {round_number}/{ROUNDS} ---")
        time.sleep(CHECK_INTERVAL)

        selected_path = choose_less_busy_path()

        if cooldown > 0:
            print(f"Decision: keep current path because cooldown is active ({cooldown} rounds left).")
            cooldown -= 1
            continue

        if selected_path is None:
            print("Decision: keep current path because load difference is small.")
            continue

        if selected_path != current_path:
            print(f"Decision: switch path from {current_path} to {selected_path}.")
            install_path(selected_path)
            current_path = selected_path
            cooldown = COOLDOWN_ROUNDS
        else:
            print(f"Decision: keep current path: {current_path}.")

    print("\nStable traffic-aware monitoring finished.")


if __name__ == "__main__":
    main()
