# Mininet testbed

The testbed keeps the original two-path layout but adds explicit link capacity, delay, queues, and independent background hosts.

## Hosts

- `h1` is the deployment source.
- `h2` is the deployment target.
- `u1` and `u2` generate traffic on the upper path.
- `l1` and `l2` generate traffic on the lower path.

## Start

Run ONOS first, then start Mininet on the Linux VM:

```bash
sudo python3 mininet/prodeploy_topo.py --controller 127.0.0.1 --bandwidth 20 --background-rate 6
```

The bandwidth value is in Mbit/s. The default application configuration assumes 20 Mbit/s candidate paths.

## Manual checks

```text
mininet> pingall
mininet> h1 iperf3 -c 10.0.0.2 -p 5201 -n 100M
mininet> sh ovs-ofctl -O OpenFlow13 dump-flows s1
```

The deployment and background generators use separate host pairs, so rerouting the deployment flow does not move the background load with it.

