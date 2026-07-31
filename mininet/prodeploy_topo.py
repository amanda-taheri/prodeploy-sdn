#!/usr/bin/env python3

from __future__ import annotations

import argparse

from mininet.cli import CLI
from mininet.link import TCLink
from mininet.log import setLogLevel
from mininet.net import Mininet
from mininet.node import OVSSwitch, RemoteController
from mininet.topo import Topo


class ProDeployTopo(Topo):
    def build(self, bandwidth: float = 20.0) -> None:
        h1 = self.addHost("h1", ip="10.0.0.1/24", mac="00:00:00:00:00:01")
        h2 = self.addHost("h2", ip="10.0.0.2/24", mac="00:00:00:00:00:02")
        upper_source = self.addHost("u1", ip="10.0.0.11/24")
        upper_sink = self.addHost("u2", ip="10.0.0.12/24")
        lower_source = self.addHost("l1", ip="10.0.0.21/24")
        lower_sink = self.addHost("l2", ip="10.0.0.22/24")

        s1 = self.addSwitch("s1", protocols="OpenFlow13")
        s2 = self.addSwitch("s2", protocols="OpenFlow13")
        s3 = self.addSwitch("s3", protocols="OpenFlow13")
        s4 = self.addSwitch("s4", protocols="OpenFlow13")

        access = {"bw": 100, "delay": "1ms", "max_queue_size": 1000}
        upper = {"bw": bandwidth, "delay": "5ms", "max_queue_size": 200}
        lower = {"bw": bandwidth, "delay": "7ms", "max_queue_size": 200}

        self.addLink(h1, s1, port1=1, port2=1, **access)
        self.addLink(h2, s4, port1=1, port2=1, **access)
        self.addLink(s1, s2, port1=2, port2=1, **upper)
        self.addLink(s2, s4, port1=2, port2=2, **upper)
        self.addLink(s1, s3, port1=3, port2=1, **lower)
        self.addLink(s3, s4, port1=2, port2=3, **lower)

        # These host pairs create load on one candidate path at a time.
        self.addLink(upper_source, s2, port1=1, port2=3, **access)
        self.addLink(upper_sink, s4, port1=1, port2=4, **access)
        self.addLink(lower_source, s3, port1=1, port2=3, **access)
        self.addLink(lower_sink, s4, port1=1, port2=5, **access)


def start_background_traffic(net: Mininet, rate_mbps: float) -> None:
    net.get("u2").popen(["iperf3", "-s", "-p", "5211"])
    net.get("l2").popen(["iperf3", "-s", "-p", "5221"])
    net.get("u1").popen(
        ["iperf3", "-c", "10.0.0.12", "-p", "5211", "-u", "-b", f"{rate_mbps}M", "-t", "3600"]
    )
    net.get("l1").popen(
        ["iperf3", "-c", "10.0.0.22", "-p", "5221", "-u", "-b", f"{rate_mbps}M", "-t", "3600"]
    )


def run() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--controller", default="127.0.0.1")
    parser.add_argument("--bandwidth", type=float, default=20.0)
    parser.add_argument("--background-rate", type=float, default=0.0)
    args = parser.parse_args()

    topology = ProDeployTopo(bandwidth=args.bandwidth)
    net = Mininet(
        topo=topology,
        controller=None,
        switch=OVSSwitch,
        link=TCLink,
        autoSetMacs=False,
    )
    net.addController("onos", controller=RemoteController, ip=args.controller, port=6653)
    net.start()
    try:
        net.get("h2").popen(["iperf3", "-s", "-p", "5201"])
        if args.background_rate > 0:
            start_background_traffic(net, args.background_rate)
        print("\nProDeploy-SDN topology is ready.")
        print("Deployment transfer: h1 iperf3 -c 10.0.0.2 -p 5201 -n 100M")
        print("Controller endpoint: 127.0.0.1:6653\n")
        CLI(net)
    finally:
        net.stop()


if __name__ == "__main__":
    setLogLevel("info")
    run()
