from mininet.topo import Topo
from mininet.net import Mininet
from mininet.node import RemoteController, OVSSwitch
from mininet.cli import CLI
from mininet.log import setLogLevel


class DiamondTopo(Topo):
    def build(self):
        # Add two hosts
        h1 = self.addHost('h1', ip='10.0.0.1/24', mac='00:00:00:00:00:01')
        h2 = self.addHost('h2', ip='10.0.0.2/24', mac='00:00:00:00:00:02')

        # Add four OpenFlow switches
        s1 = self.addSwitch('s1', protocols='OpenFlow13')
        s2 = self.addSwitch('s2', protocols='OpenFlow13')
        s3 = self.addSwitch('s3', protocols='OpenFlow13')
        s4 = self.addSwitch('s4', protocols='OpenFlow13')

        # Connect hosts to edge switches
        self.addLink(h1, s1)
        self.addLink(h2, s4)

        # Upper path: s1 - s2 - s4
        self.addLink(s1, s2)
        self.addLink(s2, s4)

        # Lower path: s1 - s3 - s4
        self.addLink(s1, s3)
        self.addLink(s3, s4)


def run():
    topo = DiamondTopo()

    # Connect Mininet switches to ONOS running on localhost:6653
    controller = RemoteController('onos', ip='127.0.0.1', port=6653)

    net = Mininet(
        topo=topo,
        controller=controller,
        switch=OVSSwitch,
        autoSetMacs=False
    )

    net.start()

    print("\nDiamond topology is running.")
    print("Switches are connected to ONOS at 127.0.0.1:6653")
    print("Try: nodes")
    print("Try: net")
    print("Try: pingall\n")

    CLI(net)
    net.stop()


if __name__ == '__main__':
    setLogLevel('info')
    run()
