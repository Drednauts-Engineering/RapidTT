"""Read the P150A links on one host or check both reports against the 2x2 wiring."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
from socket import gethostname
import sys
from tempfile import TemporaryDirectory

# P150 ports in TT-Metal tools/scaleout/board/board.cpp, in UMD logical coordinates.
PORTS = {1: (9, 11), 2: (8, 10), 3: (5, 7), 4: (4, 6)}
BDFS = ("0000:01:00.0", "0000:02:00.0")
SUPPORTED_FW = ("18.10.0", "19.17.1")
PASS = 0xC0DEA000


def link_state(device, point):
    # tt-umd v0.9.12, device/api/umd/device/types/blackhole_eth.hpp
    # boot_results_t starts with eth_status_t, then eth_live_status_t at word 128.
    def word(index):
        return device.noc_read32(point.x, point.y, 0x7CC00 + 4 * index)

    return dict(postcode=word(0), port=word(1), train=word(2), speed=word(3),
                retrains=word(128), rx=word(129), ack=word(255))


def connections(cluster, ids):
    import yaml

    # This UMD Python API only exposes off-host peers in the serialized descriptor.
    peers = {(chip, ch): [ids[other], remote_ch]
             for chip, links in cluster.get_ethernet_connections().items()
             for ch, (other, remote_ch) in links.items()}
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "cluster.yaml"
        cluster.serialize_to_file(str(path))
        descriptor = yaml.safe_load(path.read_text())
    for local, remote in descriptor["ethernet_connections_to_remote_devices"]:
        peers[local["chip"], local["chan"]] = [remote["remote_chip_id"], remote["chan"]]
    return peers


def snapshot():
    import tt_umd as umd

    opts = umd.TopologyDiscoveryOptions()
    opts.discover_remote_devices = True  # Also enables discovery of local links.
    opts.wait_on_ethernet_link_training = True
    opts.perform_6u_eth_retrain = False
    opts.low_power = True
    cluster, devices = umd.TopologyDiscovery.discover(options=opts)
    driver = version("tt_umd")
    ids = cluster.get_chip_unique_ids()
    peers = connections(cluster, ids)
    cards = {}
    for chip, bdf in sorted(cluster.get_chip_pci_bdfs().items()):
        device = devices[chip]
        provider = device.get_firmware_info_provider()
        fw = str(provider.get_firmware_version())
        if (driver != "0.9.12" or fw not in SUPPORTED_FW or device.get_arch() != umd.ARCH.BLACKHOLE
                or cluster.get_board_type(chip) != umd.BoardType.P150):
            raise RuntimeError(f"{bdf}: unverified register layout (UMD {driver}, FW {fw})")
        active = cluster.get_active_eth_channels(chip)
        soc = device.get_soc_descriptor()
        def logical(bits):
            return {soc.translate_coord_to(core, umd.CoordSystem.LOGICAL).y
                    for core, enabled in bits if enabled}

        if fw == '19.17.1':
            heartbeat = logical(provider.get_eth_heartbeat_status_per_core())
            live = logical(provider.get_eth_link_status_per_core())
        cores = {soc.translate_coord_to(core, umd.CoordSystem.LOGICAL).y: core
                 for core in soc.get_cores(umd.CoreType.ETH)}
        links = {}
        for channels in PORTS.values():
            for ch in channels:
                point = soc.translate_coord_to(cores[ch], umd.CoordSystem.TRANSLATED)
                links[str(ch)] = dict(link_state(device, point), active=ch in active,
                                      peer=peers.get((chip, ch)))
                if fw == '19.17.1':
                    links[str(ch)].update(heartbeat=ch in heartbeat, live=ch in live)
        cards[bdf] = dict(uid=ids[chip], fw=fw, links=links)
    return dict(host=gethostname(), umd=driver, cards=cards)


def healthy(link, fw):
    # The peer ACK field is zero on 19.17.1 even for trained, active links.
    # Use live link and heartbeat telemetry, unavailable on the previous FW.
    confirmed = (link.get("live") and link.get("heartbeat") if fw == "19.17.1"
                 else fw == "18.10.0" and link["ack"] == 1)
    return (link["active"] and link["postcode"] == PASS and link["port"] == 1
            and link["train"] == 2 and link["speed"] == 400 and link["rx"] == 1
            and confirmed and link["peer"] is not None)


def check_pair(reports):
    """Check every endpoint, including peer ID, remote channel and live RX."""
    if len(reports) != 2 or len({r["host"] for r in reports}) != 2:
        return ["expected two different hosts"]
    if any(set(r["cards"]) != set(BDFS) for r in reports):
        return [f"expected PCI devices {BDFS} on each host"]
    versions = {card["fw"] for r in reports for card in r["cards"].values()}
    if len(versions) != 1 or not versions.issubset(SUPPORTED_FW):
        return [f"expected one supported firmware on all four cards, got {sorted(versions)}"]
    ids = {card["uid"] for r in reports for card in r["cards"].values()}
    if len(ids) != 4 or 0 in ids:
        return ["expected four distinct nonzero card IDs"]
    errors = []
    for i, report in enumerate(reports):
        for j, bdf in enumerate(BDFS):
            links = report["cards"][bdf]["links"]
            for port, other, target in ((1, report, BDFS[1-j]), (4, reports[1-i], bdf)):
                uid = other["cards"][target]["uid"]
                for ch in PORTS[port]:
                    link = links.get(str(ch))
                    if not link or not healthy(link, report["cards"][bdf]["fw"]) or link["peer"] != [uid, ch]:
                        errors.append(f"{report['host']} {bdf} P{port} ch{ch} expected "
                                      f"{other['host']} {target} ch{ch}, got {link}")
    return errors


def display(report):
    print(report["host"], "tt_umd", report["umd"])
    for bdf, card in report["cards"].items():
        print(f"{bdf} id={card['uid']} fw={card['fw']}")
        for port, channels in PORTS.items():
            for ch in channels:
                link = card["links"][str(ch)]
                status = "UP" if healthy(link, card["fw"]) else "UNVERIFIED"
                if link["train"] == 6:
                    status = "TIMEOUT_ANLT"
                print(f"  P{port} ch{ch:2d} {status} peer={link['peer']} "
                      f"speed={link['speed']} rx={link['rx']} train={link['train']} "
                      f"retrains={link['retrains']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--json", action="store_true", help="print one machine-readable report")
    mode.add_argument("--check", action="store_true", help="check two JSON lines on stdin, no device access")
    args = parser.parse_args()
    if args.check:
        errors = check_pair([json.loads(row) for row in sys.stdin if row.strip()])
        if errors:
            print(*errors, sep="\n", file=sys.stderr)
            return 1
        print("PASS: 4 cards, 2 intra-host and 2 inter-host pairs, each 2 x 400 Gbit/s")
    elif args.json:
        print(json.dumps(snapshot()))
    else:
        display(snapshot())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
