"""Exercise the topology check without TT hardware or drivers."""
import unittest

import p150_links as fabric


def pair():
    hosts = [dict(host=f"tt{i+1}", cards={}) for i in range(2)]
    for i, host in enumerate(hosts):
        for j, bdf in enumerate(fabric.BDFS):
            uid = 1 + 2 * i + j
            links = {}
            for ch in (4, 6, 9, 11):
                peer = 1 + 2 * (1-i) + j if ch in (4, 6) else 1 + 2 * i + (1-j)
                links[str(ch)] = dict(active=True, postcode=0xC0DEA000, port=1,
                                      train=2, speed=400, rx=1, ack=0, peer=[peer, ch],
                                      heartbeat=True, live=True)
            host["cards"][bdf] = dict(uid=uid, links=links, fw='19.17.1')
    return hosts


class FabricTests(unittest.TestCase):
    def test_wiring(self):
        hosts = pair()
        self.assertFalse(fabric.check_pair(hosts))
        self.assertFalse(fabric.check_pair(hosts[::-1]))
        self.assertTrue(fabric.check_pair(hosts[:1]))
        self.assertTrue(fabric.check_pair([hosts[0], hosts[0]]))

    def test_one_sided_failures(self):
        for field, value in (("speed", 100), ("train", 6), ("rx", 0), ("active", False),
                             ("live", False), ("heartbeat", False), ("peer", [2, 4]), ("peer", [3, 6])):
            with self.subTest(field=field):
                hosts = pair()
                hosts[0]["cards"][fabric.BDFS[0]]["links"]["4"][field] = value
                self.assertEqual(len(fabric.check_pair(hosts)), 1)

    def test_only_local(self):
        hosts = pair()
        for host in hosts:
            for card in host["cards"].values():
                for ch in ("4", "6"):
                    del card["links"][ch]
        self.assertEqual(len(fabric.check_pair(hosts)), 8)

    def test_mixed_firmware(self):
        hosts = pair()
        hosts[0]['cards'][fabric.BDFS[0]]['fw'] = '18.10.0'
        self.assertTrue(fabric.check_pair(hosts))
        for host in hosts:
            for card in host['cards'].values():
                card['fw'] = '18.10.0'
                for link in card['links'].values():
                    link['ack'] = 1
        self.assertFalse(fabric.check_pair(hosts))
        hosts[0]['cards'][fabric.BDFS[0]]['links']['9']['ack'] = 0
        self.assertTrue(fabric.check_pair(hosts))


if __name__ == "__main__":
    unittest.main()
