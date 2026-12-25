"""Two-connection payload sockets in edges.Edges (transport only)."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from rapidtt.v41.direct_wire import Board
from rapidtt.v41.edges import Edges, PAYLOAD_LINKS


class EdgeConfigTests(TestCase):
    def edges(self, rank):
        tt = Mock()
        tt.MeshCoreCoord.side_effect = lambda dev, core: core
        tt.CoreCoord.side_effect = lambda x, y: (x, y)
        tt.SocketConnection.side_effect = lambda a, b: (a, b)
        tt.SocketMemoryConfig.side_effect = lambda kind, size: size
        tt.SocketConfig.side_effect = lambda conns, size, **ranks: (tuple(conns), size, ranks)
        tt.MeshSocket.side_effect = lambda dev, cfg: ('host', cfg)
        tt.create_socket_pair.side_effect = lambda a, b, cfg: (('tx', a, b, cfg), ('rx', a, b, cfg))
        board = Board(SimpleNamespace(buffer_address=lambda: 0x90000), None)
        return Edges(SimpleNamespace(tt=tt, cards=['card0', 'card1'], boards=[board]*2), rank)

    def test_payload_two_links_metadata_one(self):
        for rank in (0, 1):
            e = self.edges(rank)
            cores = []
            self.assertEqual(set(e.host), {(0, 2048)})          # the logits go one way only
            for (sender, pitch), (_, cfg) in e.host.items():
                conns, size, ranks = cfg
                self.assertEqual(ranks, dict(sender_rank=sender, receiver_rank=1-sender))
                self.assertEqual(len(conns), PAYLOAD_LINKS if pitch == 2048 else 1)
                self.assertEqual(size, 4*pitch if pitch == 2048 else 8*pitch)
                cores += [a for a, b in conns]
            for (sender, pitch), (tx, rx) in e.local.items():
                _, a, b, (conns, size, ranks) = tx
                self.assertEqual((a, b), ('card0', 'card1') if sender == 0 else ('card1', 'card0'))
                self.assertIs(rx[3], tx[3])
                self.assertEqual(len(conns), PAYLOAD_LINKS if pitch == 2048 else 1)
                self.assertEqual(size, 8*pitch)
                self.assertTrue(all(x == y for x, y in conns))  # same core on both cards
                cores += [x for x, y in conns]
            # 8 distinct cores, never the link sockets' (0,0)/(1,0).
            self.assertEqual(len(cores), 8)
            self.assertEqual(len(set(cores)), 8)
            self.assertTrue(set(cores).isdisjoint({(0, 0), (1, 0)}))
            # The original cores keep their roles as the first connection.
            self.assertEqual(e.local[0, 2048][0][3][0][0][0], (7, 0))
            self.assertEqual(e.local[1, 2048][0][3][0][0][0], (0, 1))
            self.assertEqual(e.host[0, 2048][1][0][0][0], (3, 0))
