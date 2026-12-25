"""Check owner queue dependencies and fabric payloads without TT hardware."""
from collections import defaultdict
from itertools import count
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from rapidtt.spec import HUB, LEAF
from rapidtt.spec.kernels import choose
from rapidtt.v41 import hyper_order, expert_fold
from rapidtt.v41.direct_wire import BESIDE, KINDS
from rapidtt.v41.edges import Edges
from rapidtt.v41.graph import Graph, Storage
from tests.v41_transfers import CARD, KIND, PIECE, PIECES, SOURCE, TARGET, sends, waits


def mixes(g, h, prefix, gates):
    g.append('mixes', [h, gates], prefix)


class Queue(Graph):
    input = staticmethod(str)

    def linear(self, src, name, dst):
        self.append('linear', [src, dst], name)

    def op(self, name, tensors, args=(), **opts):
        self.append(name, tensors, (args, opts['work']))


@patch('rapidtt.v41.hyper_order.mixes', mixes)
class BranchTests(TestCase):
    def queues(self, rank):
        from tests.v41_graph import fabric
        tt, addresses = Mock(), count(64, 64)

        def empty(shape, dtype, **kw):
            at = next(addresses)
            return SimpleNamespace(shape=shape, dtype=dtype, buffer_page_size=lambda: shape[1]*4, buffer_address=lambda: at)
        tt.empty.side_effect = empty
        tt.RuntimeArgs.side_effect = lambda: defaultdict(dict)
        tt.KernelDescriptor.side_effect = SimpleNamespace
        cards = [SimpleNamespace(), SimpleNamespace()]
        dev = SimpleNamespace(tt=tt, cards=cards, **fabric(tt, cards))
        self.storage = Storage(dev, rank, 32)
        self.edges = Edges(dev, rank)
        self.assertEqual(tt.create_socket_pair.call_count, 4)
        cores = {c.args for c in tt.CoreCoord.call_args_list}
        self.assertEqual(len(cores), 8)  # Two connections per payload socket.
        self.assertTrue(cores.isdisjoint({(0, 0), (1, 0)}))  # Host control.
        # Include both directions. Stay below the old seven-FIFO L1 request.
        sizes = [c.args[1] for c in tt.SocketMemoryConfig.call_args_list]
        self.assertEqual(sizes[0], 8192)                    # the logits
        self.assertEqual(sum(sizes[1:]), 2*16384+2*1024)

    def group(self, batch, layer):
        order = []
        g, p = [Queue(self.storage, card, batch, order) for card in (0, 1)]
        g.layer = p.layer = layer
        return SimpleNamespace(g=g, peer=p, edges=self.edges,
                               h=g.empty(batch, 20480), gates=g.empty(batch, 32),
                               hc_on_owner=choose('gates.card', rows=batch) == 'hub')

    def check_direct(self, send, wait, sender, src, dst):
        """A transfer without a socket: a program that sends, one that waits."""
        (side, args), = sends(send[2])
        self.assertEqual((side, args[CARD]), (BESIDE, 1-sender))
        self.assertEqual((args[SOURCE], args[TARGET]), (src.buffer_address(), dst.buffer_address()))
        self.assertEqual(args[PIECE]*args[PIECES], src.shape[0]*src.buffer_page_size())
        self.assertEqual(args[PIECE]*args[PIECES], dst.shape[0]*dst.buffer_page_size())
        self.assertEqual(list(waits(wait[2])), [args[KIND]])
        self.assertGreaterEqual(args[KIND], KINDS)      # not one of the other host's
        self.assertIs(wait[1][-1], dst)

    def test_old_gates_until_join_and_exact_local_payloads(self):
        for layer in (1, 14, 20, 39):
            self.queues(layer//20)
            direct = self.edges.tt.generic_op
            prefix = f'blk.{layer}.'
            for b in (1, 2, 3, 9, 15, 16):
                group = self.group(b, layer)
                g, p = group.g, group.peer
                for branch, start, finish in (('attn', hyper_order.launch, hyper_order.join),
                                               ('ffn', hyper_order.begin_ffn, hyper_order.end_ffn)):
                    i, j = len(g.ops), len(p.ops)
                    start(group, prefix)
                    # The independent owner work still has the previous gates.
                    self.assertEqual([op[0] for op in g.ops[i:]], [direct])
                    g.append(branch, group.gates, None)
                    finish(group)
                    main, peer = g.ops[i:], p.ops[j:]
                    self.assertEqual([op[0] for op in main], [direct, branch, direct])
                    self.assertEqual([op[0] for op in peer], [direct, 'mixes', direct])
                    state, gates = peer[1][1]
                    self.assertEqual(peer[1][2], prefix+'hc_'+branch+'_')
                    self.assertIsNot(gates, group.gates)
                    self.assertEqual(gates.shape, [b, 32])
                    self.check_direct(main[0], peer[0], HUB, group.h, state)
                    self.check_direct(peer[-1], main[-1], LEAF, gates, group.gates)

    def test_the_owner_computes_its_gates_behind_the_branch(self):
        for layer in (14, 20):
            self.queues(layer//20)
            for b in range(4, 9):
                group = self.group(b, layer)
                g, p = group.g, group.peer
                for branch, start, finish in (('attn', hyper_order.launch, hyper_order.join),
                                               ('ffn', hyper_order.begin_ffn, hyper_order.end_ffn)):
                    i = len(g.ops)
                    start(group, f'blk.{layer}.')
                    self.assertEqual(len(g.ops), i)         # the branch still consumes the previous gates
                    g.append(branch, group.gates, None)
                    finish(group)
                    self.assertEqual([op[0] for op in g.ops[i:]], [branch, 'mixes'])
                    self.assertEqual(g.ops[-1][1:], ([group.h, group.gates], f'blk.{layer}.hc_{branch}_'))
                self.assertFalse(p.ops)                     # nothing crosses the link to the leaf

    def test_group_isolation(self):
        self.queues(1)
        a, b = self.group(3, 20), self.group(3, 20)
        def buffers(group):
            g, p = group.g, group.peer
            hyper_order.launch(group, 'blk.20.')
            hyper_order.join(group)
            tx, rx = p.ops[-1][1][-1], g.ops[-1][1][-1]
            self.check_direct(p.ops[-1], g.ops[-1], LEAF, tx, rx)
            expert_fold.prepare_return(p, 'map', 'shared')
            transfer = expert_fold.local_return(self.edges.direct, p, g)
            packet, ep = transfer.source.tensor, transfer.target.tensor
            expert_fold.send_return(self.edges.direct, p, transfer, 'whole')
            self.edges.direct.wait(g, transfer)
            self.assertIs(packet, p.ep_tx[0])
            self.assertIsNot(ep, rx)
            self.assertIsNot(packet, tx)
            self.check_direct(p.ops[-1], g.ops[-1], LEAF, packet, ep)
            return tx, rx
        first, other, reused = buffers(a), buffers(b), buffers(a)
        for x, y, z in zip(first, other, reused, strict=True):
            self.assertIsNot(x, y)
            self.assertIs(x, z)

    def test_nonowner_never_starts_a_branch(self):
        self.queues(0)
        group = self.group(1, 20)
        for start in (hyper_order.launch, hyper_order.begin_ffn):
            with self.assertRaises(ValueError):
                start(group, 'blk.20.')
        self.assertFalse(group.g.order)
