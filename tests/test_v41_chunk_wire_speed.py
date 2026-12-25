"""How fast the transfers of the prefill are between the two cards of a host (chunk_send.py, chunk_exchange.py), with packets of several sizes, and
those in both directions with several depths of their buffers.

    bin/rapidtt python -m tests.on_cards tests.test_v41_chunk_wire_speed --cards 2    # config/active.json: compact, "layout": "1x2"
    tools/sim 2 -m unittest tests.test_v41_chunk_wire_speed           # in a tree for 1x2 (tools/layout.py): only whether everything arrives
    tools/sim 4 -m unittest tests.test_v41_chunk_wire_speed           # a step of the prefill on two hosts with two cards: the same

To compare chunk_exchange with an older version in the same job, put that one beside it as rapidtt/u2_duplex_before.py and
rapidtt/kernels/u2_duplex_before.cpp, with this name in its _source()."""
from contextlib import contextmanager, nullcontext
import importlib
import importlib.util
import os
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.spec import LAYOUT
from rapidtt.v41 import chunk_send, chunk_exchange, chunk_fifos
from rapidtt.v41.chunk_edges import Edges, local_pairs
from rapidtt.v41.chunk_layer_four import _partial_beside
from rapidtt.v41.chunk_views import Panel
from rapidtt.v41.graph import Graph
from tests import v41_small
from tests.test_v41_chunk_exchange_cards import open_links
from tools import measure

SIMULATED = 'RAPIDTT_SIMULATED' in os.environ
PAGES = 256 if SIMULATED else 10240             # of 2 KiB
TIMES = 1 if SIMULATED else 24
SIZES = ((None, 2), (8192, 4), (10240, 5), (12288, 6), (15232, 7))            # bytes of a packet, pages that our kernels put into one
ROWS, EXPERTS, RESULT = 256, 6, 10              # of a frame, for a row, pages of a result
WAYS = 'dense', 'sparse', 'step', 'sums'
SEATS = (chunk_exchange.SEATS,) if SIMULATED else (3, 4, 6)
BEFORE = 'rapidtt.u2_duplex_before'
NOW = f'{chunk_exchange.SEATS} seats'
WHERE = (None, 'sparse', 'before'), (None, 'sparse', NOW), (None, 'step', NOW), (8192, 'sparse', NOW)            # of these: in which lines the lanes are
REPEATS, TURNS = (1, 1) if SIMULATED else (8, 2)


def words_of(rng, alive):
    """The words of the index for the 256 rows of a frame, and the rows of the results. alive: which results a card has."""
    index = np.full((ROWS, 16), 0xffffffff, 'I')
    index[:, 12:] = rng.integers(1 << 32, size=(ROWS, 4), dtype='I')
    index[:, :6][alive] = rng.integers(192, size=alive.sum(), dtype='I')
    index[:, 6:12][alive] = place = rng.permutation(ROWS*EXPERTS)[:alive.sum()].astype('I')
    return index, place


def frame(rng, alive):
    """What a card sends of its results y, one behind the other: the index, y, and what the other card has when it has got them."""
    index, place = words_of(rng, alive)
    gone = ~alive & (rng.random(alive.shape) < .1)                             # an expert of this card, but no result
    index[:, :6][gone], index[:, 6:12][gone] = 7, 1 << 31 | 7
    y = rng.integers(1 << 32, size=(ROWS*EXPERTS, RESULT*512), dtype='I')
    results = np.full((ROWS*EXPERTS, RESULT*512), 0x5a5a5a5a, 'I')               # no page without a result may change
    results[alive.reshape(-1)] = y[place]
    return index, y, np.concatenate([index.reshape(-1, 1, 512), results.reshape(ROWS//32, -1, 512)], 1).reshape(-1, 512)


def before_the_sums(rng, g, there, packet, y):
    """What v41_chunk_expert_partial gets and makes on a card for the 256 rows of a frame. there: the results that the other card has sent, in a packet with this content.
    Of the six experts of a row those with even numbers are on these two cards."""
    own = (packet.reshape(ROWS//32, -1, 512)[:, 0].reshape(ROWS, 16)[:, :6] == 0xffffffff) & (rng.random(there.shape) < 1/3)
    route = np.zeros((ROWS, 32), 'I')
    route[:, :6] = 2*rng.integers(192, size=(ROWS, EXPERTS)) + ~(own | there)
    return [g.const(route), g.const(words_of(rng, own)[0]), g.const(packet), y, g.empty(ROWS*RESULT, 512)]


@contextmanager
def opened(size, pack):
    """The two cards of a host with packets of `size` bytes, of which our kernels fill `pack` pages of 2 KiB: a graph for each card, and the links."""
    import ttnn as tt
    plain = tt.set_fabric_config

    def config(kind):
        if size is None or kind == tt.FabricConfig.DISABLED:
            return plain(kind)
        router = tt.FabricRouterConfig()
        router.max_packet_payload_size_bytes = size
        plain(kind, router_config=router)
    with patch.object(tt, 'set_fabric_config', config), patch.object(chunk_send, 'PACK', pack), v41_small.ranks(()) as (e,):
        if (there := int(tt.get_tt_fabric_max_payload_size_bytes())) != (size or 4352):
            raise ValueError(f'packets of {there} bytes')
        e.device, e.link, e.chunk_sockets = e.storage.dev, None, {}
        e.chunk_local = local_pairs(e.device)
        pins, _ = chunk_fifos.reserve(e)
        graphs = [Graph(e.storage, c, 32, []) for c in (0, 1)]
        yield graphs, Edges(e)
        for g in graphs:
            g.close()
        pins.clear()
        e.chunk_local.clear()
        e.chunk_duplex_local = None


@unittest.skipUnless(LAYOUT.shards == 2 and LAYOUT.ranks == 1 and 'RAPIDTT_TTNN' in os.environ, 'two cards of a host')
class WireSpeed(unittest.TestCase):
    def test_both_ways(self):
        """The two forms of chunk_exchange: all pages of a buffer, and the results of the experts for 256 rows, 1.5 for a row. The second also as a step of
        chunk_layer_four._retire_duplex, beside the sums of the frame before (v41_chunk_expert_partial), and those alone. Then a frame with every case: groups of 32 rows with
        none, with all, only in the first row, only in the last one."""
        for size, pack in SIZES[:2]:
            with self.subTest(size=size):
                self.both_ways(size, pack)

    def both_ways(self, size, pack):
        with opened(size, pack) as (graphs, edges):
            measure.CALLS.listen()              # which line sends which program: for self.where()
            rng = np.random.default_rng(1224)
            usual = [rng.random((ROWS, EXPERTS)) < .25 for _ in graphs]
            odd = usual[0].copy()
            odd[:32], odd[32:64], odd[64:96], odd[96:128], odd[-32:] = False, True, np.arange(32)[:, None] == 0, np.arange(32)[:, None] == 31, False
            words = [rng.integers(1 << 32, size=(PAGES, 512), dtype='I') for _ in graphs]
            frames = [[frame(rng, x) for x in some] for some in (usual, (odd, ~odd))]
            pages = ROWS//32*(1+32*EXPERTS*RESULT)
            plain = [[g.empty(PAGES, 512) for _ in range(2)] for g in graphs]
            y = [g.empty(ROWS*EXPERTS, RESULT*512) for g in graphs]
            index, packet = [g.empty(ROWS, 16) for g in graphs], [g.empty(pages, 512) for g in graphs]
            sums = [before_the_sums(rng, g, there, other[2], result)            # the frame before is the same one
                    for g, there, other, result in zip(graphs, usual[::-1], frames[0][::-1], y)]
            versions = {f'{n} seats': patch.object(chunk_exchange, 'SEATS', n) for n in SEATS}
            if importlib.util.find_spec(BEFORE):
                before = importlib.import_module(BEFORE)
                versions = {'before': patch.multiple(chunk_exchange, program=before.program, sparse_program=before.sparse_program)} | versions
            traces = {}

            def build(way):
                for g, x, results, table, room, ts in zip(graphs, plain, y, index, packet, sums):
                    g.ops.clear()
                    if way == 'dense':
                        edges.duplex_local(g, *x)
                    elif way == 'sums':
                        g.append(g.tt.generic_op, *_partial_beside(g, ts, 0, False))
                    else:
                        edges.duplex_sparse(g, results, table, room, co=_partial_beside(g, ts, 0, False) if way == 'step' else None)

            def fill(way, some):
                for c in (0, 1):
                    if way == 'dense':
                        v41_small.write(plain[c][0], words[c]), v41_small.write(plain[c][1], np.zeros_like(words[c]))
                    else:
                        v41_small.write(index[c], some[c][0]), v41_small.write(y[c], some[c][1])
                        v41_small.write(packet[c], np.full_like(some[c][2], 0x5a5a5a5a))

            def check(way, some):
                chunk_exchange.overdue(graphs)
                for c in (0, 1) if way != 'sums' else ():
                    got, want = (plain[c][1], words[1-c]) if way == 'dense' else (packet[c], some[1-c][2])
                    np.testing.assert_array_equal(v41_small.read(got), want)
            for way in WAYS:
                for name, version in versions.items() if way != 'sums' else (('', nullcontext()),):
                    with self.subTest(way=way, version=name), version:
                        build(way)
                        for some in frames if way == 'sparse' else frames[:1]:
                            fill(way, some)
                            self.run_all(graphs, 1)
                            check(way, some)
                        traces[way, name] = [g.record(g.ops*REPEATS) for g in graphs]
            sent = dict(dense=2048*PAGES, sums=0)
            results = 2048*(ROWS//32+RESULT*np.mean([x.sum() for x in usual]))
            for turn in range(TURNS):
                for (way, name), some in traces.items():
                    fill(way, frames[0])
                    self.replay(graphs, some, 1)
                    start = time.perf_counter()
                    self.replay(graphs, some, TIMES)
                    us = 1e6*(time.perf_counter()-start)/TIMES/REPEATS
                    print(f'BOTH WAYS {size or 4096:5} {way:6} {name:8} {us:7.1f} us {sent.get(way, results)/us/1e3:5.1f} GB/s in each direction', flush=True)
                    check(way, frames[0])
            if not SIMULATED:
                self.where(graphs, {f'packets of {size or 4096}, {way}, {name}': some for (way, name), some in traces.items() if (size, way, name) in WHERE})
            for some in traces.values():
                for g, trace in zip(graphs, some):
                    g.tt.release_trace(g.device, trace)

    def replay(self, graphs, traces, times):
        for _ in range(times):
            for g, trace in zip(graphs, traces):
                g.tt.execute_trace(g.device, trace, blocking=False)
        for g in graphs:
            g.tt.synchronize_device(g.device)

    def where(self, graphs, traces):
        """In which lines the lanes are (docs/measure.md)."""
        tt = graphs[0].tt
        both = SimpleNamespace(first=0, per_host=2, shape=(1, 2), meet=lambda: None, mesh=SimpleNamespace(
            get_device_id=lambda at: graphs[at[1]].device.get_device_id(tt.MeshCoordinate(0, 0))), tt=SimpleNamespace(
                MeshCoordinate=lambda *at: at, cluster=getattr(tt, 'cluster', None),
                synchronize_device=lambda mesh: [tt.synchronize_device(g.device) for g in graphs]))
        for name, some in traces.items():
            with measure.cores(both, name, steps=REPEATS*300):
                self.replay(graphs, some, 300)

    def test_sizes(self):
        for size, pack in SIZES[:2] if SIMULATED else SIZES:
            with self.subTest(size=size):
                self.speed(size, pack)

    def speed(self, size, pack):
        with opened(size, pack) as (graphs, edges):
            rng, said = np.random.default_rng(size), []
            words = rng.integers(1 << 32, size=(PAGES, 512), dtype='I')
            a, b = [[g.empty(PAGES, 512) for _ in range(2)] for g in graphs]

            def one_way():
                edges.between(*graphs, a[0], b[1], 'x')

            def both_ways():
                for g, (x, y) in zip(graphs, (a, b)):
                    edges.duplex_local(g, x, y)

            def small_ones():               # 64 KiB at a time
                for i in range(8):
                    edges.between(*graphs, Panel(a[0], i, PAGES//32), Panel(b[1], i, PAGES//32), f'x{i}')
            for what, build, sent in (('one way', one_way, PAGES), ('both ways', both_ways, 2*PAGES), ('64 KiB', small_ones, 256)):
                for g in graphs:
                    g.ops.clear()
                build()
                v41_small.write(a[0], words), v41_small.write(b[0], words[::-1].copy())
                for t in a[1], b[1]:
                    v41_small.write(t, np.zeros_like(words))
                self.run_all(graphs, 1)
                start = time.perf_counter()
                self.run_all(graphs, TIMES)
                us = 1e6*(time.perf_counter()-start)/TIMES
                said.append(f'{what} {us:.0f} us {2048*sent/us/1e3:.1f} GB/s')
                if what == 'both ways':
                    np.testing.assert_array_equal(v41_small.read(a[1]), words[::-1])
                if what != '64 KiB':
                    np.testing.assert_array_equal(v41_small.read(b[1]), words)
            chunk_exchange.overdue(graphs)
            print('WIRES', size, pack, '|', ' | '.join(said), flush=True)

    def run_all(self, graphs, times):
        for _ in range(times):
            for g in graphs:
                for fn, tensors, desc in g.ops:
                    fn(tensors, desc)
        for g in graphs:
            g.tt.synchronize_device(g.device)


@unittest.skipIf(LAYOUT.shards < 4, 'two hosts with two cards')
@v41_small.all_cards
class StepTest(unittest.TestCase):
    def test_step(self):
        """A step of chunk_layer_four._retire_duplex on every card, all in one program: the results of the experts between the cards of a host, sums between the
        hosts in one direction or in both, and the sums of the frame before."""
        rng, cards = np.random.default_rng(1225), [(r, c) for r in (0, 1) for c in (0, 1)]
        with v41_small.ranks(()) as engines:
            pins = open_links(engines)
            graphs = {(r, c): Graph(engines[r].storage, c, 32, []) for r, c in cards}
            alive = {at: rng.random((ROWS, EXPERTS)) < .25 for at in cards}
            frames = {at: frame(rng, x) for at, x in alive.items()}
            words = {at: rng.integers(1 << 32, size=(ROWS*RESULT, 512), dtype='I') for at in cards}
            y, index, packet, out, into = ({at: g.empty(*shape) for at, g in graphs.items()} for shape in (
                (ROWS*EXPERTS, RESULT*512), (ROWS, 16), (ROWS//32*(1+32*EXPERTS*RESULT), 512), (ROWS*RESULT, 512), (ROWS*RESULT, 512)))
            for (r, c), g in graphs.items():
                v41_small.write(y[r, c], frames[r, c][1]), v41_small.write(index[r, c], frames[r, c][0]), v41_small.write(out[r, c], words[r, c])
            for ways in (1, 0), (0, 1), (1, 1):                                 # does rank 0 send, does rank 1
                with self.subTest(ways=ways):
                    for (r, c), g in graphs.items():
                        edges = Edges(engines[r])
                        v41_small.write(packet[r, c], np.full(tuple(packet[r, c].shape), 0x5a5a5a5a, 'I')), v41_small.write(into[r, c], np.zeros_like(words[r, c]))
                        g.ops.clear()
                        sums = _partial_beside(g, before_the_sums(rng, g, alive[r, 1-c], frames[r, 1-c][2], y[r, c]), 0, False)
                        edges.duplex(g, out[r, c], into[r, c], pages=[ROWS*RESULT*ways[k] for k in (r, 1-r)], co=sums,
                                     pipe=edges.duplex_sparse(g, y[r, c], index[r, c], packet[r, c], defer=True))
                    for g in graphs.values():
                        for fn, tensors, desc in g.ops:
                            fn(tensors, desc)
                    for g in graphs.values():
                        g.tt.synchronize_device(g.device)
                    chunk_exchange.overdue(graphs.values())
                    for r, c in cards:
                        np.testing.assert_array_equal(v41_small.read(packet[r, c]), frames[r, 1-c][2])
                        np.testing.assert_array_equal(v41_small.read(into[r, c]), words[1-r, c]*ways[1-r])
            for g in graphs.values():
                g.close()
            pins.clear()
            for e in engines:
                e.chunk_sockets.clear(), e.chunk_duplex.clear(), e.chunk_local.clear()
                e.chunk_duplex_local = None


if __name__ == '__main__':
    unittest.main()
