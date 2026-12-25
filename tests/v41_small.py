"""What the tests of the layouts with fewer cards share (test_small_*.py): real TT-NN and our kernels on simulated cards.

A test has one answer for all layouts, the one of two hosts with two cards. Some tests know it. The others get it from this tree,
which is for 2x2 and leaves it in build/small/, and the copies of tools/layout.py compare:

    tests="tests.test_v41_small_experts tests.test_v41_small_head tests.test_v41_small_attention tests.test_v41_small_matrices"
    tools/sim 4 -m unittest $tests
    export RAPIDTT_SMALL=$PWD/build/small
    cd "$(python3 -B tools/layout.py 1x1)" && tools/sim 1 -m unittest $tests                # or 1x2 and 2x1 with two cards

This process has the cards of all ranks, and an engine for each: the sockets between the hosts are pairs, as those within a host.
"""
from contextlib import contextmanager
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zlib import crc32

import numpy as np

from rapidtt.spec import HUB, LAYOUT, MODEL, PRECISION, STATE
from rapidtt.v41 import bfp, dense_pages, direct_wire, kv_plan, parallel, index_quarters, weight_shares
from rapidtt.v41.card_mesh import KERNEL_RING, WORKER_L1
from rapidtt.v41.direct_wire import Board
from rapidtt.v41.edges import Edges
from rapidtt.v41.executor import Group
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.step_commands import Commands
from rapidtt.v41.weight_stream import OUTPUT, QKV, allocate_expert_mailbox, place
from tests import kv_formats

ROOT = Path(__file__).resolve().parents[1]
ANSWERS = Path(os.getenv('RAPIDTT_SMALL', ROOT/'build/small'))
A, INDEX = MODEL.attention, MODEL.index

all_cards = unittest.skipUnless(os.getenv('RAPIDTT_SIMULATED') == str(LAYOUT.shards), f'tools/sim {LAYOUT.shards}')


# ---- tensors ---------------------------------------------------------------------------------------------------------------
def write(tensor, data):
    """New rows for a tensor: its bytes, in an array of any type."""
    import ttnn as tt
    spec = tt.TensorSpec(tensor.shape, tensor.dtype, tt.ROW_MAJOR_LAYOUT)
    tt.copy_host_to_device_tensor(tt.host_tensor_from_bytes(np.ascontiguousarray(data).reshape(-1).view('B'), spec), tensor)


def read(tensor, dtype='I'):
    return tensor.cpu().to_numpy().view(dtype)


def digest(rows):
    """A number for every row."""
    return np.array([crc32(row) for row in np.ascontiguousarray(rows)])


# ---- weights ---------------------------------------------------------------------------------------------------------------
# The matrices that are streamed from GDDR: outputs and inputs. That of Q_a has the keys and values, too.
MATRICES = {'attn_q_a.weight': QKV[0][:2], 'attn_q_b.weight': QKV[1][:2],
            'attn_output_a.weight': (OUTPUT[0][0], OUTPUT[0][1]), 'attn_output_b.weight': OUTPUT[1][:2],
            'engram_kv.weight': (MODEL.ngram_kv_dim, MODEL.ngram.width), 'output.weight': (MODEL.vocab, MODEL.hidden)}
# The others, in FP32
SHAPES = {'attn_norm': (MODEL.hidden,), 'attn_sinks': (A.heads,), 'attn_q_a_norm': (A.q_rank,), 'attn_kv_a_norm': (A.kv_dim,),
          'attn_compressor_norm': (A.kv_dim,), 'attn_compressor_kv': (A.kv_dim, MODEL.hidden),
          'attn_compressor_gate': (A.kv_dim, MODEL.hidden), 'indexer.k_norm': (INDEX.dim,), 'indexer.attn_k': (INDEX.dim, A.kv_dim),
          'indexer.attn_q_b': (INDEX.heads*INDEX.dim, A.q_rank), 'indexer.proj': (INDEX.heads, MODEL.hidden),
          'hc_attn_fn': (MODEL.hc.gates, MODEL.streams_dim), 'hc_attn_scale': (3,), 'hc_attn_base': (MODEL.hc.gates,)}


def pages(name, n, k, bits):
    """A random matrix as bfp.compress leaves it: tiles of 64 exponents and then the numbers, here of up to 2/sqrt(k)."""
    size = bfp.page_bytes(bits)
    x = np.random.default_rng(crc32(name.encode())).integers(256, size=(n//32*(k//256 | 1)*8, size//8), dtype='B')
    x[:, :64] = x[:, :64] % 8 + 120-int(np.log2(k)/2)
    byte = np.arange(256, dtype='B')                    # one or two numbers. There is no negative zero
    for shift in range(0, 8, bits):
        byte[(byte >> shift) % (1 << bits) == 1 << bits-1] ^= 1 << shift+bits-1
    x[:, 64:] = byte[x[:, 64:]]
    return x.reshape(-1, size).view('I')


class Cards:
    """The cards of a rank with random weights: what the graphs and weight_shares.pin need of Resident."""
    expert_set, weight_pages = object(), None                 # the graphs are those of the target

    def __init__(self, tt, cards, rank, layers):
        self.tt, self.cards, self.rank, self.layers = tt, cards, rank, layers
        self.expert_mailboxes = [allocate_expert_mailbox(tt, c) for c in cards]
        self.boards = [Board.make(tt, c) for c in cards] if LAYOUT.shards > 1 else []
        self.pinned, self.dense_bits, self.tp_segments, self.pin_bytes = {}, {}, {}, [0]*LAYOUT.cards
        self.weights = []                               # keeps every buffer alive
        self.tp_index = {}                              # weight_shares._scatter
        for layer in layers:
            owner, name = LAYOUT.layer_rank(layer), f'blk.{layer}.indexer.attn_q_b.weight'
            if owner != rank and MODEL.layers[layer].mixer.lookup:
                first = np.cumsum((0, *index_quarters.query_split(owner)))
                self.tp_index[name] = self.weight(name)[first[LAYOUT.shard(rank, HUB)]:first[LAYOUT.shard(rank, HUB)+LAYOUT.cards]]
        self.store = SimpleNamespace(tensors={f'blk.{l}.{s}.weight': SimpleNamespace(kind=0, shape=shape)
                                              for l in layers for s, shape in SHAPES.items() if len(shape) == 2})

    def weight(self, name):
        shape = SHAPES[name.split('.', 2)[2].removesuffix('.weight')]
        x = np.random.default_rng(crc32(name.encode())).standard_normal(shape, 'f')
        return x*np.float32(shape[1]**-.5) if len(shape) == 2 else 1+x/4 if 'norm' in name else x/4

    def pin(self, card, buf):
        self.weights.append(place(self.tt, self.cards[card], buf))
        return self.weights[-1].buffer_address()

    def load(self, name, *others):
        """This rank's part of a matrix, which others have as well."""
        role = name if name == 'output.weight' else name.split('.', 2)[2]
        layer, short = dense_pages.Store._resolve(name)
        (n, k), bits = MATRICES[role], PRECISION.bits(dense_pages.PARTS[short], layer)
        buf, split = pages(role, n, k, bits), parallel.partition(name)
        if split:
            first = sum(split[:LAYOUT.shard(self.rank, HUB)])
            self.tp_segments[name] = parallel.slice_pages(buf, n, k, first, sum(parallel.of_rank(split, self.rank)))
            weight_shares.pin(self, self.rank, SimpleNamespace(name=name, shape=(n, k)), self.dense_bits)
        elif LAYOUT.layer_rank(layer) == self.rank:
            address = self.pin(HUB, buf)
            self.pinned[name], self.dense_bits[HUB, address] = (HUB, n, k, address), bits
        for other in others:
            self.pinned.update({at.replace(name, other): entry for at, entry in self.pinned.items() if at.startswith(name)})


# ---- the ranks -------------------------------------------------------------------------------------------------------------
class Links(Edges):
    """The sockets of a rank whose neighbour is in the same process."""
    def __init__(self, dev):
        self.wanted = []                                # the configurations of the sockets between the hosts
        with patch.object(dev.tt, 'MeshSocket', lambda card, config: self.wanted.append(config)):
            super().__init__(dev, dev.rank)

    @classmethod
    def of(cls, devs):
        links = [cls(dev) for dev in devs]
        for key, config in zip(links[0].host, links[0].wanted):
            sender, receiver = key[0], 1-key[0]
            links[sender].host[key], links[receiver].host[key] = devs[0].tt.create_socket_pair(
                devs[sender].cards[HUB], devs[receiver].cards[HUB], config)
        return links


def open_card(test, **dev):
    """One card, as the device of a rank that has no weights but those of `dev`."""
    import ttnn as tt
    card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=64 << 20)
    test.addCleanup(tt.close_mesh_device, card)
    return SimpleNamespace(tt=tt, cards=[card], **dev)


@contextmanager
def ranks(layers):
    """An engine for each rank of this layout, as far as Group needs one."""
    n = LAYOUT.shards
    shape, mesh = {1: ((1, 1), None), 2: ((1, 2), '1x2'), 4: ((2, 2), '2x2-one-host')}[n]
    limit = patch.object(direct_wire, 'LIMIT', 100)     # what does not come in 10^8 clocks, minutes of a simulator, does not come
    os.environ.update(TT_METAL_INSPECTOR='0', TT_METAL_INSPECTOR_RPC='0')
    if mesh:
        os.environ.update(TT_MESH_ID='0', TT_MESH_HOST_RANK='0', TT_MESH_GRAPH_DESC_PATH=str(ROOT/f'config/mesh/{mesh}.textproto'))
    import ttnn as tt
    if mesh:
        tt.set_fabric_config(tt.FabricConfig.FABRIC_2D)
    whole = tt.open_mesh_device(mesh_shape=tt.MeshShape(*shape), trace_region_size=256 << 20, worker_l1_size=WORKER_L1-KERNEL_RING)
    cards = whole.create_submeshes(tt.MeshShape(1, 1))
    engines = []
    try:
        devs = []
        for rank in range(LAYOUT.ranks):
            own = cards[LAYOUT.shard(rank, HUB):][:LAYOUT.cards]
            devs.append(Cards(tt, own, rank, layers))
        for dev, links in zip(devs, Links.of(devs)):
            engines.append(SimpleNamespace(storage=Storage(dev, dev.rank, kv_plan.SLOTS), edges=links, engram=None, draft=None,
                                           coverage=None, small_index=False, scan4=False))
        with limit:
            yield engines
    finally:
        for e in engines:
            e.edges.close()
            e.storage.close()
            vars(e.storage.dev).clear()
        engines.clear()
        for card in whole, *cards:
            tt.close_mesh_device(card)
        if mesh:
            tt.set_fabric_config(tt.FabricConfig.DISABLED)      # for a test with one card


# ---- programs --------------------------------------------------------------------------------------------------------------
def record(graphs, order):
    """Run the programs of all graphs of one card in their order, then record them. Returns what repeats them."""
    g = graphs[0]
    ops = [q.ops[i] for q, i in order]
    for fn, tensors, desc in ops:
        fn(tensors, desc)
    trace = g.trace = g.record(ops)
    return lambda: g.tt.execute_trace(g.device, trace, blocking=False)


class Programs:
    """What append() of a test puts into the queues of a group on every rank, and copies of the results."""
    def __init__(self, engines, rows):
        self.engines, self.rows, self.groups, self.commands, self.transfers, self.kept = engines, rows, [], [], [], {}
        for engine in engines:
            order = []
            group = Group(engine, rows, order)
            order.clear()                               # the embedding: the test writes the inputs
            transfers = engine.edges.begin(*parallel.cards(group))
            self.append(group)
            engine.edges.finish()
            self.groups.append(group)
            self.transfers.append(transfers)
            self.commands.append(Commands(parallel.cards(group), order))

    def keep(self, g, name, tensor):
        """A copy of what the programs up to here leave in a tensor."""
        self.kept[name] = g.empty(tensor.shape[0], tensor.buffer_page_size()//4)
        g.copy(tensor, self.kept[name])

    def run(self):
        """The first time program by program, then from their records."""
        if any([c.submit() for c in self.commands]):
            for c in self.commands:
                c.capture()
        if faults := self.faults():
            raise RuntimeError('; '.join(faults))

    def faults(self):
        """What the cards have to say about transfers that did not come."""
        return [text for e, t in zip(self.engines, self.transfers) if e.edges.direct for text in e.edges.direct.faults(t)]

    def close(self):
        for c in self.commands:
            c.close()
        for group in self.groups:
            for g in parallel.cards(group):
                g.close()


# ---- what the attention remembers ------------------------------------------------------------------------------------------
def past(plane, positions):
    """Random rows of a plane, in its own format, for a sequence of so many positions."""
    rng = np.random.default_rng(crc32(plane.name.encode()))
    kind = plane.name.split('.')[1]
    n = plane.rows if plane.rows else plane.rows_of(-(-positions//plane.ratio))
    if kind == 'tiles':                                 # BFP8 of FP4 numbers: 64 exponents, 1,024 magnitudes with a sign
        x = np.empty((n, plane.words*4), 'B')
        x[:, :64] = rng.integers(125, 129, (n, 64))
        size = np.array([0, 8, 16, 24, 32, 48, 64, 96], 'B')[rng.integers(8, size=(n, 1024))]
        x[:, 64:] = size | (rng.integers(2, size=size.shape, dtype='B') << 7)*(size > 0)
        return x.view('I')
    if kind == 'global':
        return kv_formats.encode(rng.standard_normal((n, A.kv_dim), 'f'))
    x = rng.standard_normal((n, plane.words), 'f')
    return {'window': kv_formats.official_fp8, 'keys': kv_formats.official_mxfp4, 'partial': np.asarray}[kind](x)


def planes(engine):
    """(graph for one row, plane, its buffer) for all planes of the test's layers on the cards of a rank."""
    storage = engine.storage
    for card in range(LAYOUT.cards):
        g = Graph(storage, card, 1, [])
        for plane in STATE:
            if plane.layer in storage.dev.layers and LAYOUT.has_plane(storage.rank, card, plane):
                yield g, plane, g.cache(plane.name, *kv_plan.plane_shape(plane, storage.slots))


def rows(g, tensor, first, n, data=None):
    """Some rows of a long tensor, or new ones for it."""
    part = g.empty(n, tensor.shape[1])
    if data is not None:
        write(part, data)
        parallel.slice_copy(g, part, tensor, dest=first, pages=n)
    else:
        parallel.slice_copy(g, tensor, part, start=first, pages=n)
    for fn, tensors, desc in g.ops:
        fn(tensors, desc)
    g.ops.clear()
    return read(part)


def begin(engines, positions):
    """Give all cards the same past."""
    for engine in engines:
        for g, plane, tensor in planes(engine):
            data = past(plane, positions)
            rows(g, tensor, 0, len(data), data)


# ---- answers ---------------------------------------------------------------------------------------------------------------
class Answers:
    """The arrays of a test with two hosts and two cards. There it leaves them for the other layouts, which have to repeat all."""
    def __init__(self, test, name):
        self.test, self.path, self.mine = test, ANSWERS/f'{name}.npz', LAYOUT.name == '2x2'
        if not self.mine and not self.path.is_file():
            test.fail(f'{self.path} does not exist: run this test for 2x2 first')
        self.arrays, self.seen = {} if self.mine else np.load(self.path), set()

    def check(self, name, value):
        name, value = str(name), value.copy()
        self.seen.add(name)
        with self.test.subTest(name):
            np.testing.assert_array_equal(value, self.arrays.setdefault(name, value) if self.mine else self.arrays[name])

    def close(self):
        if self.mine:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(self.path, **self.arrays)
        self.test.assertEqual(self.seen, set(self.arrays))
