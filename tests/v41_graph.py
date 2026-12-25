"""What tests of the graphs share: graphs and engines without a card, and small steps on a card."""
from collections import defaultdict
from types import SimpleNamespace as NS

import numpy as np

from rapidtt.v41 import bfp, reference_experts, parallel
from rapidtt.v41.direct_wire import Board
from rapidtt.v41.engram import Engram
from rapidtt.v41.kv_plan import LONG_CONTEXT
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.edges import Edges
from rapidtt.spec import LAYOUT, NGRAM
from tests import test_v41_weight_stream
from tests.test_v41_hyper_order import Queue
from tests.test_v41_compressor_inputs import Plan as Words


class Plan(Graph):
    """A graph whose buffers have a shape and an address of their own, and no contents."""
    def alloc(self, rows, width, dtype):
        t = NS(shape=(rows, width), dtype=dtype)
        t.buffer_address = lambda: id(t)
        t.buffer_page_size = lambda: width*(2 if dtype == self.tt.bfloat16 else 4)
        return t

    def const(self, data):
        return self.empty(*data.shape)


class PacketPlan(Words):
    """... and whose constants keep their words and whose tensors know their page size."""
    linear = Queue.linear

    def alloc(self, rows, width, dtype):
        t = super().alloc(rows, width, dtype)
        t.buffer_page_size = lambda: width*(2 if dtype == self.tt.bfloat16 else 4)
        return t

    def input(self, name):
        for suffix, width in (('_scale.weight', 16), ('_base.weight', 32), ('.bias', 384), ('_norm.weight', 5120)):
            if name.endswith(suffix):
                return self.empty(1, width)
        raise AssertionError(name)


class Places(dict):
    """Every address that comes up in a step has a number. The same buffers have other addresses in another step, but the same numbers: also those that only
    the arguments of a program name, as the place of a transfer on the other card."""
    def __call__(self, value):
        return ('at', self.setdefault(value, len(self))) if isinstance(value, int) and value >= 1 << 28 else value


def socket(cores=((6, 0),)):
    """A socket with a connection on each of these cores. Kernels that drive the links themselves ask for its fabric nodes."""
    return NS(get_active_cores=lambda: [NS(core_coord=NS(x=x, y=y), device_coord=0) for x, y in cores],
              get_connection_config=lambda: [0]*len(cores), get_config_buffer_address=lambda: 0x5400,
              get_fabric_node_id=lambda role, coord: NS(chip_id=0, mesh_id=0))


def fabric(tt, cards):
    """What Edges needs of TT-NN and of the device."""
    tt.MeshSocket.side_effect = lambda *args: socket()
    tt.create_socket_pair.side_effect = lambda *args: (socket(), socket())
    tt.get_fabric_config.return_value = tt.FabricConfig.FABRIC_2D
    tt.get_tt_fabric_max_payload_size_bytes.return_value = 4352
    tt.get_fabric_kernel_defines.return_value = [('FABRIC_2D', '1')]
    tt.setup_fabric_connection.return_value = [1, 2, 3]
    tt.FabricNodeId = lambda mesh, chip: NS(mesh_id=mesh, chip_id=chip)
    tt.ProgramDescriptor = lambda kernels=(), cbs=(), semaphores=(): NS(kernels=kernels, cbs=cbs, semaphores=semaphores)
    for card in cards:
        card.worker_core_from_logical_core = lambda core: core
    return dict(boards=[Board(NS(buffer_address=lambda: 0x90000), NS(buffer_address=lambda: 0x40, shape=(1, 48), card=i)) for i in range(len(cards))])


def packet_engine(rank):
    """What a graph needs of an engine that serves, with a few weights."""
    tt, card, _ = test_v41_weight_stream.StreamPlanTests._descriptor_fixture()
    tt.ComputeConfigDescriptor.side_effect = NS
    cards = [card]*LAYOUT.cards
    dev = NS(tt=tt, cards=cards, **fabric(tt, cards), weight_pages=None, ram={}, kinds=[(16, 16, 17)]*40,
             plan=NS(bank=np.zeros((40, 384, 4), 'I')), pinned={}, shared=[(64, 128, 192)]*40)
    return NS(storage=Storage(dev, rank, 1), edges=Edges(dev, rank), engram=None, draft=None, coverage=None)


def charge(rows, pitch):
    # Eight banks and 64-byte DRAM page alignment. Even a one-row weight
    # costs one full page per bank in the contiguous-free-space budget.
    return ((rows+7)//8*8) * ((pitch+63)//64*64)


class Census(Graph):
    """A graph that adds up what its buffers cost in DRAM."""
    def alloc(self, rows, width, dtype):
        pitch = width * (2 if dtype == self.tt.bfloat16 else 4)
        size = charge(rows, pitch)
        self.dev.used[self.card] += size
        return NS(shape=(rows, width), dtype=dtype, cost=size,
                  buffer_address=lambda: 16384, buffer_page_size=lambda: pitch)

    def const(self, data):
        assert data.dtype.itemsize == 4 and data.ndim == 2
        return self.empty(*data.shape)


# Shape of the matrices that are divided over the cards, and stripes on each if there are four.
MATRICES = {'attn_q_b.weight': ((32768, 1280), (256,)*4),
            'attn_output_a.weight': ((8192, 4096), (64,)*4),
            'attn_output_b.weight': ((5120, 8192), (40,)*4),
            'engram_kv.weight': ((25600, 6144), (200,)*4),
            'output.weight': ((129280, 5120), (1128, 1112, 944, 856))}


def engine(rank, width=8):
    """The engine that serves, on one rank, with weights that have a shape and an address but no numbers."""
    e = packet_engine(rank)
    e.storage.context = LONG_CONTEXT
    e.micro = width
    dev = e.storage.dev
    tt = dev.tt
    tt.SocketMemoryConfig.reset_mock()
    e.edges = Edges(dev, rank)
    dev.used = [0]*LAYOUT.cards
    # Keep only descriptor sizes, not thousands of Mock call histories.
    tt.RuntimeArgs = lambda: defaultdict(dict)
    tt.TensorAccessorArgs = lambda x: NS(get_compile_time_args=lambda: [], get_common_runtime_args=lambda: [])
    tt.KernelDescriptor = tt.ComputeConfigDescriptor = NS
    tt.CBDescriptor = lambda size, *args: size
    tt.CoreCoord = lambda x, y: NS(x=x, y=y)
    for name in ('CoreRange', 'CoreRangeSet', 'CBFormatDescriptor', 'TileDescriptor',
                 'DataMovementConfigDescriptor', 'ReaderConfigDescriptor', 'WriterConfigDescriptor'):
        setattr(tt, name, lambda *args: None)
    tt.uint32, tt.float32, tt.bfloat16 = 'u', 'f', 'b'
    # Mailboxes and the panels of the heads are sharded in L1, not charged to DRAM.
    tt.host_tensor_from_bytes.return_value.to.return_value = NS(cost=0, buffer_address=lambda: 0x80000)
    dev.expert_set = NS(warm_packet=1920, mid=[0x60000]*2, bits=lambda l, i: 0x90, wire_bits=lambda l, i: 0xf0,
                  parts=lambda l, i: (72*21*2560, 72*21*2560, 160*9*4608))
    dev.panel_cache = False
    dev.plan.bank[:, rank, :] = (0x91, 64, 128, 192)
    if LAYOUT.cards > 1:
        dev.mirror_layers = set(range(40))
        dev.mirror_bank = {(layer, rank): (0x10000, 0x20000, 0x30000) for layer in range(40)}
    dev.expert_mailboxes = [NS(buffer_address=lambda: 0x40000)]*LAYOUT.cards
    # O_a and O_b are BFP4, Q_a, Q_b, the head and the n-grams BFP8, the shared expert BFP4.
    dev.dense_bits = {(card, ptr): bits for card in range(LAYOUT.cards) for ptr, bits in ((16384, 8), (32768, 4))}
    dev.dense_bits.update({(LAYOUT.shared_card, ptr): 4 for ptr in (64, 128, 192)})
    dev.store = NS(tensors={}, ngram=NGRAM, engram=dict(rows=768_022_850))
    shapes = dev.store.tensors
    for layer in range(40):
        prefix = f'blk.{layer}.'
        shapes.update({prefix+name+'.weight': NS(kind=0, shape=shape) for name, shape in (
            ('hc_attn_fn', (24, 20480)), ('hc_ffn_fn', (24, 20480)), ('ffn_gate_inp', (384, 5120)))})
        if layer in (2, 8, 14, 20):
            shapes.update({prefix+f'attn_compressor_{part}.weight': NS(kind=0, shape=(512, 5120))
                           for part in (('kv', 'gate') if layer < 20 else ('kv',))})
            shapes[prefix+'indexer.attn_k.weight'] = NS(kind=30, shape=(128, 512))
        if layer in (2, 8, 14, 20, 24, 28, 32, 36):
            shapes[prefix+'indexer.attn_q_b.weight'] = NS(kind=30, shape=(4096, 1280))
            shapes[prefix+'indexer.proj.weight'] = NS(kind=30, shape=(32, 5120))
        dev.pinned[prefix+'attn_q_a.weight'] = (0, 1792, 5120, 16384)
        dev.pinned.update({name: (LAYOUT.shared_card, None, None, ptr) for name, ptr in zip(reference_experts.names(layer, None), (64, 128, 192))})
        for role, ((n, k), four) in MATRICES.items():
            name = role if role == 'output.weight' else prefix+role
            ptr = 32768 if role.startswith('attn_') else 16384
            four = (0, 400)*2 if name == 'blk.14.engram_kv.weight' else four
            for card, stripes in enumerate(parallel.of_rank(four if LAYOUT.shards == 4 else parallel.partition(name), rank)):
                for i, _ in enumerate(parallel.pieces(name, stripes)) if stripes else ():
                    # The hub's entry has the shape of the whole matrix.
                    dev.pinned[parallel.entry(name, card, i)] = card, stripes*32 if card else n, k, ptr
    # The other rank's lookups: the host has the part of their query projections that its cards compute.
    dev.tp_index = {f'blk.{layer}.indexer.attn_q_b.weight': np.broadcast_to(np.float32(0), (2560, 1280))
                    for layer in (2, 8, 14, 20, 24, 28, 32, 36) if layer//20 != rank}
    dev.weight_pages = NS(meta=NS(shape=(128, 16), buffer_address=lambda: 0x8000))

    def weight(name):
        if name in shapes:
            shape = shapes[name].shape
        else:
            shape = next(shape for suffix, shape in (
                ('engram_gate.weight', (4, 5120)), ('_scale.weight', (16,)), ('_base.weight', (32,)),
                ('.bias', (384,)), ('sinks.weight', (64,)), ('kv_a_norm.weight', (512,)),
                ('q_a_norm.weight', (1280,)), ('compressor_norm.weight', (512,)),
                ('indexer.k_norm.weight', (128,)), ('_norm.weight', (5120,))) if name.endswith(suffix))
        return np.broadcast_to(np.float32(0), shape)

    dev.weight = weight
    if not rank:
        e.engram = Engram(e.storage)
    return e


def execute(g):
    """Run what the graph has so far, once, and wait for it."""
    for fn, tensors, desc in g.ops:
        fn(tensors, desc)
    g.tt.synchronize_device(g.device)


# The products of a projection, bit for bit: with activations from -2 to 2 and BFP4 weights no sum is rounded in FP32,
# whatever its order.
def weights(rng, dims):
    """The matrix of a projection (weight_stream.py): random BFP4 pages for the card, and their values [n, k]."""
    n, k = dims[:2]
    x = rng.standard_normal((n//32*(k//256 | 1), 8192), 'f')/16
    pages = bfp.compress((x.view('I') >> 16).astype('H').view('I'), 4)
    return pages, bfp.unpack(pages, n, k)


def activations(rng, k):
    """Eight rows [8, k], and the same as tiles of eight rows, the form in which one projection leaves them for the next."""
    x = rng.integers(-2, 3, (8, k)).astype('f')
    return x, x.reshape(8, -1, 2, 16).transpose(1, 2, 0, 3)


def tile_rows(tiles, m=8):
    """The m rows of such tiles."""
    return tiles.reshape(-1, 2, m, 16).transpose(2, 0, 1, 3).reshape(m, -1)


# How parallel._local_heads runs the attention of 5 to 8 rows whose layer has selected records.
HEADS = {'RAPIDTT_TP': '1', 'RAPIDTT_ATT_L1': '8', 'RAPIDTT_TILED_PITCH': '20', 'RAPIDTT_TILED_CHUNKS': '20'}


def decoded(slab, rows):
    """[rows, 512, 512] words that record_values wrote into the L1 slab of the heads."""
    words = slab.cpu().to_numpy().reshape(110, 48, 2, 512)
    i = np.arange(rows*512)
    return words[i % 110, 29 + i//220, i//110 % 2].reshape(rows, 512, 512)
