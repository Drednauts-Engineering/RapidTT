"""The draft model with random weights on real or simulated cards, as many as the layout has for the draft (config/active.json).
Every number comes from its name, so the same weights are on one card and on two. On simulated cards the experts have four
bits: the simulator refuses the way in which the kernels unpack BFP2 (v41_expert_products_compute.cpp)."""
from contextlib import redirect_stderr
import io
import os
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from rapidtt.v41 import card_mesh, draft, draft_graph, expert_products
from rapidtt.v41.draft_formats import FORMATS
from rapidtt.v41.direct_wire import Board
from rapidtt.v41.edges import Edges
from rapidtt.spec import HUB, LAYOUT, MODEL
from rapidtt.v41.weight_stream import allocate_expert_mailbox, host_u32, place
from tests import v41_draft

ROOT = Path(__file__).resolve().parents[1]
KINDS = 7               # different experts. The 384 of the model share them, and a card keeps each once.
# How large the outputs of a matrix are if the inputs are about 1.
GAIN = {'head': 3., 'markov_head.head.weight': 2.}
# These tokens change no score of the next one: their Markov embeddings are zeros. First and last columns of a window, of what a
# core scans, and of a card (draft_head.py).
ZERO = [0, 639, 640, 1279, 1280, 65279, 65280, 65919, 128640, 129279]


def numbers(*name):
    return np.random.default_rng([1214, *'/'.join(map(str, name)).encode()])


def tensor(name):
    """In place of DraftWeights.tensor. Without the two matrices that only the steps of the target use."""
    rng, shape, part = numbers(name), v41_draft.tensor(name).shape, name.split('.', 2)[2]
    if part in ('main_proj.weight', 'attn.wkv.weight'):
        return v41_draft.tensor(name)
    if part.endswith(('norm.weight', 'scale')):
        return rng.uniform(.5, 1.5, shape).astype(np.float32)
    values = rng.standard_normal(shape, np.float32)
    if part == 'markov_head.embed.weight':
        values[ZERO] = 0
        return values
    size = {'ffn.gate.weight': 3*shape[-1]**-.5, 'ffn.gate.bias': .1}
    return values*np.float32(size.get(part, shape[-1]**-.5 if len(shape) == 2 else 1))


def pages(rng, shape, bits, gain=1.):
    """v41_draft.pages with random numbers: magnitudes of all sizes with the exponents of a matrix that keeps the scale."""
    n, k = shape
    count, words = v41_draft.pages(n, k, bits).shape
    exponent = 127 + round(np.log2(gain/k**.5))
    tiles = rng.integers(0, 256, (count*8, words*4//8), np.uint8)
    tiles[:, :64] = exponent - 1 + tiles[:, :64] % 3
    values = tiles[:, 64:]
    for shift in range(0, 8, bits):                     # no negative zeros
        field = values >> shift & (1 << bits)-1
        values[field == 1 << bits-1] &= 255 ^ (1 << shift+bits-1)
    return tiles.reshape(count, -1).view(np.uint32)


class Stored(v41_draft.Stored):
    """In place of draft_converted.Store."""
    def __init__(self):
        self.experts = {}

    def pages(self, layer, eid):
        kind = int(numbers('kind', layer, eid).integers(KINDS))
        if kind not in self.experts:
            self.experts[kind] = [pages(numbers('expert', kind, i), shape, FORMATS['experts']) for i, shape in enumerate(
                ((MODEL.moe.inner, MODEL.hidden),)*2 + ((MODEL.hidden, MODEL.moe.inner),))]
        return self.experts[kind]

    def dense_pages(self, name, bits):
        part = name.split('.', 2)[-1]
        shape = (MODEL.vocab, MODEL.hidden) if name == 'head' else v41_draft.CONVERTED[part]
        return pages(numbers(name), shape, bits, GAIN.get(part, 1.))


class Embedding:
    """In place of the target's table: BF16 rows, two columns to a word."""
    def __getitem__(self, token):
        row = numbers('token_embd', token).standard_normal(MODEL.hidden, np.float32)
        return (row.view(np.uint32) >> 16).astype(np.uint16).view(np.uint32)


def open_cards(case):
    """The cards of a rank, each a mesh of its own. The end of the test closes them."""
    n = LAYOUT.cards
    os.environ.setdefault('TT_METAL_OPERATION_TIMEOUT_SECONDS', '30')
    os.environ.update(TT_METAL_INSPECTOR='0', TT_METAL_INSPECTOR_RPC='0')
    if n > 1:
        os.environ.update(TT_MESH_ID='0', TT_MESH_HOST_RANK='0', TT_MESH_GRAPH_DESC_PATH=str(ROOT/'config/mesh/1x2.textproto'))
    import ttnn as tt
    if n > 1:
        tt.set_fabric_config(tt.FabricConfig.FABRIC_2D)
    mesh = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, n), trace_region_size=64 << 20,
                               worker_l1_size=card_mesh.WORKER_L1-card_mesh.KERNEL_RING)
    cards = list(mesh.create_submeshes(tt.MeshShape(1, 1)))

    def close():
        tt.close_mesh_device(mesh)
        card_mesh.close_submeshes(tt, mesh, cards)
    case.addCleanup(close)
    return tt, cards


def build(case):
    """The draft model as the engine makes it, with random windows."""
    tt, cards = open_cards(case)
    pinned = {}

    def pin(card, words):
        key = card, words.__array_interface__['data'], words.shape
        if key not in pinned:
            pinned[key] = place(tt, cards[card], np.ascontiguousarray(words)), words
        return pinned[key][0].buffer_address()
    boards = [Board.make(tt, card) for card in cards]
    owner = NS(tt=tt, cards=cards, store=None, weights=[], pin=pin, expert_set=NS(mid=[]),
               expert_mailboxes=[allocate_expert_mailbox(tt, card) for card in cards])
    for card in cards:
        owner.weights.append(expert_products.allocate_mid(tt, card))
        owner.expert_set.mid.append(owner.weights[-1].buffer_address())
    draft_graph.reserve_l1(owner)
    if os.environ.get('RAPIDTT_SIMULATED'):
        case.enterContext(patch.dict(FORMATS, experts=4))
        case.enterContext(patch('rapidtt.v41.draft_graph.reservation', return_value=[1 << 40]*LAYOUT.cards))
    with patch('rapidtt.v41.draft.DraftWeights', return_value=NS(tensor=tensor, close=lambda: None)), \
            patch('rapidtt.v41.draft_converted.Store', Stored), patch('rapidtt.v41.draft._embedding', return_value=Embedding()), \
            patch.object(draft._Device, 'pack'), redirect_stderr(io.StringIO()):
        d = draft.Draft(owner, Edges(NS(tt=tt, cards=cards, boards=boards), LAYOUT.draft_rank))
    case.addCleanup(pinned.clear)
    case.addCleanup(d.close)
    return d


def write(tt, values, tensor):
    """Rows of 32-bit numbers into a tensor of words."""
    tt.copy_host_to_device_tensor(host_u32(tt, np.ascontiguousarray(values).view(np.uint32)), tensor)


def write_windows(d, rows):
    """rows: [layers, slots*160, 512]. Only the hub gets them: the leaf copies what it is told to."""
    g = d.graphs[HUB]
    for layer, values in enumerate(rows):
        write(g.tt, values, g.pages[f'draft.kv.{layer}'])
