"""The draft model without a card: its two graphs as the engine builds them, and what the steps of the target need of it."""
from contextlib import redirect_stderr
import io
from itertools import count
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from rapidtt.spec import HUB, LAYOUT, LEAF, MODEL
from rapidtt.v41 import bfp, draft, draft_head, draft_graph, draft_wire, expert_store
from rapidtt.v41.draft_formats import FORMATS
from rapidtt.v41.edges import Edges
from rapidtt.v41.graph import Storage
from tests import test_v41_weight_stream

ATTN, MOE = MODEL.draft.layers[0].mixer, MODEL.draft.layers[0].ffn
OUT = ATTN.out_groups*ATTN.out_rank
# Tensors of a layer that the graphs read as numbers, ...
READ = {'attn.attn_sink': (ATTN.heads,), 'attn.kv_norm.weight': (ATTN.kv_dim,), 'attn.wkv.weight': (ATTN.kv_dim, MODEL.hidden),
        'ffn.gate.weight': (MOE.experts, MODEL.hidden), 'ffn.gate.bias': (MOE.experts,),
        'main_proj.weight': (MODEL.hidden, len(MODEL.draft.taps)*MODEL.hidden),
        'markov_head.embed.weight': (MODEL.vocab, MODEL.draft.markov_rank),
        'scale': (3,), 'base': (MODEL.hc.gates,), 'fn': (MODEL.hc.gates, MODEL.streams_dim)}
# ... and [outputs, inputs] of the converted matrices.
CONVERTED = {'attn.wq_a.weight': (ATTN.q_rank+ATTN.kv_dim, MODEL.hidden), 'attn.wq_b.weight': (ATTN.heads*ATTN.head_dim, ATTN.q_rank),
             'attn.wo_a.weight': (OUT, ATTN.heads//ATTN.out_groups*ATTN.head_dim), 'attn.wo_b.weight': (MODEL.hidden, OUT),
             'ffn.shared_experts.w1.weight': (MOE.inner, MODEL.hidden), 'ffn.shared_experts.w3.weight': (MOE.inner, MODEL.hidden),
             'ffn.shared_experts.w2.weight': (MODEL.hidden, MOE.inner),
             'markov_head.head.weight': (MODEL.vocab, MODEL.draft.markov_rank)}


def pages(n, k, bits):
    """[pages, words] of an [n, k] matrix, without memory."""
    return np.broadcast_to(np.uint32(0), (n//32*(k//256 | 1), (expert_store.PAGE[2] if bits == 2 else bfp.page_bytes(bits))//4))


class Stored:
    """In place of draft_converted.Store."""
    def formats(self, layer):
        return dict.fromkeys(range(MOE.experts), (FORMATS['experts'],)*2)

    def pages(self, layer, eid):
        return [pages(*dims, FORMATS['experts']) for dims in ((MOE.inner, MODEL.hidden),)*2 + ((MODEL.hidden, MOE.inner),)]

    def dense_pages(self, name, bits):
        return pages(*((MODEL.vocab, MODEL.hidden) if name == 'head' else CONVERTED[name.split('.', 2)[2]]), bits)


def tensor(name):
    """In place of DraftWeights.tensor."""
    part = name.split('.', 2)[2]
    part = part.rsplit('_', 1)[1] if part.startswith('hc_') else part
    return np.broadcast_to(np.float32(1), READ[part] if part in READ else (MODEL.hidden,) if part.endswith('norm.weight') else ())


class Host:
    """A host tensor. TT-NN may lend its memory to a caller or give it a copy (lends)."""
    def __init__(self, tt, words, dtype, lends):
        self.tt, self.words, self.dtype, self.lends = tt, words, dtype, lends

    def to_numpy(self):
        return self.words if self.lends else self.words.copy()

    def to(self, device, config=None):
        out = self.tt.empty(self.words.shape, dtype=self.dtype, device=device)
        out.words = self.words
        return out


def cards(lends=False):
    """TT-NN as far as the graphs use it, and the cards of a rank. Tensors have a shape, a type and an address, those from the host their
    words too. What reaches a card is in tt.log."""
    tt, fixture, _ = test_v41_weight_stream.StreamPlanTests._descriptor_fixture()
    addresses, tt.log = count(1 << 20, 64), []
    devices = [NS(card=i, compute_with_storage_grid_size=fixture.compute_with_storage_grid_size) for i in range(LAYOUT.cards)]

    def empty(shape, dtype=None, layout=None, device=None):
        size, at = shape[1]*(2 if dtype == tt.bfloat16 else 4), next(addresses)
        return NS(shape=tuple(shape), dtype=dtype, card=device.card, buffer_page_size=lambda: size, buffer_address=lambda: at,
                  memory_config=lambda: NS(memory_layout=None))
    tt.empty = empty
    tt.Shape = tuple
    tt.TensorSpec = lambda shape, dtype, layout: NS(shape=shape)
    tt.host_tensor_from_bytes = lambda raw, spec: Host(tt, np.frombuffer(raw.tobytes(), np.uint32).reshape(spec.shape).copy(),
                                                       tt.uint32, lends)
    tt.Tensor = lambda values, dtype: Host(tt, values, dtype, lends)
    # Plain functions: a Mock would keep the arguments of every call.
    tt.CoreCoord = lambda x, y: NS(x=x, y=y)
    tt.CoreRange = lambda a, b: (a, b)
    tt.CoreRangeSet = list
    tt.CBFormatDescriptor = lambda i, *args: i
    tt.TileDescriptor = tt.DataMovementConfigDescriptor = lambda *args: args
    tt.CBDescriptor = lambda size, cores, ids: NS(size=size, cores=cores, ids=ids)
    tt.TensorAccessorArgs = lambda t: NS(get_compile_time_args=lambda: [], get_common_runtime_args=lambda: [])
    tt.KernelDescriptor = tt.ComputeConfigDescriptor = NS
    tt.get_fabric_config = lambda device: tt.FabricConfig.FABRIC_2D
    tt.get_tt_fabric_max_payload_size_bytes = lambda: 4096
    tt.get_fabric_kernel_defines = lambda device, mesh: [('FABRIC_2D', '1')]
    tt.setup_fabric_connection = lambda *args: [1, 2, 3]
    tt.get_memory_view = lambda device, kind: NS(num_banks=8, largest_contiguous_bytes_free_per_bank=1 << 30,
                                                 total_bytes_allocated_per_bank=0)

    tt.copy_host_to_device_tensor = lambda host, t: tt.log.append(('write', t))
    tt.execute_trace = lambda device, trace, blocking: tt.log.append(('trace', device.card))
    tt.generic_op = lambda tensors, desc: tt.log.append(('program', tensors[0].card))
    tt.experimental.send_async = lambda t, socket: tt.log.append(('send', t.card))
    tt.experimental.recv_async = lambda t, socket: tt.log.append(('receive', t.card))
    tt.synchronize_device = lambda device: None
    tt.begin_trace_capture = lambda device: tt.log.append(('capture', device.card)) or f'trace{device.card}'
    tt.end_trace_capture = lambda device, trace: tt.log.append(('captured', device.card))
    tt.release_trace = lambda device, trace: tt.log.append(('release', device.card))
    return tt, devices


def edges(tt, devices):
    """Edges with the cores of both links, if there are two cards. The kernels of the draft drive them themselves."""
    from tests.v41_graph import fabric, socket
    out = Edges(NS(tt=tt, cards=devices, **fabric(tt, devices)), LAYOUT.draft_rank)
    for sender in (HUB, LEAF)[:0 if LAYOUT.cards == 1 else 2]:
        for pitch, cores in ((2048, draft_wire.CORES[sender]), (128, (draft_head.SYNC_CORES[sender],))):
            out.local[sender, pitch] = socket(cores), socket(cores)
    return out


def build(case, lends=False, *, shared=False):
    """The draft model as the engine makes it. case: the test, whose end closes it."""
    tt, devices = cards(lends)
    pinned, addresses = [], count(1 << 28, 64)
    owner = NS(tt=tt, cards=devices, store=Mock(), weights=[], expert_set=NS(mid=[0x38000]*LAYOUT.cards), pinned=pinned,
               expert_mailboxes=[NS(buffer_address=lambda: 0x1e000)]*LAYOUT.cards,
               pin=lambda card, words: pinned.append((card, words.shape)) or next(addresses))
    draft_graph.reserve_l1(owner)
    case.enterContext(patch('rapidtt.v41.draft.DraftWeights', return_value=NS(tensor=tensor, close=lambda: None)))
    case.enterContext(patch('rapidtt.v41.draft_converted.Store', Stored))
    case.enterContext(patch('rapidtt.v41.draft._embedding', return_value=np.arange(MODEL.vocab, dtype=np.uint32)[:, None]
                            + np.zeros(MODEL.hidden//2, np.uint32)))
    with redirect_stderr(io.StringIO()):
        d = draft.Draft(owner, edges(tt, devices), shared=shared)
    case.addCleanup(d.close)
    return d


def attach(engine):
    """Give an engine without a card (v41_graph.engine) what its steps need of a draft model."""
    dev = engine.storage.dev
    aux = NS(tt=dev.tt, cards=dev.cards, used=dev.used, expert_mailboxes=dev.expert_mailboxes, ptr=lambda name: 16384,
             weight=lambda name: tensor(name.removesuffix('.weight') if '.hc_' in name else name))
    engine.draft = draft.Draft.__new__(draft.Draft)
    engine.draft.storage = Storage(aux, LAYOUT.draft_rank, engine.storage.slots)
    engine.dspark = True
    return engine


# ---- what is in the graphs

def programs(q):
    """[(name of the first kernel, its defines, descriptor), ...] of a card."""
    return [(Path(desc.kernels[0].kernel_source).stem, dict(desc.kernels[0].defines), desc)
            for fn, _, desc in q.ops if fn is q.tt.generic_op]


def cores(*kernels):
    return {(x, y) for k in kernels for a, b in k.core_ranges for x in range(a.x, b.x+1) for y in range(a.y, b.y+1)}


def proposal():
    """The programs of a proposal for one sequence, which follows a step of the target in the same queues: transfers.programs()."""
    from unittest import TestCase
    from tests.v41_transfers import programs as read
    case = TestCase()
    try:
        d = build(case)
        return read(d, d.order, d.transfers)
    finally:
        case.doCleanups()
