"""One ordered program list per submesh. Edges are real, retained TT buffers.

The Python builder runs only on a change of batch geometry. It never interprets
router decisions. The same command lists are first executed in dependency order
across cards, then captured on the two independent command queues.
"""
from math import gcd

import numpy as np

from ..kernel_files import KERNELS, version
from ..spec import HUB, LAYOUT
from .kv_plan import LONG_CONTEXT
from .weight_stream import place


CORNER_CB = 5       # of a program for the corner: the one beside does not have it


def _source(name):
    return str(KERNELS/(name+'.cpp')), version(name+'.cpp')


def _backing(t):
    # This is also used when panel graphs are supplied by the mock census.
    from .panel import Panel
    return t.backing if isinstance(t,Panel) else t


def _panel_args(accessor, workers, work, params, **layout):
    """The arguments that all cores of a program have in common, once for all of them (v41_graph.hpp)."""
    prefix = list(getattr(accessor, 'get_common_runtime_args', lambda: [])())
    defines = [('RAPIDTT_CHUNK_COMMON', str(len(prefix)))]
    defines.extend((name, str(value)) for name, value in layout.items())
    return defines, dict(common_runtime_args=[*prefix, workers, work, *params])


class Storage:
    """One owner of all device addresses that outlive a capture, including KV."""
    context = LONG_CONTEXT

    def __init__(self, dev, rank, slots):
        self.dev, self.rank, self.slots = dev, rank, slots
        self.fixed = [{} for _ in range(LAYOUT.cards)]
        self.pages = [{} for _ in range(LAYOUT.cards)]
        self.shared = [{} for _ in range(LAYOUT.cards)]         # see Graph.temp()

    def close(self):
        self.fixed.clear()
        self.pages.clear()
        self.shared.clear()


def expert_mailbox(g):
    """Address of the card's X mailbox, allocated when the cards were opened (before
    any trace; weight_stream.allocate_expert_mailbox). Never allocated lazily: 0 = no XCAST."""
    boxes = getattr(g.dev, 'expert_mailboxes', None) or ()
    box = boxes[g.card] if g.card < len(boxes) else None
    return box.buffer_address() if box is not None else 0


# The largest planes of a step, up to 6.6 MiB a row: the scores of the index, which are dead after its layer, and the keys that one layer
# puts together for the later ones. The steps of a card run one after the other, so one buffer for each, for the most rows, serves them all.
SHARED, MOST = ('attn.scores', 'attn.scores.paired', 'attn.subscores', 'tp.rerank'), 8


class Graph:
    shares = False              # a step that has the card for itself takes the planes that are SHARED
    # What one program leaves for the next one of the same layer.
    emit_request = False        # the next norm also writes the packet of the experts' input, ...
    micro_request = None        # ... here
    vector_beside = False       # the next gates share their launch with O_b: vector_wire takes them there (fpu_products.beside)
    router_sends = False        # the router shares its launch with the sends of that packet: it wants its input in L1
    next_router = next_a = last_a = 0       # L1 address of the input that a norm has left for the router, or for Q_a, or that Q_a has read, for the compressor behind it
    draft_mid = 0                 # L1 slab of the draft
    beside = None               # a program of core (0, 0) that goes along with Q_a, which leaves the first columns of the grid (parallel._project)

    def __init__(self, storage, card, batch, order):
        self.dev, self.rank, self.slots = storage.dev, storage.rank, storage.slots
        self.card, self.batch, self.order = card, batch, order
        self.part = LAYOUT.parts_of(self.rank, card)[0]         # of the rows and heads of a chunk: what its programs compute
        self.context = storage.context
        self.tt, self.device = self.dev.tt, self.dev.cards[card]
        self.layer = 0
        # The target's experts come from a store. The draft has its own device, which holds all of its weights.
        self.target = getattr(self.dev, 'expert_set', None) is not None
        self.ops = []
        self.weights, self.pages, self.shared = storage.fixed[card], storage.pages[card], storage.shared[card]
        self.locals = {}
        self.trace = self.later = None      # its programs, recorded. later: those behind `cut`, if there is one
        self.cut = None
        self.ctrl = self.empty(batch, 256) if card == HUB else None

    def alloc(self, rows, width, dtype):
        tt = self.tt
        buf = tt.empty([rows, width], dtype=dtype, layout=tt.ROW_MAJOR_LAYOUT, device=self.device)
        if buf.buffer_page_size() != width*(2 if dtype == tt.bfloat16 else 4):
            raise ValueError('unaligned graph buffer')
        return buf

    def empty(self, rows, words):
        return self.alloc(rows, words, self.tt.uint32)

    def bf16(self, rows, width):
        return self.alloc(rows, width, self.tt.bfloat16)

    def const(self, data):
        data = np.ascontiguousarray(data).view('uint32')
        if data.ndim != 2 or data.shape[1] % 16:
            raise ValueError(f'bad graph constant: {data.shape}')
        return place(self.tt, self.device, data)

    def input(self, name):
        if name not in self.weights:
            x = self.dev.weight(name).astype(np.float32, copy=False)
            x = x.reshape(-1, x.shape[-1])
            if x.shape[1] % 16:
                x = np.pad(x, ((0, 0), (0, -x.shape[1]%16)))
            self.weights[name] = self.const(x)
        return self.weights[name]

    def buffer(self, key, rows, width, dtype, pool=None):
        pool = self.locals if pool is None else pool
        if key not in pool:
            pool[key] = self.alloc(rows, width, dtype)
        buf = pool[key]
        if tuple(buf.shape) != (rows, width) or buf.dtype != dtype:
            raise ValueError(f'conflicting buffer use for {key}: {buf.shape} / {(rows,width)}')
        return buf

    def temp(self, key, rows, words):
        # A single causal panel at a time consumes these transient planes.
        # Selected IDs, reranker blocks and compressed state are NOT shared.
        if getattr(self,'in_panels',False) and (
            key in ('dsa.rows','dsa.kv','attn.scores','attn.subscores','dsa.q','dsa.p','dsa.query',
                    'dsa.tree.even','dsa.tree.odd','dsa.tree.maxima','dsa.blocks.maxima','scan.blocks') or
            isinstance(key,tuple) and key[0] in ('scan.scores','scan.top','scan.remote','scan.leaf')):
            self.locals[key]=self.buffer(key,rows,words,self.tt.uint32,self.panel_shared)
        elif self.shares and key in SHARED and key not in self.locals:
            from .chunk_views import View
            whole = self.buffer(key, rows//self.batch*MOST, words, self.tt.uint32, self.shared)
            self.locals[key] = View(whole, rows, words, whole.dtype, whole.buffer_page_size(), 0)
        return self.buffer(key, rows, words, self.tt.uint32)

    def cache(self, key, rows, words):
        return self.buffer(key, rows, words, self.tt.uint32, self.pages)

    def append(self, fn, buf, desc):
        if isinstance(buf,list):
            buf=[_backing(t) for t in buf]
        self.order.append((self, len(self.ops)))
        self.ops.append((fn, buf, desc))

    def op(self, name, tensors, args=(), *, work, scratch, defines=None, dual=False, corner=False, also=(), wire=None):
        """Append a program that only moves data. also: buffers whose addresses are in args. corner: return what append() takes instead, for the last core
        and there for the data mover that a program on all other cores leaves to it (expert_shared.py). wire: appends the program instead, with something else
        in its launch: wire(op=(tensors, descriptor))."""
        tt = self.tt
        if not 0 < work <= 0x7fffffff or not 0 < scratch <= 350*1024 or len(tensors) < 2:
            raise ValueError(f'invalid geometry for {name}')
        grid = self.device.compute_with_storage_grid_size()
        gx = min(work, grid.x)
        gy = min((work+gx-1)//gx, grid.y)
        x0, y0 = (grid.x-1, grid.y-1) if corner else (0, 0)
        if corner and work != 1:
            raise ValueError(f'{name}: one core is free')
        cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(x0,y0), tt.CoreCoord(x0+gx-1,y0+gy-1))])
        base = [t.buffer_address() for t in tensors] + [int(v) for v in args]
        workers = 2 if dual and work>gx*gy else 1
        path, rev = _source(name)
        params = [('GRAPH_REV', rev)] + [(str(k),str(v)) for k,v in (defines or {}).items()]
        kernels, cbs = [], []
        accessor = tt.TensorAccessorArgs(_backing(tensors[0]))
        common = (getattr(self, 'chunk_paged', False) and gx == 11 and
                  name in ('v41_chunk_records_compact', 'v41_kv_delta', 'v41_index_blocks_map', 'v41_copy', 'v41_slice_copy', 'v41_chunk_tilize'))
        for side in [CORNER_CB] if corner else range(workers):
            rt = tt.RuntimeArgs()
            if common:
                io_defs, kwargs = _panel_args(accessor, workers*gx*gy, work, base,
                                               RAPIDTT_CHUNK_OFFSET=side*gx*gy)
            else:
                io_defs, kwargs = [], {}
                for i in range(gx*gy):
                    rt[x0+i%gx][y0+i//gx] = [i+side*gx*gy if dual else i,workers*gx*gy,work] + base
            cfg = (tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0) if corner else
                   tt.WriterConfigDescriptor() if side else tt.ReaderConfigDescriptor())
            kernels.append(tt.KernelDescriptor(kernel_source=path, core_ranges=cores,
                           compile_time_args=accessor.get_compile_time_args(),
                           runtime_args=rt, config=cfg, compiler_include_paths=[str(KERNELS)],
                           defines=params+[('GRAPH_SIDE',str(side)), *io_defs], **kwargs))
            cbs.append(tt.CBDescriptor((scratch+63)//64*64, cores,
                       [tt.CBFormatDescriptor(side, tt.uint32, 64)]))
        program = [*tensors, *also], tt.ProgramDescriptor(kernels=kernels,cbs=cbs)
        if corner:
            return program
        if wire:
            wire(op=program)
        else:
            self.append(tt.generic_op, *program)

    def copy(self, src, dst, convert=False):
        a, b = src.buffer_page_size(), dst.buffer_page_size()
        size = a*src.shape[0]
        factor = 2 if convert else 1
        if size != b*factor*dst.shape[0] or a%64 or b%64:
            raise ValueError(f'incompatible graph edge: {src.shape} -> {dst.shape}')
        block = gcd(gcd(a,b*factor), 4096)
        if block % (64*factor):
            raise ValueError('unaligned graph copy')
        work = size//block
        batch_cap = max(1, min(4096 // block, work))
        slot_bytes = batch_cap * block
        scratch = slot_bytes * (2 if work > batch_cap else 1)
        self.op('v41_copy', [src,dst], [a,b,block,convert], work=work, scratch=scratch, defines={'RAPIDTT_COPY_SLOT': slot_bytes}, dual=True)

    def linear(self, src, weight_name, dst):
        from .row_products import linear
        linear(self, src, weight_name, dst)

    def weight_width(self, ptr):
        """Bits of a pinned matrix of the target."""
        return self.dev.dense_bits[self.card, ptr]

    def record(self, ops):
        # A CAST program only exists with a mailbox that predates every trace on this
        # card, so no captured program's CBs can overlap it (TT-Metal validated them all).
        for _, _, desc in ops:
            for k in getattr(desc, 'kernels', ()):
                defines = dict(k.defines)
                if defines.get('RAPIDTT_CAST') == '1' and not expert_mailbox(self):
                    raise RuntimeError('CAST program without a pre-capture expert mailbox')
        tid = self.tt.begin_trace_capture(self.device)
        try:
            for fn, data, desc in ops:
                fn(data, desc)
        except BaseException:
            self.tt.end_trace_capture(self.device, tid)
            self.tt.release_trace(self.device, tid)
            raise
        self.tt.end_trace_capture(self.device, tid)
        return tid

    def capture(self):
        self.trace = self.record(self.ops[:self.cut])
        if self.cut is not None:
            self.later = self.record(self.ops[self.cut:])

    def close(self):
        for trace in self.trace, self.later:
            if trace is not None:
                self.tt.release_trace(self.device, trace)
        self.trace = self.later = None
        self.ops.clear()
        self.locals.clear()
