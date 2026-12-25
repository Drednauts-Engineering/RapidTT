"""The experts of a chunk, all rows at once.

The host queues them right behind the front of the layer, in the parts of a Split:
  tables   dispatch (+ c0->c1 mirror wire), rotate and v41_chunk_expert_lists, on each card;
  experts  pack, GU, Down: a card computes for itself. It has room for 9,216 results (chunk_expert_products.caps), and 6,144 on average;
  second   the same for the experts for which there was none, on the card where that happened;
  back     the results of all on their way to the rows: sparse return, fold, final.
Behind the tables the host reads how many pairs of a row and an expert each card has, and how many the dispatch has left for the second
pass (u4.work). Meanwhile the first pass runs. No host needs the numbers of the other one, unless a card may have got even more than two
passes hold. That takes three quarters of all pairs, so a host sees from its own ones whether it can have happened to the other. If it has,
the layer gets its experts for a quarter of the rows at a time: these always fit. The order of the sums of a row does not depend on who
computes what when, so the numbers are the same in every way.

Two v41_chunk_time_stamp programs per card bracket the parts (start of the tables, end of the results) in a per-card 82x16 uint32 page of the
4096-row EP buffers; read once per chunk, after the last layer with experts -> 'experts_stamps' (EP device span and layer period per card).
Device memory added: 5,248 B per card (stamp page + anchor). Host: transient buffers only.
"""
import time
from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np
from . import chunk_log as log, chunk_experts_host
from .step_commands import Commands
from .chunk_send import _cores
from .chunk_log import TICKS_MS, card
from .weight_stream import host_u32
from .chunk_expert_products import LEFT, TOP_K, caps
from .chunk_layer_four import CARDS, DEPTH, LAST, M, N, admission
from ..spec import LEAF, MODEL

KEY = 0, N
ROOM = caps(N)[1]       # results of a pass
FULL = 132              # stage of the ranks (chunk_agree.Words): whether a card has got more than two passes hold
SIG = 0x55344550
STAMP = 0x75327374
_chunk = []


def _stem(desc):
    try:
        return Path(desc.kernels[0].kernel_source).stem
    except (AttributeError, IndexError):
        return ''


def split_order(order):
    """Per card: ops up to and including its v41_chunk_expert_lists (A) and the rest (B)."""
    cut = {}
    for pos, (g, i) in enumerate(order):
        fn, _, desc = g.ops[i]
        if fn is not None and _stem(desc) == 'v41_chunk_expert_lists':
            if g.card in cut:
                raise ValueError('two v41_chunk_expert_lists programs on one card')
            cut[g.card] = pos
    if sorted(cut) != [*CARDS]:
        raise ValueError('expected one v41_chunk_expert_lists per card')
    a = [(g, i) for pos, (g, i) in enumerate(order) if pos <= cut[g.card]]
    b = [(g, i) for pos, (g, i) in enumerate(order) if pos > cut[g.card]]
    if any(g.ops[i][0] is None for g, i in order):
        raise ValueError('host callback inside an EP admission')
    return a, b


ROTATE_G = 4


def _rotate_on(q, io, exclude):
    """The rotation of a whole chunk (expert_store.rotate_program: same 32x32 tasks and math) on the cores outside of `exclude`."""
    from .graph import KERNELS, _source, _backing
    tt = q.tt
    src, dst, h = io
    rows, cols, g_blk = q.batch, MODEL.hidden, ROTATE_G
    if src.buffer_page_size() != 2048 or rows != 4096 or cols//32 % g_blk:
        raise ValueError('expected a chunk of activations in tile pages')
    grid = q.device.compute_with_storage_grid_size()
    coords = [(x, y) for y in range(grid.y) for x in range(grid.x) if (x, y) not in exclude]
    workers = len(coords)
    rlist = []          # runs of cores along each row
    for y in range(grid.y):
        xs = [x for x in range(grid.x) if (x, y) not in exclude]
        if not xs:
            continue
        s = e0 = xs[0]
        for x in xs[1:]:
            if x == e0 + 1:
                e0 = x
            else:
                rlist.append(tt.CoreRange(tt.CoreCoord(s, y), tt.CoreCoord(e0, y)))
                s = e0 = x
        rlist.append(tt.CoreRange(tt.CoreCoord(s, y), tt.CoreCoord(e0, y)))
    cores = tt.CoreRangeSet(rlist)
    # Contiguous balanced slices of g_blk tile blocks, as v41_expert_rotate_io.cpp cuts them (EXPERT_ROT_FAST).
    work = (rows+31)//32*(cols//32)
    q_div, q_rem = divmod(work//g_blk, workers)
    data, math = tt.RuntimeArgs(), tt.RuntimeArgs()
    params = [src.buffer_address(), dst.buffer_address(), h.buffer_address(), rows, cols]
    for i, (x, y) in enumerate(coords):
        data[x][y] = [i, workers, work] + params
        math[x][y] = [(q_div + (1 if i < q_rem else 0)) * g_blk]

    def kernel(suffix, cfg, rt, static, side=0):
        path, rev = _source('v41_expert_rotate' + suffix)
        return tt.tt.KernelDescriptor(          # not through Fenced, which would put v41_chunk_expert_rotate_io in its place
            kernel_source=path, core_ranges=cores, compile_time_args=static,
            runtime_args=rt, config=cfg, compiler_include_paths=[str(KERNELS)],
            defines=[('GRAPH_REV', rev), ('GRAPH_SIDE', str(side)),
                     ('EXPERT_ROT_FAST', '1'), ('EXPERT_ROT_G', str(g_blk))])
    access = tt.TensorAccessorArgs(_backing(src)).get_compile_time_args()
    cfg = tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                                     math_approx_mode=False)
    kernels = [kernel('_io', tt.ReaderConfigDescriptor(), data, access),
               kernel('_io', tt.WriterConfigDescriptor(), data, access, 1),
               kernel('_compute', cfg, math, [])]
    buffers = {0: (tt.bfloat16, 2048, 3 * g_blk), 1: (tt.bfloat16, 2048, 1), 16: (tt.bfloat16, 2048, 3 * 4)}
    cbs = [tt.CBDescriptor(size * n, cores, [tt.CBFormatDescriptor(i, dtype, size)])
           for i, (dtype, size, n) in buffers.items()]
    return kernels, cbs


def fuse_rotate(order):
    """Per card: run the X rotation on the cores that the dispatch leaves idle, inside the dispatch program (rotation
    does not depend on the dispatch)."""
    out = list(order)
    for c in CARDS:
        pos = {}
        for k, (g, i) in enumerate(out):
            if g.card == c and g.ops[i][0] is not None and _stem(g.ops[i][2]) in ('v41_chunk_expert_jobs', 'v41_chunk_expert_rotate_io'):
                pos.setdefault(_stem(g.ops[i][2]), []).append(k)
        d, r = pos.get('v41_chunk_expert_jobs', []), pos.get('v41_chunk_expert_rotate_io', [])
        if len(d) != 1 or len(r) != 1 or d[0] > r[0]:
            raise ValueError(('expected one dispatch before one rotation', c, d, r))
        (g, i), (h, j) = out[d[0]], out[r[0]]
        if g is not h:
            raise ValueError('dispatch and rotation on different queues')
        fn, io_d, desc_d = g.ops[i]
        _, io_r, desc_r = g.ops[j]
        if len(desc_d.kernels) != 1 or len(io_r) != 3:
            raise ValueError('unexpected dispatch or rotation program')
        kernels, cbs = _rotate_on(g, io_r, _cores(desc_d.kernels[0].core_ranges))
        tt = g.tt
        desc = tt.ProgramDescriptor(kernels=list(desc_d.kernels)+kernels, cbs=list(desc_d.cbs)+cbs,
                                    semaphores=list(desc_d.semaphores))
        io = []
        for t in list(io_d)+list(io_r):
            if all(t is not u for u in io):
                io.append(t)
        n = len(g.order)
        g.append(fn, io, desc)
        pair = g.order.pop()
        if len(g.order) != n:
            raise RuntimeError('unexpected fused placement')
        out[d[0]] = pair
        del out[r[0]]
    return out


def _rowmap_on(q, inv, index):
    """v41_chunk_expert_places workers (1..8, 0..1): rows [i*b/16, (i+1)*b/16) each, from the published inverse map. It has the results of both passes."""
    from .graph import KERNELS, _source, _backing
    from .chunk_expert_products import caps
    tt, b = q.tt, q.batch
    helpers = 16
    if b % (64*helpers):
        raise ValueError(('rowmap workers need 64-row multiples', b))
    rows = b//helpers
    coords = [(x, y) for y in (0, 1) for x in range(1, 9)]
    rt = tt.RuntimeArgs()
    for i, (x, y) in enumerate(coords):
        rt[x][y] = [i, helpers, helpers, inv.buffer_address(), index.buffer_address(), b, i*rows, (i+1)*rows]
    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(1, 0), tt.CoreCoord(8, 1))])
    path, rev = _source('v41_chunk_expert_places')
    kernel = tt.KernelDescriptor(kernel_source=path, core_ranges=cores,
                                 compile_time_args=tt.TensorAccessorArgs(_backing(index)).get_compile_time_args(),
                                 runtime_args=rt, config=tt.ReaderConfigDescriptor(), compiler_include_paths=[str(KERNELS)],
                                 defines=[('GRAPH_REV', rev), ('GRAPH_SIDE', '0'), ('EXPERTS_TERMS', str(2*caps(b)[1]))])
    scratch = 64+((4*TOP_K*rows+2047)//2048+1)*2048+64*64
    cb = tt.CBDescriptor((scratch+63)//64*64, cores, [tt.CBFormatDescriptor(0, tt.uint32, 64)])
    return [kernel], [cb]


def fuse_rowmap(order):
    """Per card: when the dispatch published its inverse map (the hub's does), the v41_chunk_expert_lists program also runs v41_chunk_expert_places
    on 16 idle workers, so the 4,096 rowmap lines leave the dispatch core's serial path."""
    out = list(order)
    for c in CARDS:
        found = {}
        for k, (g, i) in enumerate(out):
            if g.card == c and g.ops[i][0] is not None and _stem(g.ops[i][2]) in ('v41_chunk_expert_jobs', 'v41_chunk_expert_lists'):
                found.setdefault(_stem(g.ops[i][2]), []).append(k)
        d, s = found.get('v41_chunk_expert_jobs', []), found.get('v41_chunk_expert_lists', [])
        if len(d) != 1 or len(s) != 1 or d[0] > s[0]:
            raise ValueError(('expected one dispatch before one split', c, d, s))
        (gd, i_d), (gs, i_s) = out[d[0]], out[s[0]]
        _, io_d, desc_d = gd.ops[i_d]
        if dict(desc_d.kernels[0].defines).get('EXPERTS_DEFER_ROWMAP') != '1':
            continue
        if gd is not gs:
            raise ValueError('dispatch and split on different queues')
        fn, io_s, desc_s = gs.ops[i_s]
        if len(desc_s.kernels) != 1:
            raise ValueError('unexpected split program')
        inv, index = gd.expert_places, io_d[5]
        kernels, cbs = _rowmap_on(gs, inv, index)
        tt = gs.tt
        desc = tt.ProgramDescriptor(kernels=list(desc_s.kernels)+kernels, cbs=list(desc_s.cbs)+cbs,
                                    semaphores=list(desc_s.semaphores))
        io = list(io_s)+[t for t in (inv, index) if all(t is not u for u in io_s)]
        n = len(gs.order)
        gs.append(fn, io, desc)
        pair = gs.order.pop()
        if len(gs.order) != n:
            raise RuntimeError('unexpected fused placement')
        out[s[0]] = pair
    return out


def _stamp(q, marker):
    page = q.ep_buf.get('passes.stamps')
    if page is None:
        page = q.ep_buf['passes.stamps'] = q.empty(2*DEPTH+2, 16)
    if 'passes.anchor' not in q.ep_buf:
        q.ep_buf['passes.anchor'] = q.empty(1, 16)
    n = len(q.order)
    q.op('v41_chunk_time_stamp', [page, q.ep_buf['passes.anchor']], [marker], work=1, scratch=64)
    pair = q.order.pop()
    if len(q.order) != n or pair != (q, len(q.ops)-1):
        raise RuntimeError('unexpected stamp placement')
    return pair


class Split:
    """The parts of the experts of a layer. The host queues and captures each by itself, but nobody captures the second pass: it is rare, and
    the host has the time of the first one to send it."""
    def __init__(self, queues, order, back, second):
        self.queues = queues
        tables, experts = split_order(fuse_rowmap(fuse_rotate(order)))
        # Admission copies own a fresh, empty order list after chunk_layer_four.admission.
        begin = [_stamp(q, 2*q.layer) for q in queues]
        end = [_stamp(q, 2*q.layer+1) for q in queues]
        self.pages = [q.ep_buf['passes.stamps'] for q in queues]
        parts = begin+tables, experts, back+end
        from .chunk_views import check_programs
        for part in parts:
            check_programs(part)
        self.tables, self.experts, self.back = self.parts = [Commands(queues, part) for part in parts]
        self.second = [Commands([q], part) for q, part in second]

    @property
    def order(self):
        return [op for part in self.parts for op in part.order]

    @property
    def segments(self):
        return [s for part in self.parts for s in part.segments]

    def capture(self):
        """Of every part a trace on each card."""
        try:
            for part in self.parts:
                part.capture()
                if len(part.segments) != len(self.queues):
                    raise RuntimeError('trace split')
        except BaseException:
            self.close()
            raise

    def close(self):
        for part in (*self.parts, *self.second):
            part.close()
        self.pages = None


def _host(tt, shape):
    data = np.zeros(shape, np.uint32)
    return host_u32(tt, data), data


def _decode(sched):
    panels, live, ti, jobs, cold, fills, bad, sig = map(int, sched[0, 248:])
    return NS(panels=panels, live=live, ti=ti, jobs=jobs, cold=cold, fills=fills, bad=bad, sig=sig)


def forget(q):
    """A dispatch that has given up may have noted experts in the replaceable homes of its layer that nobody has loaded. The next one begins
    with empty homes."""
    failed = q.weights.get(('panel.failed', q.layer))
    if failed is not None:
        words = np.zeros((1, 16), np.uint32)
        words[0, 0] = 1
        q.tt.copy_host_to_device_tensor(host_u32(q.tt, words), failed)
        q.tt.synchronize_device(q.device)


def quarters(e, p, tried=()):
    """The experts of the layer for a quarter of the rows at a time. tried: the queues whose dispatch has given up. Returns what admit() returns."""
    start = time.perf_counter_ns()
    for q in tried:
        q.tt.synchronize_device(q.device)
        if q.locals['jobs.fault'].cpu().to_numpy().any():
            raise RuntimeError(('capacity / DMA failure', q.rank, q.card, q.batch))
        forget(q)
    out = []
    for first in range(0, N, M):
        part = admission(p, first, M)
        part.commands.submit()
        for q in part.ep:
            q.tt.synchronize_device(q.device)
        out.append(chunk_experts_host.counts(part))
    stats = [{k: sum(x[c][k] for x in out) for k in out[0][c]} for c in CARDS]
    if tried:
        log.emit(e, 'experts_quarters', l=p.layer, ns=time.perf_counter_ns()-start, pairs=[s['pairs'] for s in stats])
    return lambda: ([[first, M] for first in range(0, N, M)], stats), start


def _report(e, a):
    """Once per chunk: EP device span (start of the tables .. end of the results) and layer period per card."""
    out = {}
    for q, page in zip(a.ep, a.commands.pages, strict=True):
        data = page.cpu().to_numpy()[:2*DEPTH]
        tick = data[:, 0].astype('int64')+(data[:, 1].astype('int64') << 32)
        ok = (data[:, 3] == STAMP) & (data[:, 2] == np.arange(len(data)))
        span, period = [], []
        for l in range(DEPTH):
            live = l in _chunk and ok[2*l] and ok[2*l+1] and tick[2*l+1] > tick[2*l]
            span.append(round(float(tick[2*l+1]-tick[2*l])/TICKS_MS, 4) if live else None)
            nxt = l in _chunk and l+1 in _chunk and ok[2*l+2]
            period.append(round(float(tick[2*l+2]-tick[2*l])/TICKS_MS, 4) if nxt else None)
        out[card(q.rank, q.card)] = dict(span=span, period=period)
    log.emit(e, 'experts_stamps', cards=out, spec_layers=sorted(_chunk))


def admit(e, p, words, prime=False):
    """Queue the experts of the rows. Returns (a function that waits for the end and says what the cards did, the time when the host knew their
    numbers). prime: also run what is seldom needed, so that TT-NN has the programs."""
    tt = e.device.tt
    if p.layer == 0:
        _chunk.clear()
        if prime:
            quarters(e, p)
    a = admission(p, *KEY)
    cmd = a.commands        # a Split
    cmd.tables.submit()
    reads = []
    for q in a.ep:
        host = _host(tt, tuple(q.locals['jobs.work'].shape))
        tt.copy_device_to_host_tensor(q.locals['jobs.work'], host[0], blocking=False)
        reads.append((host, tt.record_event(q.device)))
    cmd.experts.submit()
    said = []
    for q, ((host, _), event) in zip(a.ep, reads, strict=True):
        tt.event_synchronize(event)
        table = np.array(host.to_numpy(), copy=True)
        said.append(_decode(table))
        if said[-1].sig != SIG or said[-1].bad:
            raise RuntimeError(('EP schedule', q.rank, q.card, said[-1]))
        said[-1].left = int(table[0, LEFT])
    mark = time.perf_counter_ns()
    if said[LEAF].cold:
        raise RuntimeError('cold expert DMA on c1')
    a.left = [w.left for w in said]
    full = any(w.left > ROOM for w in said)
    for left, commands in zip(a.left, cmd.second):
        if (left or prime) and not full:
            commands.submit()
    mine, pairs = sum(w.live+w.left for w in said), (N if e.chunk_fill is None else e.chunk_fill)*TOP_K
    # The first pass has room for less than one expert when the next one does not fit, and an expert has N results at most. So if a card has more than two
    # passes hold, its host has more than this, and both hosts know that.
    if max(mine, pairs-mine) > 2*ROOM-N:
        full, _ = words.both(FULL, full)
    if full:
        done = quarters(e, p, a.ep)
        a.ask.submit()
    else:
        cmd.back.submit()               # which asks, too
    if full:
        return done
    _chunk.append(p.layer)

    def pending():
        stats = chunk_experts_host.counts(a)
        if p.layer == LAST-1:           # the last one with experts (chunk_layer_four.Rows)
            _report(e, a)
        return [[0, N]], stats
    return pending, mark
