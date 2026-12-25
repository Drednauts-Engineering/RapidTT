"""Prime the chunked prefill: build the plans of all layers, run each once, and capture as many traces as fit."""
from hashlib import sha256
import time
import numpy as np
from . import chunk_log as log, chunk_agree as u, weight_stream, chunk_experts_host
from .chunk_engram import Prefetch
from .chunk_layer_four import N, M, SHORTS, LAST, CARDS, TAIL_NORM, Rows, card
from .chunk_experts import KEY
from ..spec import HUB, LAYOUT, MODEL


# Content-addressed shared `post`/`tail` traces + self-calibrating EMA trace planner: it scales the estimates of the
# heavy layers online (`chunk._heavy_scale`) and tracks the bytes of a block (`chunk._blk_bytes`) and of a layer's expert
# sections and tail (`chunk._ep_tail_bytes`).
# Keep 80 MiB beyond plan_cache's 32 MiB slack for grouped startup plans.
TRACE_FLOOR = 112 << 20
SEGMENT_OPS = 1024  # The full-index subpasses add thousands of launches on owner c0.
# Reserve the later lookup fronts before spending space on low-op layers.
# Round up the projected per-layer costs after sharing the paged IO tables.
# The floor is checked independently before and after every capture.
LOOKUP_MIB = {2: 9, 8: 9, 14: 9, 20: 23, 24: 5, 28: 5, 32: 5, 36: 5}
# Window-only and lookup layers, whose fronts keep the hub path, and the last layer.
TRACE_HEAVY = frozenset(l for l, layer in enumerate(MODEL.layers) if not layer.mixer.lookup) | {*MODEL.selectors, MODEL.depth-1}


def _is_own_lookup_c0(l, rank, c):
    return c == HUB and l in MODEL.selectors and LAYOUT.layer_rank(l) == rank


def _est_prefix_bytes(l, rank, c):
    """First guess of the trace bytes of a front without its shared `post`. chunk._heavy_scale[c] corrects it online."""
    mb = 1 << 20
    if l == 0:
        return int((4.0 if c == 0 and rank == 0 else 2.8) * mb)
    if l == 1:
        return int((4.2 if c == 0 and rank == 0 else (3.1 if c == 0 else 3.0)) * mb)
    if l in (2, 8):
        return int((5.4 if c == 0 and rank == 0 else 3.5) * mb)
    if l == 14:
        return int((6.0 if c == 0 and rank == 0 else 4.0) * mb)
    if l == 20:
        return int((5.1 if c == 0 and rank == 1 else 3.3) * mb)
    if l in (24, 28, 32, 36):
        return int((4.2 if c == 0 and rank == 1 else 3.2) * mb)
    if l == LAST:
        return mb           # it needs a tenth of that, but _record_or_share wants 32 KiB for each of its 30 programs
    return int((3.0 if l < 20 else 2.8) * mb)


def _submit_ops(ops):
    for fn, a, b in ops:
        if fn is None:
            a(*b)
        else:
            fn(a, b)


def _prime_front(e, p):
    """Keep first-use JIT skew out of the duplex receive windows (chunk_exchange.DEADLINE).

    Drain all local endpoints and rendezvous only at whole-operation
    boundaries. Steady replay uses the original unsplit captured order.
    """
    order = p.commands.order
    cuts = p.prime_cuts
    if p.commands.segments or any(a >= b for a, b in zip((0, *cuts), (*cuts, len(order)))):
        raise ValueError('invalid eager wire boundaries')
    first = 0
    for stage, stop in enumerate(cuts, 212):
        with u.agree(e.link, stage):
            _submit_ops(g.ops[i] for g,i in order[first:stop])
            u.drain(p)
        first = stop
    _submit_ops(g.ops[i] for g,i in order[first:])


def _exec_trace(q, tid):
    q.tt.execute_trace(q.device, tid, blocking=False)


def _core_coords(ranges):
    if hasattr(ranges, 'ranges'):
        out = []
        for r in ranges.ranges():
            out.append((int(r.start.x), int(r.start.y), int(r.end.x), int(r.end.y)))
        out.sort()
        return tuple(out)
    return tuple(sorted(ranges))


def _section_sig(ops):
    """Return an exact SHA-256 content signature over all descriptors & buffer addresses, or None if unshareable."""
    if not ops:
        return None
    h = sha256()
    try:
        for fn, io, desc in ops:
            if fn is None or not hasattr(desc, 'kernels') or not hasattr(desc, 'cbs'):
                return None
            h.update(f'OP:{getattr(fn, "__name__", "")}:{len(io)}\n'.encode())
            for t in io:
                b = getattr(t, 'backing', None)
                b_info = (int(b.buffer_address()), tuple(b.shape), int(b.buffer_page_size())) if b is not None else None
                h.update(f'T:{int(t.buffer_address())}:{tuple(t.shape)}:{int(t.buffer_page_size())}:{t.dtype}:{b_info}\n'.encode())
            for k in desc.kernels:
                cfg = k.config
                u2d = tuple(str(x) for x in getattr(cfg, 'unpack_to_dest_mode', ()))
                cfg_sig = (
                    type(cfg).__name__,
                    str(getattr(cfg, 'processor', '')),
                    str(getattr(cfg, 'noc', '')),
                    str(getattr(cfg, 'noc_mode', '')),
                    str(getattr(cfg, 'math_fidelity', '')),
                    getattr(cfg, 'fp32_dest_acc_en', None),
                    getattr(cfg, 'dst_full_sync_en', None),
                    getattr(cfg, 'math_approx_mode', None),
                    u2d,
                )
                cta = tuple(int(x) for x in getattr(k, 'compile_time_args', ()))
                cra = tuple(int(x) for x in getattr(k, 'common_runtime_args', ()))
                defs = tuple(sorted((str(a), str(b)) for a, b in getattr(k, 'defines', ())))
                cr = _core_coords(k.core_ranges)
                h.update(f'K:{k.kernel_source}:{cr}:{cta}:{cra}:{defs}:{cfg_sig}\n'.encode())
                rta = k.runtime_args
                if hasattr(rta, 'items'):
                    for x, col in sorted(rta.items()):
                        for y, vals in sorted(col.items()):
                            h.update(f'R:{int(x)},{int(y)}:{tuple(int(v) for v in vals)}\n'.encode())
                else:
                    n_rta = len(rta)
                    seen = 0
                    h.update(f'RL:{n_rta}\n'.encode())
                    for sx, sy, ex, ey in cr:
                        for x in range(sx, ex + 1):
                            col = rta[x]
                            for y in range(sy, ey + 1):
                                try:
                                    vals = col[y]
                                except (IndexError, KeyError):
                                    continue
                                seen += 1
                                h.update(f'R:{x},{y}:{tuple(int(v) for v in vals)}\n'.encode())
                    if seen != n_rta:
                        return None
            for cb in desc.cbs:
                fmts = []
                for f in cb.format_descriptors:
                    df = int(f.data_format_as_uint8) if hasattr(f, 'data_format_as_uint8') else str(f.data_format)
                    tl = getattr(f, 'tile', None)
                    ts = (int(tl.height), int(tl.width), bool(tl.transpose)) if tl is not None else None
                    fmts.append((int(f.buffer_index), df, int(f.page_size), ts))
                has_buf = bool(cb.has_buffer()) if hasattr(cb, 'has_buffer') else False
                buf_a = int(cb.buffer_address()) if has_buf else 0
                addr_off = int(getattr(cb, 'address_offset', 0))
                h.update(f'CB:{int(cb.total_size)}:{has_buf}:{buf_a}:{addr_off}:{_core_coords(cb.core_ranges)}:{tuple(fmts)}\n'.encode())
            for sem in getattr(desc, 'semaphores', ()):
                h.update(f'S:{int(sem.id)}:{int(sem.initial_value)}:{sem.core_type}:{_core_coords(sem.core_ranges)}\n'.encode())
    except Exception:
        return None
    return h.digest()


def _record_or_share(e, chunk, q, ops, *, allow_share):
    """Return (segment, hit_bool, bytes_used) for contiguous non-callback `ops` on `q`, or (None, False, 0) if out of room."""
    c = q.card
    if not ops or any(op[0] is None for op in ops):
        return None, False, 0
    pool = chunk._shared_traces[c] if allow_share else None
    sig = _section_sig(ops) if pool is not None else None
    if sig is not None and sig in pool:
        return (q, None, (_exec_trace, (q, pool[sig]))), True, 0
    before = log.pools(e)[2 * c]
    # Preflight before recording. The old record-then-release policy can
    # attempt a whole L20 prefix larger than the physical trace region.
    if len(ops) > SEGMENT_OPS or before < TRACE_FLOOR + (len(ops) << 15):
        return None, False, 0
    if before < TRACE_FLOOR + (256 << 10):
        return None, False, 0
    tid = q.record(ops)
    try:
        after = log.pools(e)[2 * c]
    except BaseException:
        q.tt.release_trace(q.device, tid)
        raise
    if after < TRACE_FLOOR:
        q.tt.release_trace(q.device, tid)
        return None, False, 0
    used = max(0, before - after)
    if sig is not None:
        pool[sig] = tid
        return (q, None, (_exec_trace, (q, tid))), False, used
    return (q, tid, None), False, used


def _capture_tail_shared(e, chunk, p):
    """Capture p.tail per card using content-addressed shared trace reuse (keeps len(segments)==2)."""
    section = p.tail
    if not section.order:
        return [False, False]
    for q in section.queues:
        q.tt.synchronize_device(q.device)
    segs = []
    hits = [False, False]
    try:
        for q in reversed(section.queues):
            c = q.card
            card_ops = [g.ops[i] for g, i in section.order if g.card == c]
            if not card_ops:
                continue
            seg, hit, _ = _record_or_share(e, chunk, q, card_ops, allow_share=True)
            if seg is None:
                for rq, rtid, rcall in segs:
                    if rcall is None:
                        rq.tt.release_trace(rq.device, rtid)
                return [False, False]
            segs.append(seg)
            hits[c] = hit
    except BaseException:
        for rq, rtid, rcall in segs:
            if rcall is None:
                rq.tt.release_trace(rq.device, rtid)
        raise
    section.segments = segs
    return hits


def _capture_front_cards(e, chunk, p, l):
    """Capture p.commands per card with shared `post` + online self-calibrating EMA block-prefix traces."""
    section = p.commands
    if not section.order:
        return [0, 0], [False, False]
    rank = e.link.rank
    mb = 1 << 20
    blocks = p.blocks
    for q in section.queues:
        q.tt.synchronize_device(q.device)

    prefix_segs = [[], []]
    post_segs = [None, None]
    traced_blocks = [0, 0]
    post_hits = [False, False]
    owned_tids = []

    def record_prefix(q, ops):
        # One attempt owns only its new, unshared traces. A failed segment
        # must leave the other card, the post and all shared traces intact.
        mark = len(owned_tids)
        segments, used = [], 0
        for start in range(0, len(ops), SEGMENT_OPS):
            seg, _, charge = _record_or_share(e, chunk, q, ops[start:start+SEGMENT_OPS], allow_share=False)
            if seg is None:
                while len(owned_tids) > mark:
                    rq, tid = owned_tids.pop()
                    rq.tt.release_trace(rq.device, tid)
                return [], 0
            owned_tids.append((q, seg[1]))
            segments.append(seg)
            used += charge
        return segments, used

    try:
        for q in reversed(section.queues):
            c = q.card
            b_start = blocks[0][0]
            b_end = blocks[7][1]
            pre_ops = [g.ops[i] for g, i in p.order[:b_start] if g.card == c]
            blk_ops = [[g.ops[i] for g, i in p.order[a:b] if g.card == c] for a, b in blocks]
            post_ops = [g.ops[i] for g, i in p.order[b_end:p.boundary] if g.card == c]
            if not (pre_ops or post_ops or any(blk_ops)):
                continue

            # 1. `post_ops`: 0.3 MiB, and nothing if another layer has the same.
            if post_ops:
                pseg, phit, _ = _record_or_share(e, chunk, q, post_ops, allow_share=True)
                if pseg is not None:
                    post_segs[c] = pseg
                    post_hits[c] = phit
                    if pseg[2] is None:
                        owned_tids.append((q, pseg[1]))

            # 2. Online self-calibrating remaining trace budget for prefix (`pre_ops + blk_ops[0..K-1]`).
            free_tr = log.pools(e)[2 * c]
            ep_tail_est = chunk._ep_tail_bytes[c]
            rem_ep_tail = sum(ep_tail_est + (k in TAIL_NORM) * int(0.45 * mb) for k in range(l+1, LAST))
            h_scale = chunk._heavy_scale[c]
            # The non-owner EMA is a poor predictor of 1M or subset lookups.
            rem_heavy = sum((LOOKUP_MIB[k] << 20) if _is_own_lookup_c0(k, rank, c)
                            else int(_est_prefix_bytes(k, rank, c) * h_scale)
                            for k in TRACE_HEAVY if k > l)
            blk_est = chunk._blk_bytes[c]
            pre_est = int(0.18 * mb)

            if l in TRACE_HEAVY:
                target_k = 8
            else:
                rem_fol = sum(1 for k in range(l, MODEL.depth) if k not in TRACE_HEAVY)
                avail_fol = max(0, free_tr - TRACE_FLOOR - rem_ep_tail - rem_heavy)
                per_fol = avail_fol / max(1, rem_fol)
                target_k = 0
                for k_try in range(8, 0, -1):
                    if pre_est + k_try * blk_est <= per_fol:
                        target_k = k_try
                        break
                if target_k == 0 and avail_fol >= pre_est + blk_est:
                    target_k = 1

            # 3. Record prefix (`pre_ops + blk_ops[0..K-1]`), stepping K down if the actual size approaches TRACE_FLOOR.
            chosen_k = 0
            for k_try in range(target_k, 0, -1):
                pref_ops = list(pre_ops)
                for b in range(k_try):
                    pref_ops.extend(blk_ops[b])
                segments, used = record_prefix(q, pref_ops)
                if segments:
                    prefix_segs[c] = segments
                    chosen_k = k_try
                    # Don't feed an owner-only spike into the other layers' EMA.
                    if used > 0 and not _is_own_lookup_c0(l, rank, c):
                        if l in TRACE_HEAVY:
                            base_est = max(1, _est_prefix_bytes(l, rank, c))
                            ratio = (used * (8.0 / k_try)) / base_est
                            ratio = max(0.30, min(1.25, ratio))
                            chunk._heavy_scale[c] = 0.6 * ratio + 0.4 * chunk._heavy_scale[c]
                        elif used > pre_est:
                            obs = max(int(0.12 * mb), int((used - pre_est) / k_try))
                            chunk._blk_bytes[c] = int(0.6 * obs + 0.4 * chunk._blk_bytes[c])
                    break
            traced_blocks[c] = chosen_k
    except BaseException:
        for rq, rtid in owned_tids:
            rq.tt.release_trace(rq.device, rtid)
        raise

    # Nonblocking FIFO submission only. Neither card may drain while the other
    # still has sends or receives in its prefix or the interleaved eager suffix.
    if any(prefix_segs) or any(post_segs):
        ordered = prefix_segs[1] + prefix_segs[0]
        b_end = blocks[7][1]
        prefix_end = [blocks[traced_blocks[c] - 1][1] if traced_blocks[c] > 0 else 0 for c in CARDS]
        rem_interleaved = []
        for pos, (g, op_i) in enumerate(p.order[:p.boundary]):
            c = g.card
            if pos < prefix_end[c]:
                continue
            if pos >= b_end and post_segs[c] is not None:
                continue
            rem_interleaved.append(g.ops[op_i])
        if rem_interleaved:
            ordered.append((section.queues[0], None, (_submit_ops, (rem_interleaved,))))
        posts = [post_segs[c] for c in (1, 0) if post_segs[c] is not None]
        ordered += posts
        section.segments = ordered
        if len(posts) == len(section.queues):
            p.posts = [(q, None, (_exec_trace, (q, tid)) if call is None else call) for q, tid, call in posts]
        # Only the full front owns these traces. The recorded prefix
        # ends at an exact block boundary on each card.
        p.front_traces = [(prefix_segs[c], sum(g.card == c for g, _ in p.order[:prefix_end[c]]))
                          for c in CARDS]
    return traced_blocks, post_hits


def masked_prefix(p, cmd, end):
    """Borrow complete prefix traces. Never replay across a masked boundary."""
    traces = p.front_traces
    consumed = [0, 0]
    for c in (1, 0):
        segments, total = traces[c]
        limit = sum(g.card == c for g, _ in p.order[:end])
        for q, tid, call in segments:
            stop = min(total, consumed[c] + SEGMENT_OPS)
            if stop > limit or call is not None:
                break
            cmd.segments.append((q, None, (_exec_trace, (q, tid))))
            consumed[c] = stop
    if not cmd.segments:
        return
    # Keep all remaining ops interleaved, including the unique terminal
    # projection, plus post. Each queue sees exactly its original operations.
    eager = []
    for g, i in cmd.order:
        if consumed[g.card]:
            consumed[g.card] -= 1
        else:
            eager.append(g.ops[i])
    if any(consumed):
        raise RuntimeError('masked trace exceeds the live front')
    if eager:
        cmd.segments.append((cmd.queues[0], None, (_submit_ops, (eager,))))


def upload(e,hold,x,t):
    a=np.ascontiguousarray(x).view('I')
    if tuple(a.shape)!=tuple(t.shape):raise ValueError(('upload',a.shape,t.shape))
    b=weight_stream.host_u32(e.device.tt,a);hold.extend([a,b]);e.device.tt.copy_host_to_device_tensor(b,t)


def _capture_experts(e,chunk,p):
    """The tail and the experts of a layer, as long as there is room. Returns for each card whether a layer before has the same tail."""
    before=log.pools(e)
    hits=_capture_tail_shared(e,chunk,p);u.drain(p)
    if p.tail.segments and len(p.tail.segments)!=2:
        raise RuntimeError('trace split')
    section=p.ep_cmd[KEY].commands
    if min(log.pools(e)[0::2]) >= TRACE_FLOOR + max(1<<20,len(section.order)<<15):
        section.capture();u.drain(p)
        if min(log.pools(e)[0::2]) < TRACE_FLOOR:
            section.close()  # keeps the eager operation list
    after=log.pools(e)
    if p.layer==0 or p.layer not in TAIL_NORM:
        mb = 1 << 20
        for c in CARDS:
            used = max(0, before[2 * c] - after[2 * c])
            if used > 0:
                obs = max(int(0.06 * mb), min(int(0.22 * mb), used))
                chunk._ep_tail_bytes[c] = int(0.5 * obs + 0.5 * chunk._ep_tail_bytes[c])
    return hits


def prime(e,ids,chunk,controls,words):
    """The first chunk of a made-up prompt. words: chunk_agree.Words."""
    rank=e.link.rank
    setup=time.perf_counter_ns()
    with u.agree(e.link,51):
        fetch=(Prefetch(e.device.store,[ids[max(0,j+1-MODEL.ngram.order):j+1] for j in range(N)])
               if rank==LAYOUT.ngram_rank else None)
        if tuple(e.storage.fixed[0]["links.rx"])!=chunk.rx:raise ValueError("stale RX address in retained program")
        hold=[]
        for t in chunk.ctrl:upload(e,hold,controls,t)
        for q,t in zip(chunk.base,chunk.t,strict=True):
            start=card(q)*M
            upload(e,hold,np.stack([e.embedding(int(x)) for x in ids[start:start+M]]),t.emb)
        for q in chunk.base:
            q.tt.synchronize_device(q.device)
        hold.clear()
        log.emit(e,'chunk',first=0,prime=True,pools=log.pools(e),ns=time.perf_counter_ns()-setup)
    try:
        for l in range(MODEL.depth):
            start=time.perf_counter_ns()
            with u.agree(e.link,90+l):
                if l in chunk.cache:raise ValueError('plan already built')
                p=chunk.cache[l]=Rows(e,e.device.chunk_images[l],l,chunk)
                e.device.stages.ask(p)
                if fetch and l in MODEL.ngram_layers:
                    rows,st=fetch.get(l);upload(e,p.hold,rows,p.table)
                    log.emit(e,'engram',l=l,**st)
                u.drain(p);e.device.stages.wait(p)
                p.hold.clear()
                log.emit(e,'built',l=l,ops=len(p.order),pools=log.pools(e))
            try:
                submit=time.perf_counter_ns()
                _prime_front(e, p)
                # The kernels for the windows of the draft model are compiled now, and not in the first chunk of a prompt.
                if p.seed_cmds:
                    from .chunk_extras import seed_blocks
                    for b in seed_blocks(None):p.seed_cmds[b].submit()
                u.drain(p);ep=time.perf_counter_ns()
                batches,stats=chunk_experts_host.admit(e,p,words,prime=True)[0]() if l<LAST else ([],[])
                tail=time.perf_counter_ns()
                p.tail.submit()
                u.drain(p);done=time.perf_counter_ns()
                with u.agree(e.link,140+l):
                    log.emit(e,'primed',n=N,l=l,build=submit-start,front=ep-submit,ep=tail-ep,tail=done-tail,
                             batches=batches,stats=stats,pools=log.pools(e))
            finally:p.hold.clear()
            p.usual()
            # Capture only after the corresponding eager path has been exercised.
            # Prioritize compact shared tails and EP sections within the available budget,
            # then capture p.commands per card with shared `post` + online-calibrated block-prefix traces.
            with u.agree(e.link,60):
                tail_hits=_capture_experts(e,chunk,p) if l<LAST else ()
                traced_blocks,post_hits=_capture_front_cards(e,chunk,p,l)
                u.drain(p)
            traced_front=[k==8 for k in traced_blocks]
            log.emit(e,'retained',l=l,front=all(traced_front),front_cards=[int(x) for x in traced_front],
                     front_blocks=traced_blocks,post_shared=[int(x) for x in post_hits],
                     tail_shared=[int(x) for x in tail_hits],
                     tail=bool(p.tail.segments),
                     ep=any(a.commands.segments for a in p.ep_cmd.values()),pools=log.pools(e))
    finally:
        if fetch:fetch.close()


def prime_short(e,chunk,controls,words):
    """Build the plans of the short chunks (chunk_layer_four.Rows) and run each once, so that TT-NN has all of their programs. They are not
    captured: the traces of 512 rows alone would take 21 MB on the first card. A server has about 40 MB free there, and
    plan_cache keeps 32 of those for the steps. controls(rows): of such a chunk."""
    for rows in SHORTS:
        if chunk.lots:chunk.lots.chunk(rows,())
        _prime_short(e,chunk,rows,controls(rows),words)


def _prime_short(e,chunk,rows,controls,words):
    hold=[]
    for t in chunk.ctrl:upload(e,hold,controls,t)
    for l in range(MODEL.depth):
        with u.agree(e.link,90+l):
            p=chunk.short[rows][l]=Rows(e,e.device.chunk_images[l],l,chunk,rows)
            e.device.stages.ask(p)
            u.drain(p);hold.clear();e.device.stages.wait(p)
        p.front(rows,controls).submit()
        for b in p.seed_cmds or ():b.submit()
        with u.agree(e.link,140+l):u.drain(p)
        p.usual()
        if l==LAST:break
        pending,_=chunk_experts_host.admit(e,p,words)
        p.tail.submit()
        with u.agree(e.link,140+l):
            u.drain(p);pending()
