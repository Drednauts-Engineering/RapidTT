"""Token driver: the engine on the cards of the layout (--graph), or the reference on the CPU of one or two hosts.

options() reads the command line, engine() builds what it describes and closes it, answer() runs requests on it. The
server (serve_worker) takes the first two. DeepSeek V4.1 has an engine of its own, the other models share one (ON_NN).

options() also refuses a model that the kernels cannot compute. With such a model a module of the engine may not even load,
so whatever starts on the cards imports them after it."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

from . import nets
from .engine import Sequence
from .link import IDS, Alone, Link
from .nets import GRAPHS
from .paged_kv import PAGE_TOKENS, pool_target, short_pool
from .serve_teardown import Teardown, close_engine
from .spec import ACTIVE, HUB, LAYOUT, LEAF, MACHINE, MODEL, PRECISION
from .spec.kernels import check

CONTEXT, VOCAB, BOS, EOS = MODEL.context, MODEL.vocab, MODEL.bos, MODEL.eos
BLOCK = getattr(MODEL.draft, 'block', 0)            # proposals of the draft model, where the release has a number
CHUNK = 16                                          # rows of a prompt between two requests for n-gram entries
NGRAM_AHEAD = 256                                   # the same when a session keeps to the prompt steps that it recorded
HEAD = LAYOUT.head_rank                             # samples and prints
ON_NN = MODEL.name in GRAPHS                        # its engine is nn/engine.py
NO_IMAGES = 'it was started with --no-images'       # Engine.no_images


def generate(model, prompts, count, chunk=CHUNK, metrics=None, lookahead=0, hint=(), ids_only=False, *, reuse_prefill=False):
    """Decode one sequence on an engine: ([0], [token], logits or None, seconds) for every token.

    The last token is returned, not fed back. reuse_prefill: take a rest of the prompt in steps of seven rows, where it
    would need a width that a session has not recorded."""
    if len(prompts) != 1:
        raise ValueError('the decoder takes one sequence per request, the server several')
    prompt, = prompts
    block, link = model.draft_block, model.link
    if block:
        if hint or not 0 <= lookahead <= block:
            raise ValueError(f'neural drafting requires up to {block} unhinted proposals')
        lookahead = lookahead or block
    elif not 0 <= lookahead <= 31 or (hint and not lookahead):
        raise ValueError('lookup needs 1–31 proposed tokens')
    if count < 1 or chunk < 1 or not prompt or len(prompt)+count-1 > model.slot_positions:
        raise ValueError(f'need a prompt, and with {count} tokens at most {model.slot_positions} positions')
    if any(not 0 <= t < VOCAB for t in prompt):
        raise ValueError('invalid prompt token')
    prefix, pool = len(prompt)-1, model.paged_kv
    tail, narrow_from = 0, None
    if model.ngram_ahead:
        # prefill() splits each piece into the widths that it keeps recorded: 8, 7 and 1.
        chunk = model.ngram_ahead
    elif prefix:
        if not lookahead:
            # Only a partial group in a partial chunk can include the last input.
            tail = (prefix % chunk) % model.micro
        if reuse_prefill and (lookahead or ids_only):
            # Pay a deficit of d rows with d groups of seven instead of a
            # one-off short shape. Never add a step or split off a B1 tail.
            # Lookup keeps its last input; plain full logits keep their exact
            # readback width. Both ranks decide only from negotiated inputs.
            length = prefix if lookahead else prefix+1
            deficit = -length % 8
            if 1 <= deficit <= 6 and length >= 7*deficit:
                narrow_from = length - 7*deficit
                if not lookahead:
                    tail = 6
    # Zero is not a legal explicit chunk: distinguish balanced and exact
    # chunking in the hello, before the first blocking receive.
    link.hello(prompts, count, False, chunk if narrow_from is None else 0, lookahead, hint)
    start = time.monotonic()

    def chunk_end(pos, limit):
        if narrow_from is not None:
            limit = min(limit, narrow_from if pos < narrow_from else pos+7)
        return min(limit, pos+chunk)

    seq, pos = Sequence(), 0
    if pool is not None:
        # The rows of a last block may reach behind the last token.
        model.reserve([seq])
        pool.allocate_for_slot(model.slots[seq], min(model.slot_positions, len(prompt)+count+model.micro))
    while pos < prefix-tail:
        end = chunk_end(pos, prefix-tail)
        model.prefetch(prompts, end, chunk_end(end, prefix+1))
        model.prefill([seq], [prompt[pos:end]])
        pos = end
    if metrics is not None:
        elapsed = time.monotonic()-start
        metrics.update(prefill_tokens=pos, prefill_seconds=elapsed, prefill_tps=pos/elapsed if pos and elapsed else None)
    try:
        if lookahead:
            from .lookup import graph_greedy
            yield from graph_greedy(model, [seq], [prompt[-1]], count, lookahead, hint, metrics, ids_only)
            return
        rows = prompt[pos:]
        model.reserve([seq])
        for _ in range(count):
            traffic = link.sent+link.received
            before = time.monotonic()
            logits = model.run([seq], [rows], True, full=not ids_only)
            ids = model.last_ids
            if len(ids) != len(rows) or any(not 0 <= t < VOCAB for t in ids):
                raise FloatingPointError('invalid predictions')
            if ids_only:
                logits = None
            elif logits is not None:
                logits = logits[-1:]
            elapsed = time.monotonic()-before
            if metrics is not None:
                metrics.update(step_tps=1/elapsed, per_row_tps=1/elapsed, wire_bytes=link.sent+link.received-traffic)
            rows = ids[-1:]
            yield [0], rows, logits, elapsed
            if rows[0] == EOS:
                return
    finally:
        if pool is not None:
            pool.free_slot(model.slots[seq])
        model.retire([seq])


def reference(model, prompts, count, trace=None, ced=False, chunk=1, metrics=None, lookahead=0, hint=()):
    """Decode several sequences on the CPU model: (rows that go on, their tokens, logits, seconds) for every step."""
    from .v41.reference_model import Sequence
    n = len(prompts)
    if (not n or not 1 <= count <= CONTEXT or len({len(p) for p in prompts}) != 1 or
            not prompts[0] or len(prompts[0])+count > CONTEXT):
        raise ValueError(f'need nonempty equal-length prompts within the {CONTEXT} context')
    if not 1 <= chunk <= CONTEXT:
        raise ValueError(f'chunk must be between 1 and {CONTEXT}')
    if not 0 <= lookahead <= 127 or (hint and not lookahead):
        raise ValueError('lookup needs 1–127 proposed tokens per sequence')
    link = model.link
    prefix = len(prompts[0])-1
    boundary = max(0, prefix+1-2560) if ced else 0
    if link:
        link.hello(prompts, count, ced, chunk, lookahead, hint)
    start = time.monotonic()
    common = 0
    if n > 1:
        common = next((i for i in range(prefix) if any(p[i] != prompts[0][i] for p in prompts[1:])), prefix)
    seq = [Sequence()]
    for lo, hi in ((0, common), (common, prefix)):
        if lo == common and len(seq) < n:
            seq.extend(seq[0].fork() for _ in range(n-1))
        pos = lo
        while pos < hi:
            kv_only = pos < boundary
            end = min(boundary if kv_only else hi, hi, pos+chunk)
            if end == pos+1:
                model.step(seq, [p[pos] for p in prompts[:len(seq)]], trace, False, kv_only=kv_only)
            else:
                model.prefill(seq, [p[pos:end] for p in prompts[:len(seq)]], trace, kv_only=kv_only)
            pos = end
    if metrics is not None:
        elapsed = time.monotonic()-start
        reused = common*(n-1)
        # The first output step pays for the whole shared group.
        computed = n*prefix-reused
        metrics.update(prefill_tokens=computed, reused_tokens=reused, prefill_seconds=elapsed,
                       prefill_tps=computed/elapsed if computed and elapsed else None)
    tokens = [p[-1] for p in prompts]
    if lookahead:
        from .lookup import verify_greedy
        yield from verify_greedy(model, seq, tokens, count, lookahead, hint, trace, metrics)
        return
    active = list(range(n))
    for _ in range(count):
        traffic = link.sent+link.received if link else 0
        before = time.monotonic()
        logits = model.step(seq, tokens, trace)
        if link and link.rank != HEAD:
            tokens = np.frombuffer(link.recv(IDS, 40, len(seq), 4*len(seq)), '<i4').tolist()
        else:
            tokens = logits.argmax(axis=-1).tolist()
            if link:
                link.send(IDS, 40, len(seq), np.asarray(tokens, '<i4').tobytes())
        elapsed = time.monotonic()-before
        if model.profiles:
            model.profiles[-1]['seconds'] = elapsed
        if metrics is not None:
            metrics.update(step_tps=len(seq)/elapsed, per_row_tps=1/elapsed,
                           wire_bytes=link.sent+link.received-traffic if link else 0)
        yield active, tokens, logits, elapsed
        keep = [i for i, t in enumerate(tokens) if t != EOS]
        if not keep:
            return
        seq = [seq[i] for i in keep]
        tokens = [tokens[i] for i in keep]
        active = [active[i] for i in keep]


def session(link, count):
    """Share weights and Metal programs across requests, never sequence state."""
    while True:
        print('RAPIDTT_READY', file=sys.stderr, flush=True)
        line = link.source.readline() if link else sys.stdin.buffer.readline()
        if not line.strip():
            return
        item = json.loads(line)
        if not isinstance(item, dict) or 'ids' not in item or set(item) - {'ids', 'tokens'}:
            raise ValueError('expected ids per request, plus optional tokens')
        size = item.get('tokens', count)
        if type(size) is not int:
            raise ValueError('tokens must be an integer')
        ids = item['ids']
        if not isinstance(ids, list) or any(not isinstance(row, list) or
                any(type(i) is not int or not 0 <= i < VOCAB for i in row) for row in ids):
            raise ValueError('expected an array of token ID arrays')
        yield ids, size


def options(argv=None, *, chunked=False):
    """The command line, checked, and with what follows from it filled in. With --graph a model or a precision without
    kernels ends the process here, with every reason.

    chunked: the cards also run the chunked prefill (prefill), which needs kernels, weight images, L1 and room of its own."""
    p = argparse.ArgumentParser(description=__doc__.partition('\n')[0], allow_abbrev=False)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--ids', nargs='+', help='comma-separated prompt IDs per sequence')
    group.add_argument('--session', action='store_true', help='serve JSONL requests until EOF, reusing weights')
    p.add_argument('--tokens', type=int, default=1, help='number of new tokens')
    p.add_argument('--rank', type=int, choices=range(LAYOUT.ranks), help='which of the hosts this is, if there are two')
    p.add_argument('--chunk', type=int, help=f'rows of a prompt at a time (default {CHUNK}; a session with --dspark keeps to '
                                             'the steps that it recorded unless --chunk is given)')
    p.add_argument('--lookahead', type=int, help=f'verify up to N proposals at a time (default with --dspark: {BLOCK})')
    p.add_argument('--hint', metavar='IDS', help='comma-separated IDs of a text that tokens are proposed from')
    p.add_argument('--logits', help='prefix of optional .npy files')
    p.add_argument('--graph', action='store_true', help='run the engine on the cards')
    cards = p.add_argument_group('with --graph')
    cards.add_argument('--dspark', action='store_true', help='propose tokens with the draft model of the release')
    cards.add_argument('--no-images', dest='images', action='store_false', help='keep the encoder of images off the cards. Requests with images are refused, '
                       'and the KV and the experts have its memory')
    cards.add_argument('--verify-logits', action='store_true', help='read all logits back and print their hash')
    cards.add_argument('--save-routes', type=Path, metavar='FILE',
                       help=f'save the experts of every row and their counts on rank {HEAD}: a calibration (new .npz)')
    cards.add_argument('--record-programs', action='store_true',
                       help='print a receipt of every program sent to the cards on stderr at the end (record.py)')
    cpu = p.add_argument_group('without --graph')
    cpu.add_argument('--reduce-ep', action='store_true', help='each host sums what its experts add to a row')
    cpu.add_argument('--ced-tail', action='store_true', help='skip the decoder before the final 2560 inputs')
    cpu.add_argument('--trace', action='store_true')
    cpu.add_argument('--profile', action='store_true', help='emit per-layer host timings on stderr after each request')
    args = p.parse_args(argv)
    if args.graph:
        if args.rank is None:
            if LAYOUT.ranks > 1:
                p.error('--graph requires --rank: it runs on two hosts')
            args.rank = 0
        if args.reduce_ep or args.ced_tail or args.trace or args.profile:
            p.error('--reduce-ep, --ced-tail, --trace and --profile are for the CPU')
        args.images = args.images and bool(MODEL.vision)
        if ON_NN and (args.save_routes or args.record_programs):
            p.error('--save-routes and --record-programs are for DeepSeek V4.1')
        try:
            if ON_NN:
                nets.require()
            else:
                check(MODEL, LAYOUT, PRECISION, chunked)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
    elif args.dspark or args.verify_logits or args.save_routes or args.record_programs:
        p.error('--dspark, --verify-logits, --save-routes and --record-programs require --graph')
    if args.lookahead is None:
        args.lookahead = BLOCK if args.dspark else 0        # 0 with a draft: as many as the engine drafts at a time
    if args.dspark and (args.hint is not None or BLOCK and not 1 <= args.lookahead <= BLOCK):
        p.error(f'--dspark proposes 1–{BLOCK} tokens itself, without --hint')
    if args.hint is not None and not args.lookahead:
        p.error('--hint requires --lookahead')
    if args.save_routes:
        if args.save_routes.suffix != '.npz':
            p.error('--save-routes requires a new .npz file')
        if args.lookahead:
            p.error('--save-routes requires greedy decoding without proposals')
    # Without --chunk a session keeps to the prompt steps that it has recorded.
    args.reuse_prefill = args.session and args.chunk is None and not args.save_routes
    if args.chunk is None:
        args.chunk = MODEL.context if ON_NN else CHUNK      # the engine on nn/ divides a prompt itself
    args.ids_only = args.graph and not (args.verify_logits or args.logits)
    args.chunked = chunked
    return args


def prompts_of(args):
    """The one request on the command line, (token IDs per sequence, tokens to generate), and the hint."""
    def ids(text):
        return [int(s) for s in text.split(',')]
    return ([ids(row) for row in args.ids or [str(BOS)]], args.tokens), ids(args.hint) if args.hint else []


def reserved(rank, *, dspark, chunked, images):
    """Bytes of every card of a rank that must stay free when the experts get the rest."""
    from .v41.kv_plan import PEER_RESERVE_BYTES, replica_bytes, reserve_bytes, scan_bytes
    from .v41.executor import MICRO
    # Every card computes a part of the heads of every layer, so it copies the KV planes it does not own.
    copies = [replica_bytes(r) for r in range(LAYOUT.ranks)]
    room = [reserve_bytes(rank, CONTEXT, direct=True, width=MICRO, kvfmt=True)
            + sum(copies)-copies[rank] + scan_bytes(rank, HUB)]
    if LAYOUT.cards > 1:
        room.append(PEER_RESERVE_BYTES + sum(copies) + scan_bytes(rank, LEAF))
    if dspark:
        from .v41.draft_graph import reservation
        room = [a+b for a, b in zip(room, reservation(rank), strict=True)]
    if chunked:
        # What prefill_mib (spec/room.py) does not have: 180 MiB for the results of the experts that one pass over a chunk has no room for, and
        # 6 and 26 MiB for the weights of the next layer, which come while this one runs.
        from .v41.chunk_expert_products import SECOND
        from .v41.chunk_weights import BANK
        room = [r+SECOND+b for r, b in zip(room, BANK)]
    if chunked and images:                   # only this prefill takes images
        from .vision import reservation
        room[-1] += reservation()       # on the leaf, if there is one
    return tuple(room)


def reserve(args, device):
    """Keep that free, and the L1 of the draft."""
    if args.dspark:
        from .v41.draft_graph import reserve_l1
        reserve_l1(device)
    device.reserve_bytes = reserved(args.rank, dspark=args.dspark, chunked=args.chunked, images=args.images)


def check_room(args):
    """Refuse a machine that has no room for the experts, before a card is opened. Returns the bytes of them that every host gets into its RAM."""
    from .v41.expert_homes import check_room
    try:
        return check_room([reserved(rank, dspark=args.dspark, chunked=args.chunked, images=args.images) for rank in range(LAYOUT.ranks)], args.chunked)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None


def v41_pool(args, slots, pool, minimum):
    """Both ranks plan from the same description before any weights or kernels are loaded. auto: the positions of one model context, or as many as fit.
    What else there is on the cards makes the experts faster, also where all of them have a copy in RAM."""
    from bisect import bisect_left
    from .v41 import kv_plan as kv

    def plan(pages):
        kv.configure_paged(slots, pages*PAGE_TOKENS)
        try:
            return check_room(args)
        except SystemExit:
            return None

    asked = None if pool == 'auto' else pool
    target = pool_target(asked, MODEL.context)
    if plan(target//PAGE_TOKENS) is not None:
        return target

    def size(pages):
        kv.configure_paged(slots, pages*PAGE_TOKENS)
        return [kv.kv_bytes(r, c) for r in range(LAYOUT.ranks) for c in range(LAYOUT.cards)]
    page = max(b-a for a, b in zip(size(1), size(2)))
    bound = (MACHINE.gddr_gib << 30)//page
    maximum = bisect_left(range(1, bound+1), True, key=lambda p: plan(p) is None)*PAGE_TOKENS
    if maximum < slots*PAGE_TOKENS:
        kv.configure_paged(slots, slots*PAGE_TOKENS)
        check_room(args)                        # the weights themselves have no room
    if max(minimum, asked or 0) > maximum:
        raise SystemExit(short_pool(max(minimum, asked or 0), maximum, page))
    return maximum


@contextmanager
def nn_engine(args, *, teardown=None, slots=1, pool_tokens=None, minimum=0):
    """A StepEngine with the graph of the model. The cards of all hosts are one mesh.
    slots: sequences at a time. pool_tokens: positions of all of them together. None: as many as fit, at least minimum."""
    from .nn.cards import Cards
    from .nn.engine import StepEngine
    from .nn.link import MeshLink
    from .nn.weights import Weights
    from .vision import Converted
    room = nets.pool_room(pool_tokens or minimum, slots, args.images)
    td, net = teardown or Teardown(), nets.graph()
    try:
        weights = Weights(MACHINE.place(f'{ACTIVE["model"]}/{PRECISION.name}', f'config/active.json (precision {PRECISION.name})').path,
                          PRECISION.definition)
    except ValueError as exc:       # a set of another layout or definition
        raise SystemExit(str(exc)) from None
    encoder = Converted if args.images and Converted.there(weights) else None       # without its weights the engine takes no images
    try:
        beside = encoder.bytes(SimpleNamespace(n=LAYOUT.ranks*LAYOUT.cards), weights) if encoder else 0
        if room:
            beside += (pool_tokens or minimum)//PAGE_TOKENS*room[1]
        net.require(weights, LAYOUT.ranks, LAYOUT.cards, beside)
    except ValueError as exc:
        raise SystemExit(f'{MODEL.name} {PRECISION.name} on {LAYOUT.name}: {exc}') from None
    link = Link.stdio(args.rank) if LAYOUT.ranks > 1 else Alone.stdio()
    link.unbuffered()               # TT-Metal reads the messages of the other rank from the same stream
    cards = model = None
    done = False
    try:
        cards = Cards(LAYOUT.ranks, LAYOUT.cards, args.rank, (link.source, link.dest), trace_bytes=net.trace_bytes, ring=net.ring)
        if LAYOUT.ranks > 1:
            link = MeshLink(cards, link.source, link.dest)
        start = time.monotonic()
        model = StepEngine(cards, link, net, weights, slots=slots, pool_tokens=pool_tokens, draft=args.dspark, encoder=encoder, minimum=minimum,
                           maximum=room[0] if room else None)
        free, page, took = sum(model.holes()), model.storage.page_bytes(), model.seconds
        print(f'rank={args.rank} {MODEL.name} {PRECISION.name} on {LAYOUT.name}: loaded in {time.monotonic()-start-sum(took.values()):.1f} s, '
              f'{len(model.programs)} programs compiled in {took["compile"]:.1f} s and recorded in {took["record"]:.1f} s, '
              f'{model.traces()/1e6:.0f} of {net.trace_bytes/1e6:.0f} MB. The KV pool has {model.paged_kv.total_pages*PAGE_TOKENS} positions, '
              f'{PAGE_TOKENS} take {page/1e6:.1f} MB. {free/1e9:.2f} GB are left on every card. '
              f'It takes {"images" if model.images else "no images"}', file=sys.stderr, flush=True)
        if not args.images:
            model.no_images = NO_IMAGES
        elif not encoder:
            model.no_images = f'the weights of its encoder are missing, the folder {Converted.name} beside the sets of the model (docs/spec.md, 3)'
        yield model
        done = True
    except RuntimeError as exc:
        # Every slot has a page table of 1 KB in the L1 of all cores
        if model is None and slots > 8 and 'clash with L1 buffers' in str(exc):
            raise MemoryError(f'the tables of {slots} requests leave the programs too little L1: start with a smaller --batch') from None
        raise
    finally:
        td.phase = 'teardown'
        try:
            if model is not None:
                model.close()
        finally:
            if cards is not None:
                # After a failure the other host may be gone, so nobody waits for it.
                td.mark('close-mesh', together=done)
                cards.close(together=done)
                td.mesh_closed = True
                td.mark('mesh-closed')
            nets.close(net)


@contextmanager
def engine(args, *, plans=None, teardown=None, **nn):
    """What options() describes: with --graph an engine on the cards of this host, an Executor or for the models on nn/ what
    nn_engine() makes, and the CPU model without.

    It opens the cards and closes them when the block ends, however it ends. Nothing else closes them.
    plans: the class that keeps recorded steps, if it is not PlanCache.
    teardown: a serve_teardown.Teardown that notes the phases of the end.
    nn: slots and pool_tokens, for nn_engine(). Those of an Executor are in kv_plan.py."""
    if args.graph and ON_NN:
        with nn_engine(args, teardown=teardown, **nn) as model:
            yield model
        return
    from .v41.release_weights import Store
    store = Store()
    store.require(args.rank if LAYOUT.ranks > 1 else None, draft=args.dspark)
    if not args.graph:
        from .v41.reference_model import Model
        link = None if args.rank is None else Link.stdio(args.rank, args.reduce_ep)
        model = Model(store, link, profile=args.profile)
        try:
            yield model
        finally:
            model.close()
        return
    from .v41.executor import Executor
    from .v41.fabric import Fabric, OneHost
    from .v41.card_weights import Resident
    from .v41.expert_loading import preload
    from .v41.expert_store import attach
    from .v41.weight_shares import distribute
    check_room(args)
    link = Fabric.stdio(args.rank) if LAYOUT.ranks > 1 else OneHost.stdio()
    device = model = None
    done = False
    try:
        link.initialize()
        device = Resident(store, chunked=args.chunked)
        attach(device, args.rank)
        device.record_routes = args.save_routes is not None
        reserve(args, device)
        link.connect(device)
        if args.record_programs:    # before the first program, and before any graph takes tt.generic_op
            from .record import install
            install(device.tt, args.rank)
        distribute(device, link)
        preload(link, device)
        print(f'rank={args.rank} packed_budget_bytes={device.budgets} full_model_projection={device.supply_plan}\n'
              f'rank={args.rank} resident_bytes={device.pin_bytes} expert_bytes={device.used} '
              f'pinned_experts={len(device.bank)} load_seconds={device.load_seconds:.4f}', file=sys.stderr, flush=True)
        model = Executor(store, link, device, draft=args.dspark, ids_only=args.ids_only, plans=plans, images=args.images)
        if not args.images:
            model.no_images = NO_IMAGES
        if args.dspark and args.reuse_prefill:
            model.plans.dual = True
            model.ngram_ahead = NGRAM_AHEAD
        yield model
        print(f'rank={args.rank} graph={model.stats()}', file=sys.stderr)
        done = True
    finally:
        try:
            if model is not None:
                print(f'rank={args.rank} stream={device.stats()}\nrank={args.rank} fabric={link.stats()}', file=sys.stderr, flush=True)
        finally:
            close_engine(link, device, model, done, teardown or Teardown())
    if args.save_routes and args.rank == HEAD:
        device.save_routes(args.save_routes, model.input_rows)


def answer(args, model, jobs, hint=()):
    """Run the requests one after the other and print a line per step."""
    prints = args.rank in (None, HEAD)
    neural, ids_only = args.dspark, args.ids_only

    def trace(layer, ids, h):
        print('layer', layer, ids.tolist(), float(h.std()), file=sys.stderr, flush=True)

    def respond(request, prompts, count):
        if args.save_routes:
            # Both ranks reject an oversized request before either starts the graph.
            limit = model.device.ROUTE_LIMIT
            if model.input_rows + len(prompts[0]) + count - 1 > limit:
                raise ValueError(f'--save-routes exceeds {limit} input rows; split the calibration session')
        metrics = {}
        started = time.monotonic()
        if args.graph:
            rows = generate(model, prompts, count, args.chunk, metrics, args.lookahead, hint, ids_only,
                            reuse_prefill=args.reuse_prefill)
        else:
            rows = reference(model, prompts, count, trace if args.trace else None, args.ced_tail, args.chunk, metrics,
                             args.lookahead, hint)
        for i, (active, tokens, logits, elapsed) in enumerate(rows):
            if neural and not i:
                # Generation entry to first verified ID. Includes prefill,
                # control and the full first block, not its amortized time.
                metrics['ttft_seconds'] = time.monotonic()-started
            if prints and (logits is not None or ids_only):
                if args.logits:
                    stem = f'{args.logits}{request}-' if args.session else args.logits
                    np.save(Path(f'{stem}{i}.npy'), logits)
                if args.session:
                    metrics['request'] = request
                print(json.dumps(dict(step=i, rows=active, ids=tokens,
                                      sha256=None if logits is None else hashlib.sha256(logits.tobytes()).hexdigest(),
                                      seconds=round(elapsed, 6), **metrics)), flush=True)

    for request, job in enumerate(jobs):
        respond(request, *job)
        if args.profile:
            for step in model.profiles:
                data = dict(rank=args.rank, request=request, **step)
                print('RAPIDTT_PROFILE '+json.dumps(data, separators=(',', ':')), file=sys.stderr, flush=True)
            model.profiles.clear()


def main():
    args = options()
    job, hint = prompts_of(args)
    with engine(args) as model:
        jobs = session(model.link, args.tokens) if args.session else [job]
        answer(args, model, jobs, hint)


if __name__ == '__main__':
    main()
