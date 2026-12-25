"""Engine rank for the RapidTT HTTP server: ``python -m rapidtt.serve_worker --rank N ...``.

``run.engine`` builds the engine on the cards of this host and closes it; ``serve_engine.Driver`` or
``batch_driver.BatchDriver`` serves requests on it until the frontend asks for the shutdown. Then the rank drops every
reference to the engine (``released``: nothing that holds a TT-NN object is left for interpreter exit, where nanobind
abandons it), reports ``closed`` and waits for the frontend's RELEASE (sent once both ranks closed) before exiting. See
``serve_teardown`` for the sequence.

Options of its own (the rest goes to ``run.options``, with --graph and --session: --dspark, and --no-images, which leaves the encoder of images
off the cards):
  --control PATH        rank 1: FIFO for ``stop <id>`` lines from the frontend
  --warmup auto|off     auto: record the usual steps before the first READY
  --release-timeout S   longest wait for the frontend's RELEASE after the mesh is closed (default 600)
  --toy                 offline: plain Link over stdin/stdout and toy.ToyExecutor (no TT-NN)
  --toy-pf N, --toy-delay S, --toy-no-eos   rows per piece of a prompt, per-step delay, no EOS
  --[no-]chunked-prefill     feed long prompts, and those with images, in chunks of 4,096 rows (needs --kv-pool)
  --[no-]radix-cache    share 4K prefixes (enabled for paged KV)
  --radix-snapshot-gb N per-rank boundary snapshot budget (default 4.0)
  --kv-pool SIZE        the sequences share a pool of KV pages of 4K positions. The models on nn/ always do: the pool is as large as the
                        memory of the cards allows, and this is the most that it gets
  --kv-slots N          number of ring slots with --kv-pool, at most 8 for DeepSeek V4.1 (default 8)
  --slot-context N      without --kv-pool: positions of a slot (default: the context divided by --batch)
  --[no-]dspark-multi   draft for several requests at a time
  --kv-offload-gb N, --kv-offload-min-tokens N   host RAM for the KV of idle and suspended requests (default 0: none)
  --batch N             requests at a time (default 1). Several requests, and any number with --kv-pool, are served by
                        ``batch_driver.BatchDriver`` with the plan cache ``batch_plans.BatchPlanCache``. With --toy the
                        multi-slot toy engine, which takes images with --kv-pool and --chunked-prefill
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext, redirect_stderr
from functools import partial
import io
import math
import os
from pathlib import Path
import struct
import sys
import traceback

from .nets import GRAPHS, kind
from .paged_kv import PAGE_TOKENS, parse_kv_pool, positions
from .server_args import add_paged_args
from .serve_teardown import (EXIT_CHANNEL, EXIT_ERROR, EXIT_OK, EXIT_SIGNAL, SafeStream, Teardown, Terminated,
                             describe, drop_tracebacks, orphan_watch)
from .spec import LAYOUT, MACHINE, MODEL
from .worker_proto import TOY_BARRIER, ChannelClosed, ControlSource, event_line


def _options(argv):
    """(the server's options, --rank, --lookahead and --chunk, everything that is for run.options)"""
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    add_paged_args(p)
    p.add_argument('--slot-context', type=int)
    p.add_argument('--max-model-len', type=positions)
    p.add_argument('--control')
    p.add_argument('--warmup', choices=('auto', 'off'), default='auto')
    p.add_argument('--release-timeout', type=float, default=600.0)
    p.add_argument('--toy', action='store_true')
    p.add_argument('--toy-pf', type=int, default=0)
    p.add_argument('--toy-delay', type=float, default=0.0)
    p.add_argument('--toy-no-eos', action='store_true')
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--chunked-prefill', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--radix-cache', action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--radix-snapshot-gb', type=float, default=4.0)
    p.add_argument('--dspark-multi', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--kv-offload-gb', type=float, default=0.0)
    p.add_argument('--kv-offload-min-tokens', type=int, default=512)
    ours, rest = p.parse_known_args(argv)
    if ours.batch < 1:
        raise SystemExit('--batch must be positive')
    nn = MODEL.name in GRAPHS and not ours.toy
    paged = ours.kv_pool is not None or nn
    if ours.batch > 32:
        raise SystemExit('--batch cannot exceed 32: a step has at most 32 rows')
    if nn and ours.batch > (most := kind(MODEL).people):
        raise SystemExit(f'--batch {ours.batch}: with {MODEL.name} a step can have at most {most} requests')
    if ours.kv_slots is None:
        ours.kv_slots = ours.batch if nn else 8
    if paged and ours.batch > ours.kv_slots:
        raise SystemExit(f'--batch {ours.batch} exceeds the {ours.kv_slots} --kv-slots')
    if ours.max_model_len and ours.max_model_len > (ours.slot_context or MODEL.context):
        raise SystemExit(f'--max-model-len exceeds the per-request context of {ours.slot_context or MODEL.context} positions')
    ours.minimum = parse_kv_pool(ours.max_model_len) if ours.max_model_len else 0
    if ours.kv_pool not in (None, 'auto'):
        try:
            ours.kv_pool = max(parse_kv_pool(ours.kv_pool), ours.minimum)
        except ValueError as error:
            raise SystemExit(str(error)) from None
        if ours.kv_pool < ours.kv_slots*PAGE_TOKENS:
            raise SystemExit(f'--kv-pool needs at least one page of {PAGE_TOKENS} positions per slot ({ours.kv_slots} slots)')
    ours.batching = ours.batch > 1 or paged
    if ours.kv_pool is not None and ours.slot_context is not None:
        raise SystemExit('--slot-context gives every slot positions of its own, --kv-pool lets them share')
    if not paged:
        for flag, given in ('--chunked-prefill', ours.chunked_prefill), ('--radix-cache', ours.radix_cache):
            if given:
                raise SystemExit(f'{flag} needs the pages of --kv-pool')
    if ours.kv_offload_gb and not ours.batching:
        raise SystemExit('--kv-offload-gb needs --kv-pool or several requests (--batch)')
    if ours.radix_cache is None:
        ours.radix_cache = paged and not ours.toy
    if not math.isfinite(ours.radix_snapshot_gb) or ours.radix_snapshot_gb < 0:
        raise SystemExit('--radix-snapshot-gb must be finite and nonnegative')
    if not math.isfinite(ours.kv_offload_gb) or ours.kv_offload_gb < 0.0:
        raise SystemExit('--kv-offload-gb must be >= 0')
    if ours.kv_offload_min_tokens < 1:
        raise SystemExit('--kv-offload-min-tokens must be >= 1')
    q = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    q.add_argument('--rank', type=int, choices=range(LAYOUT.ranks))
    q.add_argument('--lookahead', type=int)
    q.add_argument('--chunk', type=int)
    engine, unknown = q.parse_known_args(rest)
    if ours.toy:
        unknown += ['--radix-cache']*ours.radix_cache + ['--kv-offload-gb']*(ours.kv_offload_gb > 0)
        if unknown:
            raise SystemExit(f'the toy engine has no {" ".join(unknown)}')
    return ours, engine, rest


def should_warm(model) -> bool:
    return (model.plans.dual and not model.input_rows and not model.warm
            and bool(model.draft_block) and not model.slots and not model.failed)


def _protect_output(rank):
    """stdout/stderr that never raise (see serve_teardown.SafeStream); the fallback log goes to RAPIDTT_SERVE_LOG_DIR, or to the root of this tree."""
    root = os.environ.get('RAPIDTT_SERVE_LOG_DIR') or Path(os.path.abspath(__file__)).parents[1]
    log = Path(root) / f'serve_worker.rank{rank}.log'
    sys.stderr = SafeStream(sys.stderr, str(log), fd=2)
    sys.stdout = SafeStream(sys.stdout, str(log), fd=1)


def _exit_code(exc):
    if exc is None:
        return EXIT_OK
    if isinstance(exc, Terminated):
        return EXIT_SIGNAL
    if isinstance(exc, ChannelClosed):
        return EXIT_CHANNEL
    return EXIT_ERROR


def engine_options(ours, rest):
    """The options of the engine. Refuses what cannot run, before it takes a card."""
    from . import run
    args = run.options([*rest, '--graph', '--session'], chunked=ours.chunked_prefill)      # first: it may refuse the model, and then batch_plans may not even load
    ours.experts_in_ram = ()
    if run.ON_NN:
        from .nets import pool_room
        if ours.kv_pool == 'auto':
            ours.kv_pool = None
        pool_room(ours.kv_pool or ours.minimum, ours.kv_slots, args.images)
    else:
        if ours.kv_pool is not None:
            ours.kv_pool = run.v41_pool(args, ours.kv_slots, ours.kv_pool, ours.minimum)
        fix_slots(ours)
        ours.experts_in_ram = run.check_room(args)
    return args


def check(argv):
    """End as main() does if it cannot run so. This can be asked before any card is taken."""
    ours, _, rest = _options(argv)
    with redirect_stderr(io.StringIO()):
        engine_options(ours, rest)


def fix_slots(ours):
    """Tell kv_plan which KV slots this rank builds, before any graph exists: a pool of pages that the slots share
    (--kv-pool), or --batch slots of --slot-context positions (default: the context divided by --batch). Both ranks must
    say the same."""
    from .v41 import kv_plan
    try:
        if ours.kv_pool is not None:
            kv_plan.configure_paged(slots=ours.kv_slots, pool_tokens=ours.kv_pool)
            print(f'paged_kv=True kv_pool_tokens={kv_plan.KV_POOL_TOKENS} phys_pages={kv_plan.TOTAL_PHYS_PAGES} '
                  f'slots={kv_plan.SLOTS} max_seq_context={kv_plan.MAX_SEQ_CONTEXT}', file=sys.stderr, flush=True)
        elif ours.batch > 1 or ours.slot_context is not None:
            kv_plan.configure(ours.batch, ours.slot_context)
            print(f'kv_slots={kv_plan.SLOTS} slot_context={kv_plan.SLOT_CONTEXT} batch={ours.batch}',
                  file=sys.stderr, flush=True)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None


def _warm_batch(model, ours, chunked_prefill):
    """Reserve FIFO headroom before warming optional shapes on both ranks."""
    from .v41.batch_plans import DRAFTED
    cache = model.plans
    warm = ours.warmup == 'auto'
    warm_args = dict(max_batch=ours.batch, link=model.link, multi_dspark=ours.dspark_multi)
    if chunked_prefill is None:
        if warm:
            cache.warm_buckets(model, **warm_args)
        return
    if warm:
        cache.warm_buckets(model, **warm_args, buckets=((1, True), (DRAFTED, True)))
    chunked_prefill.prime()
    if warm:
        cache.warm_buckets(model, **warm_args)


@contextmanager
def prefill(model, ours):
    """The chunked prefill of a paged engine, None without --chunked-prefill. The usual steps are recorded with it."""
    chunked_prefill = None
    try:
        if ours.chunked_prefill:
            from .v41.prefill import Prefill
            chunked_prefill = Prefill(model)
        _warm_batch(model, ours, chunked_prefill)
        yield chunked_prefill
    finally:
        if chunked_prefill is not None:
            chunked_prefill.close()


def _chunks(model, ours):
    """What reads long prompts on nn/. The engine has recorded everything when it was made."""
    from .nn.engine import Chunks
    return nullcontext(Chunks(model) if model.chunk_rows else None)


def _offload(ours, link, on_nn):
    """GiB of host RAM for KV that leaves the cards. Two ranks must agree on it. With DeepSeek V4.1 they do without a word: the description of the machine says
    what each has beside its experts. On nn/ the experts of a model can have taken nearly all of it (Mistral 5 Flash): both take what the one with less can
    give. That, and what a single rank gets, depends on what a process has taken, and on what is free now."""
    from .placement import OWN, for_kv, host_free, host_taken
    if LAYOUT.ranks > 1 and not on_nn:
        free = min(MACHINE.ram-OWN-size for size in ours.experts_in_ram)/(1 << 30)
    else:
        free = min(host_free()/(1 << 30), MACHINE.ram/(1 << 30)-host_taken()['own'])
    own = struct.pack('<f', for_kv(ours.kv_offload_gb, ours.radix_snapshot_gb, free))
    room = min(struct.unpack('<f', said)[0] for said in (link.both(63, 1, own) if on_nn and LAYOUT.ranks > 1 else (own,)))
    if room < ours.kv_offload_gb:
        print(f'KV that leaves the cards gets {room:.1f} GiB of host RAM, not {ours.kv_offload_gb:g}: the rest is for experts', file=sys.stderr, flush=True)
    return room


def _serve(build, reading, on_nn, ours, engine, td):
    """Serve until the shutdown. Whatever holds the engine is a local of this call, so it is gone afterwards.
    reading: a context with what reads long prompts in chunks, or None. on_nn: the engine is that of nn/engine.py."""
    with build() as model:
        # From here on this rank waits for the other one before it exits, also after a failure in the warm-up.
        link = model.link
        td.link, td.model = link, model
        head = link.rank == LAYOUT.head_rank
        options = dict(lookahead=engine.lookahead, chunk=engine.chunk or 16, teardown=td)
        if on_nn:
            from .nn.driver import Driver as BatchDriver
        elif ours.batching:
            from .batch_driver import BatchDriver
        else:
            from .serve_engine import Driver
            if ours.warmup == 'auto' and not ours.toy and should_warm(model):
                model.warm_verifier()
            control = ControlSource(ours.control) if head and ours.control else None
            Driver(model, link, control=control, **options).serve_forever()
            return
        from .batch_driver import BatchControl
        with reading(model, ours) as chunked_prefill:
            options.update(chunked_prefill=chunked_prefill)
            if not ours.toy:
                options.update(dspark_multi=ours.dspark_multi, kv_offload_gb=_offload(ours, link, on_nn),
                               kv_offload_min_tokens=ours.kv_offload_min_tokens)
                if head or on_nn:
                    from . import host_sampler
                    host_sampler.library()          # a library for another model must not wait for the first sampled request
            BatchDriver(model, link, control=BatchControl(ours.control if head else None), max_batch=ours.batch, radix_cache=ours.radix_cache,
                        radix_snapshot_gb=ours.radix_snapshot_gb, **options).serve_forever()


def main(argv=None, *, process=True):
    """``process=False`` (in-process tests): no signal handlers, stdout/stderr replacement or orphan watch."""
    ours, engine, rest = _options(sys.argv[1:] if argv is None else argv)
    if engine.rank is None:
        raise SystemExit('serve_worker needs --rank')
    rank = engine.rank
    if process:
        _protect_output(rank)

    def emit(kind, **fields):
        print(event_line(kind, rank=rank, **fields), file=sys.stderr, flush=True)

    td = Teardown(rank=rank, emit=emit)
    if process:
        td.install_signals()
        orphan_watch(2.0)
    failure = None
    try:
        if ours.toy:
            build, reading, on_nn = partial(_toy, ours, rank, td), _toy_prefill, False
        else:
            from . import run
            args, on_nn = engine_options(ours, rest), run.ON_NN
            if on_nn:
                build = partial(run.engine, args, teardown=td, slots=ours.kv_slots, pool_tokens=ours.kv_pool, minimum=ours.minimum)
                reading = _chunks
            else:
                from .v41.batch_plans import BatchPlanCache
                build = partial(run.engine, args, plans=BatchPlanCache if ours.batching else None, teardown=td)
                reading = prefill
        _serve(build, reading, on_nn, ours, engine, td)
    except BaseException as exc:                  # noqa: BLE001 - reported, then the exit code says it
        failure = exc
        if isinstance(exc, Exception):
            traceback.print_exception(exc, limit=-12)       # the last calls. The frames go with drop_tracebacks()
        print(f'serve_worker: {describe(exc)}', file=sys.stderr, flush=True)
    error = None if failure is None else describe(failure)[:2000]     # one line for the frontend
    code = _exit_code(failure)
    drop_tracebacks(failure)                      # its frames hold the engine, the device and the link
    source = getattr(td.link, 'source', None)
    td.release_engine()
    td.finish(failure is None, error)
    outcome = td.wait_release(source, ours.release_timeout)
    print(f'serve_worker: rank {rank} exit after release={outcome}', file=sys.stderr, flush=True)
    return code


@contextmanager
def _toy(ours, rank, td):
    """run.engine() for an offline rank: a plain Link over stdin/stdout, and a HELLO round trip in place of the Metal
    barrier before the (no-op) mesh close."""
    from .link import HELLO, Link
    link = Link.stdio(rank)
    eos = not ours.toy_no_eos
    if ours.batching:
        from .v41.toy_slots import ToyMultiExecutor
        pool = None if ours.kv_pool is None else parse_kv_pool(ours.kv_pool)
        model = ToyMultiExecutor.create(link, step_delay=ours.toy_delay, eos=eos, pool_tokens=pool, slots=ours.kv_slots)
    else:
        from .v41.toy import ToyExecutor
        model = ToyExecutor.create(link, ngram_ahead=ours.toy_pf, step_delay=ours.toy_delay, eos=eos)
    done = False
    try:
        yield model
        done = True
    finally:
        td.phase = 'teardown'
        try:
            if done:
                td.fabric_ok = True
                td.mark('barrier')
                token = b'toy-barrier'.ljust(32, b'.')
                link.send(HELLO, TOY_BARRIER, 1, token)
                if bytes(link.recv(HELLO, TOY_BARRIER, 1, 32)) != token:
                    raise RuntimeError('toy barrier mismatch')
        finally:
            td.mark('close-mesh')
            model.close()
            td.mesh_closed = True
            td.mark('mesh-closed')


def _toy_prefill(model, ours):
    from .v41.toy_slots import ToyPrefill
    return nullcontext(ToyPrefill(model) if ours.chunked_prefill else None)


if __name__ == '__main__':
    raise SystemExit(main())
