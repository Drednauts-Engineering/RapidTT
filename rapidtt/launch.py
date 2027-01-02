"""How the server of the engine is started: a tree on every host, two ranks and the frontend. bin/rapidtt (cli.py) does it.

A tree is put on every host as STAGE says, the two ranks and the frontend are started as below. Only the standard library is used here, and nothing of the
engine: whoever starts it reads no description of a model.
"""
from contextlib import contextmanager
import json
import os
import re
import shlex
import signal


SSH = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
        '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=15', '--']


def to(host, ssh=None):
    """The argv in front of one line of sh that is to run on a host. A host that is plain "localhost", without user@, is this PC, and the line runs without SSH.
    As on another host it then begins at home, without what is set here, and in a session of its own: it gets no Ctrl-C of this terminal, goes on if the process
    that was started for it is ended, and sees the end of its input when that is closed."""
    if host.removeprefix('ssh://') != 'localhost':
        return [*(ssh or SSH), host]
    kept = [f'{name}={os.environ[name]}' for name in ('HOME', 'PATH', 'USER', 'LOGNAME', 'LANG') if name in os.environ]
    return ['env', '-C', os.environ['HOME'], '-i', *kept, 'setsid', '-f', '-w', 'sh', '-c']


# The memory that a process of TT-Metal shares with its card has a name with the number of the process: tt_h2d_1234_*. Whoever is killed leaves it, up to 64 GB.
SWEEP = r'''
sweep() {
    for left in "$1"/tt_h2d* "$1"/tt_d2h*; do
        pid=${left##*/}
        pid=${pid#tt_*_}
        pid=${pid%%_*}
        case $pid in ''|*[!0-9]*) ;; *) [ -e "/proc/$pid" ] || rm -f -- "$left" 2>/dev/null || : ;; esac
    done
}
'''
# Its arguments are the numbers of the cards. To open them is not enough: after a hang they can open, and stop at the first program.
CHECK = '''import sys, numpy, ttnn
n = len(sys.argv)-1
mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, n))
try:
    assert len(mesh.get_device_ids()) == n
    a = numpy.arange(n*4096, dtype="f").reshape(n, 1, 64, 64)
    x = ttnn.Tensor(a, ttnn.float32, mesh, ttnn.TILE_LAYOUT, mesh_mapper=ttnn.shard_tensor_to_mesh_mapper(mesh, 0))
    x = ttnn.to_layout(ttnn.add(x, x), ttnn.ROW_MAJOR_LAYOUT).cpu().host_buffer()
    for i in range(n):
        got = numpy.asarray(x.get_shard(ttnn.MeshCoordinate(0, i)).__array__()).view("f")
        assert (got.reshape(64, 64) == 2*a[i, 0]).all()
finally:
    ttnn.close_mesh_device(mesh)'''
# What TT-Metal runs when it gives up waiting for the cards: where they stand goes to the log before anybody resets them (docs/measure.md). The standard
# output of a rank leads to the other one.
STUCK = 'TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE=RAPIDTT_MEASURE=probe timeout 60 {}/python -W ignore -B -m tools.measure.stuck </dev/null >&2'

# Puts the tree of a run on a host, `job`: the files of the archive, which are verified, beside links to the runtime. With jit_cache the path `job` stays the
# same from run to run, and TT-Metal finds its compiled kernels there again (it checks each against what is in its sources). The kernels of a path have the
# same name whatever is in them, so what runs at the same time on a host has a path and a cache of its own, by the first of its cards. What a failed run left
# at its path stays for a day beside it. Runtime and weights are shared, and not copied.
STAGE = '''set -eu
umask 077
job=$1; runtime=$2; digest=$3; jit_cache=${4:-}
if test -n "$jit_cache" && test -e "$job"; then
  rm -rf "$job/lib"
  mv "$job" "${job}.stale.$$"
fi
find "${job%/*}" -maxdepth 1 -name 'rapidtt-run-*.stale.*' -mmin +1440 -exec rm -rf -- {} + || :  # others come and go there
mkdir -m 700 "$job"
cd "$job"
tar xf -
echo "$digest  candidate.sha256" | sha256sum --quiet -c -
sha256sum --quiet -c candidate.sha256
for f in py packages; do test -d "$runtime/$f"; ln -s "$runtime/$f" "$f"; done
cp -L "$runtime/python" "$runtime/env.sh" .
mkdir lib
cp -L "$runtime"/lib/* lib/
cp librapidtt.so lib/
if test -n "$jit_cache"; then
  mkdir -p -m 700 "$jit_cache/tt-metal-cache" "$job/.cache"
  ln -s "$jit_cache/tt-metal-cache" "$job/.cache/tt-metal-cache"
  ln -s "$jit_cache/tt-metal-cache" "$job/cache"
fi
sha256sum python env.sh lib/librapid*.so candidate.sha256
'''


HANGS = (       # TTNN can report an unrecoverable hang and still exit like a Python error.
    b'TIMEOUT: device timeout, potential hang detected, the device is unrecoverable',
    b'Timeout waiting for ARC',
    b'waiting for physical cores to finish',
    b'Timeout waiting for Ethernet core',
    b'Could not find connected mesh chip chan ids',             # a link is down
    b'Fabric Router Sync: Timeout',                             # it is up, but its ends were not reset together
)


# ---- the server ------------------------------------------------------------------------------------------------------
# The engine of production. An --option takes the place of the flag with its name. --slot-context=S gives every slot
# S positions of its own: that layout has no page pool, and so none of the flags that need one.
SERVE_POOL = ('--kv-pool=auto', '--chunked-prefill', '--radix-cache', '--radix-snapshot-gb=4',
              '--kv-offload-gb=16', '--kv-offload-min-tokens=512')
SERVE_ENGINE = ('--dspark', '--batch=8', '--dspark-multi', '--warmup=auto')
SERVE_ENGINE_OPTION = re.compile(
    r'--(?:batch|slot-context|kv-slots|kv-offload-min-tokens)=\d+'
    r'|--kv-pool=\d+(?:\.\d+)?[kKmM]?|--(?:kv-offload|radix-snapshot)-gb=\d+(?:\.\d+)?'
    r'|--(?:no-)?(?:dspark-multi|radix-cache|chunked-prefill)|--no-images|--warmup=(?:auto|off)')
SERVE_START_TIMEOUT = 3600
SERVE_STOP_TIMEOUT = 300
SERVE_FRONTEND = r"""
import argparse, asyncio, json, os, signal, sys
signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGTERM])
spec = json.load(open(sys.argv[1]))
from rapidtt.server import build_app, run_app
from rapidtt.server_args import add_server_args
p = argparse.ArgumentParser()
add_server_args(p)
args = p.parse_args(spec['server_args'])
direct = bool(spec.get('direct'))
transport = None
if direct:
    from rapidtt.direct_backend import DirectBackend
    backend = DirectBackend(spec['worker_args'], log_path=spec['trace'],
                            startup_timeout=spec['startup_timeout'], close_timeout=spec['stop_timeout'],
                            max_batch=args.max_batch)
else:
    from rapidtt.pair_transport import PairBackend, PairTransport
    transport = PairTransport(spec['commands'], control_command=spec['control'], log_path=spec['trace'],
                              startup_timeout=spec['startup_timeout'])
    if args.max_batch > 1:
        from rapidtt.batch_backend import BatchPairBackend
        backend = BatchPairBackend(transport, max_batch=args.max_batch, close_timeout=spec['stop_timeout'])
    else:
        backend = PairBackend(transport, close_timeout=spec['stop_timeout'])
result = {}
async def main():
    server = asyncio.create_task(run_app(app, args, exit_on_failure=True))
    await asyncio.sleep(0)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, [signal.SIGTERM])
    await server
try:
    app = build_app(args, backend, info=spec['info'])
    if signal.SIGTERM in signal.sigpending():
        raise SystemExit('stopped before the ranks started')
    asyncio.run(main())
except BaseException as exc:
    result['error'] = repr(exc)[:500]
finally:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if direct:
        try:
            codes = backend.close_sync()
        except BaseException as exc:
            codes = None
            result['close_error'] = repr(exc)[:500]
        result.update(ranks_started=backend.started_worker, exit_codes=codes, teardown=backend.teardown,
                      dead=backend.dead, healthy=bool(getattr(backend, 'healthy', False)))
    else:
        try:
            codes = transport.close(timeout=spec['stop_timeout']) if transport.procs else []
        except BaseException as exc:
            codes = None
            result['close_error'] = repr(exc)[:500]
        result.update(ranks_started=bool(transport.procs), exit_codes=codes, teardown=transport.teardown,
                      dead=transport.dead, healthy=bool(getattr(backend, 'healthy', False)))
    with open(spec['result'] + '.tmp', 'w') as f:
        json.dump(result, f, default=str)
    os.replace(spec['result'] + '.tmp', spec['result'])
    if direct and backend.teardown.get('released'):
        import threading
        code = 0 if result.get('exit_codes') == [0] else 1
        t = threading.Timer(10.0, os._exit, args=(code,))
        t.daemon = True
        t.start()
        sys.stdout.flush()
        sys.stderr.flush()
        sys.exit(code)
"""
def serve_layout(options, server=()):
    """(batch, slot context, engine flags) from the engine options that are given."""
    given = {f.split('=')[0].replace('--no-', '--'): f for f in options}
    pool = () if '--slot-context' in given else SERVE_POOL
    flags = {**{f.split('=')[0]: f for f in (*SERVE_ENGINE, *pool)}, **given}
    batch, slot = (int(flags[k].split('=')[1]) if k in flags else None for k in ('--batch', '--slot-context'))
    # The workers need the requested length before deciding where the experts go.
    flags.update({'--max-model-len': opt for opt in server if opt.startswith('--max-model-len=')})
    return batch, slot, list(flags.values())


def serve_worker_argv(path, rank, layout, ranks=2):
    """rapidtt.serve_worker as in production, up to the options of the run."""
    # NumPy asks for huge pages by default, and a 48 MiB gather can then wait for 24 compactions.
    argv = ['env', STUCK.format(path), 'NUMPY_MADVISE_HUGEPAGE=0', path+'/python', '-B', '-u', '-m', 'rapidtt.serve_worker',
            *layout[2], '--rank', str(rank)]
    if rank == ranks-1:
        argv += ['--control', path+'/control.fifo']
    return argv


def serve_control_argv(front, path):
    """The stop FIFO of the last rank, on its host. front: what to(host) gave."""
    fifo = shlex.quote(path+'/control.fifo')
    return [*front, f'test -p {fifo} && exec cat > {fifo}']


def serve_frontend_args(address, log, layout, options):
    batch, slot, _ = layout
    out = [*address, '--log-file', log]
    if batch > 1 and not any(o.startswith('--max-batch=') for o in options):
        out += ['--max-batch', str(batch)]
    if slot and not any(o.startswith('--max-model-len=') for o in options):
        out += ['--max-model-len', str(slot)]
    return out + list(options)


@contextmanager
def stop_signals(stop, signals=(signal.SIGINT, signal.SIGTERM)):
    """These signals ask the server to stop. A second one interrupts nothing of what follows: the teardown, the card check."""
    old = {s: signal.signal(s, lambda *_: stop.set()) for s in signals}
    try:
        yield
    finally:
        for s, handler in old.items():
            signal.signal(s, handler)


def pdeathsig():
    # The frontend and the client die with this process (the frontend's own children carry PDEATHSIG too).
    import ctypes
    try:
        ctypes.CDLL('libc.so.6', use_errno=True).prctl(1, signal.SIGTERM)
    except OSError:
        pass


def serve_get(url, timeout=5):
    """(status, body), or (None, what went wrong)."""
    import urllib.error
    import urllib.request
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read(1 << 16).decode('utf-8', 'replace')
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(4096).decode('utf-8', 'replace')
    except (OSError, ValueError) as exc:
        return None, repr(exc)


def serve_address(host):
    """An address at which this host reaches a server that listens on these."""
    first = host.split(',')[0].strip()
    return {'0.0.0.0': '127.0.0.1', '::': '::1'}.get(first, first)


def serve_ready(url, job):
    """((status, body) of /health, whether that is the server that was started here and it is ready)"""
    health = serve_get(url+'/health')
    try:
        return health, health[0] == 200 and json.loads(serve_get(url+'/version')[1])['job'] == job
    except (KeyError, TypeError, ValueError):
        return health, False                # another server has the port


# ---- is the model one for these kernels, and has the machine room for it? ------------------------------------------
MODEL_ASK = '''import sys
what, *flags = sys.argv[1:]
if what == 'serve':
    from rapidtt.serve_worker import check
    check(flags)
else:
    from rapidtt import run
    args = run.options(['--graph', '--rank', '0', *flags], chunked=what == 'chunked')
    run.ON_NN or run.check_room(args)'''


def without_chunks(ask, options, say):
    """ask(chunked, options) raises ValueError if the machine has no room for that. A server that lacks it only for the prefill in chunks starts without it:
    options gets --no-chunked-prefill then."""
    chunks = '--chunked-prefill' in serve_layout(options)[2]
    try:
        ask(chunks, options)
    except ValueError as e:
        if not chunks or '--chunked-prefill' in options or 'KV for ' in str(e):
            raise
        try:
            ask(False, [*options, '--no-chunked-prefill'])    # does it run without?
        except ValueError:
            raise e from None
        options.append('--no-chunked-prefill')
        say(f'long prompts are read in steps and not in chunks, and there are no images: {e}')
