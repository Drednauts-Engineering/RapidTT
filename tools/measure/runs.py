"""Runs a test once for each pass, on this computer, and puts together what they have found. What a pass needs beside the runtime, and where it
comes from, is in docs/measure.md:
  time      nothing: the TT-NN of the runtime, as in production
  counters  a TT-Metal built with the device profiler, in TOOLS/site, laid out like the wheel of ttnn
  lines     tt-exalens, in TOOLS/exalens
  left      nothing: TT-NN of the runtime, with frames around the kernels that count what each of them leaves under way on the NoC (left.py)
TOOLS is $RAPIDTT_MEASURE_TOOLS, or measure/ of the directory of bin/rapidtt (--home, ~/.local/share/rapidtt).

    python3 -B -m tools.measure.runs --passes time,lines --work DIR --out DIR -- ARGUMENTS OF PYTHON

OUT gets the files of every pass, and the report of all of them is printed. WORK keeps the compiled kernels and what a pass builds."""
import argparse
import os
from pathlib import Path
import pwd
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
PASSES = 'time', 'counters', 'lines', 'left'
CACHE = 1500                        # MB of compiled kernels that stay for the next run


def loader():
    """The loader that has started this Python where the system has none for it (NixOS, tools/build-runtime), or ''."""
    exe = os.readlink('/proc/self/exe')
    return exe if Path(exe).name.startswith('ld-linux') else ''


def python():
    return [*loader().split(), sys.executable]


def tools():
    if folder := os.environ.get('RAPIDTT_MEASURE_TOOLS'):
        return Path(folder)
    if home := os.environ.get('RAPIDTT_HOME'):
        return Path(home)/'measure'
    runtime = Path(sys.prefix).resolve().parent                 # RUNTIME/py, and bin/rapidtt has HOME/runtime, whatever --home says
    if (runtime/'env.sh').is_file():
        return runtime.parent/'measure'
    return Path(pwd.getpwuid(os.getuid()).pw_dir)/'.local/share/rapidtt/measure'     # $HOME is the runtime where its env.sh has run


def profiler(folder):
    return folder/'site' if (folder/'site/ttnn/__init__.py').is_file() else None


def exalens(folder):
    return folder/'exalens' if (folder/'exalens/ttexalens').is_dir() else None


def cache(work, name):
    """Compiled kernels of a path of their own for every pass, and for every job that can run at the same time (their directories are named
    rapidtt-run-CARDS): TT-Metal finds a kernel by its name, and the profiler and the line numbers make another kernel of the same name."""
    job = str(work).partition('/rapidtt-run-')[2]
    folder = Path(f'/tmp/rapidtt-measure-{name}-{job}') if job else work/f'cache-{name}'
    if folder.is_dir() and sum(p.stat().st_size for p in folder.rglob('*') if p.is_file()) > CACHE << 20:
        shutil.rmtree(folder)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    return str(folder)


def path(*parts):
    return os.pathsep.join(str(p) for p in parts if p)


def environment(name, folder, work, out):
    env = dict(os.environ, RAPIDTT_MEASURE=name, RAPIDTT_TTTOOLS_OUT=str(out), RAPIDTT_TOOL_LOADER=loader(), RAPIDTT_TOOL_PYTHON=sys.executable)
    env.setdefault('RAPIDTT_TTNN', '1')                         # there are cards: the tests that ask for TT-NN run
    if name != 'time':
        env['TT_METAL_CACHE'] = env['TT_METAL_CACHE_DIR'] = cache(work, name)
    if name == 'counters':
        if not (site := profiler(folder)):
            raise SystemExit(f'tools.measure: the pass counters needs a TT-Metal with the device profiler in {folder/"site"} (docs/measure.md)')
        home, ttnn = work/'profiler/home', site/'ttnn'
        (home/'runtime').mkdir(parents=True, exist_ok=True)
        sfpi = Path(os.environ['TT_METAL_HOME'])/'runtime/sfpi'
        for link, to in ('tt_metal', ttnn/'tt_metal'), ('ttnn', ttnn/'ttnn'), ('runtime/hw', ttnn/'runtime/hw'), ('runtime/sfpi', sfpi.resolve()):
            (home/link).unlink(missing_ok=True)
            (home/link).symlink_to(to)
        env.update(TT_METAL_HOME=str(home), TT_METAL_RUNTIME_ROOT=str(home), TT_METAL_PROFILER_DIR=str(work/'profiler'),
                   TT_METAL_LOGS_PATH=str(work/'profiler/logs'), TT_METAL_DEVICE_PROFILER='1', TT_METAL_PROFILE_PERF_COUNTERS='47',
                   TT_METAL_PROFILER_MID_RUN_DUMP='1', TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY='1')
        (work/'profiler/logs').mkdir(parents=True, exist_ok=True)
        env['PYTHONPATH'] = path(site, env.get('PYTHONPATH'))                 # before the TT-NN of the runtime
    if name == 'lines':
        if not (found := exalens(folder)):
            raise SystemExit(f'tools.measure: the pass lines needs tt-exalens in {folder/"exalens"} (docs/measure.md)')
        env['TT_METAL_RISCV_DEBUG_INFO'] = '1'
        env['PYTHONPATH'] = path(env.get('PYTHONPATH'), found)
    if (found := exalens(folder)) and 'TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE' not in env:
        # Where the cards stand still TT-Metal runs this before anybody touches them, and the log says where (stuck.py).
        look = ['-W', 'ignore', '-B', '-m', 'tools.measure.stuck']
        env['TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE'] = ' '.join(['RAPIDTT_MEASURE=probe', f'PYTHONPATH={shlex.quote(path(env.get("PYTHONPATH"), found))}',
                                                                        'timeout 60', *map(shlex.quote, [*python(), *look]), '</dev/null >&2'])
    return env


def one(name, argv, folder, work, out):
    """The pass `name` of python ARGV. Returns its exit status."""
    print(f'tools.measure: {name}', file=sys.stderr, flush=True)
    env = environment(name, folder, work, out)
    # The streams and the files stay: in a job on two computers they lead to the other one, and hold the cards.
    run = lambda words, env=env, **more: subprocess.run([*python(), *words], env=env, close_fds=False, **more).returncode
    if name != 'left':
        return run(argv)
    root = str(work/'left/root')
    helper = dict(env, RAPIDTT_MEASURE='probe')

    def step(*words):
        if code := run(['-B', '-m', 'tools.measure.left', *words], helper, stdin=subprocess.DEVNULL, stdout=sys.stderr):
            raise SystemExit(code)
    step('make', root)
    changed = dict(TT_METAL_HOME=root, TT_METAL_RUNTIME_ROOT=root, RAPIDTT_NOTES=str(work/'left/notes'))
    env.update(changed)
    helper.update(changed)
    step('clear')
    code = run(argv)
    step('report', env['TT_METAL_CACHE'], str(out))
    return code


def run(passes, argv, work, out, folder=None):
    """Every pass of python ARGV, until one of them fails, and then the report. Returns the exit status."""
    folder, work, out = folder or tools(), Path(work).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    code = 0
    for name in passes:
        if name not in PASSES:
            raise SystemExit(f'tools.measure: there is no pass {name!r}')
        if code := one(name, argv, folder, work, out):
            break
    if code in (0, 1) and 'left' not in passes and list(out.glob('time-*.json')):
        if subprocess.run([*python(), '-B', '-m', 'tools.measure.report', str(out)], stdout=sys.stderr, close_fds=False).returncode:
            code = 1
    return code


def main():
    p = argparse.ArgumentParser(prog='python -m tools.measure.runs', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--passes', required=True)
    p.add_argument('--work', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('argv', nargs='+', help='of python')
    a = p.parse_args()
    return run(a.passes.split(','), a.argv, a.work, a.out)


if __name__ == '__main__':
    sys.exit(main())
