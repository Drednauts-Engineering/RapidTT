#!/usr/bin/env python3
"""Parallel CPU unittest runner across all local CPU cores with LPT scheduling.

Usage:
  tools/py tools/fast_cpu_test.py -j 6
  tools/py tools/fast_cpu_test.py --only test_link test_nn_driver --verbose
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import layout
import native

# Seconds of the longest modules (six at a time). They start first, so that all cores finish together.
HEAVY_HINTS = {
    'tests.test_v41_trits': 184,
    'tests.test_v41_expert_products': 101,
    'tests.test_v41_step_draft_work': 78,
    'tests.test_v41_expert_products_cases': 69,
    'tests.test_v41_vocab_head': 68,
    'tests.test_v41_step_transfers': 67,
    'tests.test_v41_draft_tree': 66,
    'tests.test_v41_step_homes': 65,
    'tests.test_v41_reference_weights': 51,
    'tests.test_v41_parallel': 49,
    'tests.test_v41_step_draft_rank': 39,
}

KNOWN_FLAKY = {'tests.test_srv_parity'}


# What the tests are for: the engine of these four cards. Many of them count what it does there.
WHOLE = dict(model='deepseek-v4.1-flash-1214', precision='standard')


def as_it_comes(root: Path) -> Path:
    """This tree, or a copy of it with the description that the tests are for, if config/active.json names another model, or the machine of somebody else."""
    config = root/'config'
    active = json.loads((config/'active.json').read_text())
    machine = json.loads((config/f'machines/{active["machine"]}.json').read_text())
    if (len(machine['hosts']), machine['cards']) == (2, 2) and active == dict(WHOLE, machine=active['machine']):
        return root
    copy = layout.copy('2x2', root/'build/layout/tests', machine='example-2x2', **WHOLE)
    print(f'config/active.json names {", ".join(active.values())}. The tests are for another description, and run in {copy}', flush=True)
    return copy


def discover_modules(root: Path, only: list[str], exclude: list[str]) -> list[str]:
    tdir = root / 'tests'
    if not tdir.is_dir():
        raise SystemExit(f'no tests/ directory under {root}')
    mods = []
    for p in sorted(tdir.glob('test_*.py')):
        mod = f'tests.{p.stem}'
        if only and not any(o == mod or o == p.stem or o in mod for o in only):
            continue
        if exclude and any(e == mod or e == p.stem or e in mod for e in exclude):
            continue
        mods.append(mod)
    mods.sort(key=lambda m: (-HEAVY_HINTS.get(m, 0), -((tdir / f'{m.split(".")[1]}.py').stat().st_size), m))
    return mods


def scratch() -> str:
    """Where the tests write files and start programs of their own: in memory, but not where a container forbids programs or gives it only 64 MB."""
    try:
        there = os.statvfs('/dev/shm')
    except OSError:
        return tempfile.gettempdir()
    roomy = there.f_bavail*there.f_frsize >= 4 << 30
    return '/dev/shm' if roomy and not there.f_flag & os.ST_NOEXEC else tempfile.gettempdir()


def run_one(root: Path, mod: str, python: str, runner: Path | None, base_env: dict[str, str],
            tmp_root: Path, retry_flaky: bool):
    t0 = time.monotonic()
    attempts = 2 if (retry_flaky and mod in KNOWN_FLAKY) else 1
    last = None
    mod_tmp = tmp_root / mod.replace('.', '_')
    mod_tmp.mkdir(parents=True, exist_ok=True)
    env = base_env.copy()
    env['TMPDIR'] = str(mod_tmp)
    cmd = ([python, '-B', str(runner), mod] if runner else [python, '-B', '-m', 'unittest', mod])
    for attempt in range(1, attempts + 1):
        p = subprocess.run(
            cmd,
            cwd=str(root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        last = p
        if p.returncode == 0:
            break
    elapsed = time.monotonic() - t0
    out = (last.stderr or '') + '\n' + (last.stdout or '')
    m_ran = re.findall(r'^Ran (\d+) tests? in ', out, re.M)
    m_skip = re.findall(r'skipped=(\d+)', out)
    ran = int(m_ran[-1]) if m_ran else 0
    skipped = int(m_skip[-1]) if m_skip else 0
    return {
        'mod': mod,
        'rc': last.returncode,
        'ran': ran,
        'skipped': skipped,
        'elapsed': elapsed,
        'attempts': attempt,
        'output': out if last.returncode != 0 else '',
    }


def main():
    repo_root = Path(__file__).resolve().parents[1]
    if not os.environ.get('FAST_CPU_TEST_IGNORE_PAUSE'):
        for pause_flag in (repo_root / 'build/.fast_cpu_test.paused', Path('/tmp/rapidtt-fast-cpu-test.paused')):
            if pause_flag.exists():
                msg = pause_flag.read_text(encoding='utf8').strip() or 'fast_cpu_test.py is temporarily paused (HDD I/O hold)'
                print(f'PAUSED: {msg}', file=sys.stderr, flush=True)
                sys.exit(75)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('.'), help='project or snapshot root containing tests/')
    ap.add_argument('--here', action='store_true', help='with the description that config/active.json names, whatever it is (default: with the one that the tests are for)')
    ap.add_argument('--runner', type=Path, default=None, help='optional test runner script')
    ap.add_argument('-j', '--jobs', type=int, default=os.cpu_count() or 4, help='parallel worker count')
    ap.add_argument('--only', nargs='*', default=[], help='module name or substring filters')
    ap.add_argument('--exclude', nargs='*', default=[], help='module name or substring exclusions')
    ap.add_argument('--retry-flaky', action='store_true', help='retry known flaky tests.test_srv_parity once')
    ap.add_argument('--python', default=shutil.which('python3') or sys.executable)
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    root = args.root.resolve()
    runner = args.runner.resolve() if args.runner else None

    if root == repo_root and not args.here:
        root = as_it_comes(root)

    mods = discover_modules(root, args.only, args.exclude)
    if not mods:
        raise SystemExit('no matching test modules')
    print(f'{len(mods)} modules, {args.jobs} at a time. Only those that fail are named', flush=True)

    # Where whoever starts this ignores SIGTERM, the tests' processes inherit that, and nothing ends those that they end with it: a multiprocessing.Pool
    # that is left early waits for ever for a worker that waits for work (test_convert_whole, on a busy machine).
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    env = os.environ.copy()
    env.pop('RAPIDTT_TTNN', None)
    env.pop('RAPIDTT_WEIGHTS', None)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['PYTHONPATH'] = f'{root}{os.pathsep}{repo_root}' if root != repo_root else str(root)
    env['RAPIDTT_LIB'] = str(native.library(root))
    env.setdefault('OPENBLAS_NUM_THREADS', '1')
    env.setdefault('OMP_NUM_THREADS', '1')

    t_start = time.monotonic()
    results = []
    failures = []
    with tempfile.TemporaryDirectory(prefix='fast_cpu_test_', dir=os.environ.get('FAST_CPU_TEST_TMP') or scratch()) as tmp_dir:
        tmp_root = Path(tmp_dir)
        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            futs = {pool.submit(run_one, root, m, args.python, runner, env, tmp_root, args.retry_flaky): m for m in mods}
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                if r['rc'] != 0:
                    failures.append(r)
                    print(f"FAIL {r['mod']} ({r['elapsed']:.1f}s, rc={r['rc']})", flush=True)
                elif args.verbose or r['attempts'] > 1:
                    note = f" [retried x{r['attempts']}]" if r['attempts'] > 1 else ''
                    print(f"OK   {r['mod']} ({r['ran']} tests, {r['skipped']} skipped, {r['elapsed']:.1f}s){note}", flush=True)

    wall = time.monotonic() - t_start
    total_ran = sum(r['ran'] for r in results)
    total_skip = sum(r['skipped'] for r in results)
    cpu_sum = sum(r['elapsed'] for r in results)

    print(f"\n=== fast_cpu_test summary ({root.name}, -j {args.jobs}) ===")
    print(f"Modules: {len(results)} | Tests: {total_ran} | Skipped: {total_skip} | Failed modules: {len(failures)}")
    print(f"Wall: {wall:.1f}s | Sum of module times: {cpu_sum:.1f}s | Parallel speedup: {cpu_sum / max(wall, 0.01):.2f}x")
    print("Slowest 10 modules:")
    for r in sorted(results, key=lambda x: -x['elapsed'])[:10]:
        print(f"  {r['elapsed']:6.1f}s  {r['mod']} ({r['ran']} tests, {r['skipped']} skipped)")

    if failures:
        print("\n=== FAILURES ===", file=sys.stderr)
        for r in failures:
            print(f"\n--- {r['mod']} (rc={r['rc']}) ---\n{r['output']}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
