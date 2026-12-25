"""Measures what a test asks for, on the cards of this computer:

    bin/rapidtt python -m tools.measure --cards 1 --test tests.test_x.Speed.test_matrix             # docs/measure.md

It runs the test once for each pass, and shows what all of them have found, in build/measure/NAME/.
  time      the time of every program, with TT-NN as in production
  counters  the times of the processors of all cores, and the counters of the hardware. Needs a TT-Metal with the device profiler
  lines     the bytes that every program moves, and the lines of C++ where the processors spend their time. Needs tt-exalens
--passes left is another question, and by itself: which kernels end before all that they have asked of the NoC is done (left.py).
"""
import argparse
import importlib.util
import os
from pathlib import Path
import shutil
import sys

from . import runs

ROOT = Path(__file__).resolve().parents[2]


def main(argv=None):
    if importlib.util.find_spec('ttnn') is None:                    # not the Python of a runtime: a computer that sends its tests to others
        if (Path(__file__).parent/'queued.py').is_file():
            from . import queued
            return queued.main()
        raise SystemExit('tools.measure needs the Python of the runtime: bin/rapidtt python -m tools.measure …')
    p = argparse.ArgumentParser(prog='python -m tools.measure', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--test', required=True, nargs='+', help='as for python -m tests.on_cards')
    p.add_argument('--cards', type=int, default=1, help='of this computer (default: 1)')
    p.add_argument('--passes', help='default: time, and counters and lines where what they need is there')
    p.add_argument('--name', default='measure', help='of the directory in build/measure/ (default: %(default)s)')
    a = p.parse_args(argv)
    folder = runs.tools()
    found = ['counters']*bool(runs.profiler(folder))+['lines']*bool(runs.exalens(folder))
    passes = (a.passes or ','.join(['time', *found])).split(',')
    if passes != ['left'] and (set(passes)-{'time', 'counters', 'lines'} or passes[0] != 'time'):
        p.error('--passes: time first, then counters or lines. Or left')
    # The tree of these tools before whatever the Python of the runtime has on its path.
    os.environ['PYTHONPATH'] = runs.path(ROOT, os.environ.get('PYTHONPATH'))
    out = ROOT/'build/measure'/a.name
    shutil.rmtree(out/'tttools', ignore_errors=True)                # of the run before: a report must not mix them
    (out/'report.md').unlink(missing_ok=True)
    sys.stdout.flush()
    code = runs.run(passes, ['-B', '-m', 'tests.on_cards', *a.test, '--cards', str(a.cards)], out/'work', out/'tttools/r0', folder)
    if (out/'tttools/r0/left.md').is_file():
        print((out/'tttools/r0/left.md').read_text())
    if (out/'tttools/r0/report.md').is_file():
        (out/'tttools/r0/report.md').replace(out/'report.md')
    print(f'build/measure/{a.name}/: report.md, and what each pass has found as JSON in tttools/r0/', file=sys.stderr)
    return code


if __name__ == '__main__':
    sys.exit(main())
