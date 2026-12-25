from contextlib import contextmanager
from multiprocessing import get_context, set_executable, TimeoutError
import os
from pathlib import Path
import signal
import sys


def _start(library, setup, args):
    if library:
        os.environ['RAPIDTT_LIB'] = library       # a local build, not necessarily the one of the runtime
    if setup:
        setup(*args)


@contextmanager
def pool(count, setup=None, *args):
    """With the runtime of tools/build-runtime the raw executable may not work without the wrapper's loader."""
    home = Path(sys.executable).parent.parent
    wrapper = home.parent/'python'
    if home.name == 'py' and (home.parent/'env.sh').is_file() and os.access(wrapper, os.X_OK):
        set_executable(str(wrapper))
    # exec resets handlers but preserves SIG_IGN. If inherited, Pool.terminate() can hang even before _start.
    ignored = signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
    if ignored:
        signal.signal(signal.SIGTERM, lambda *_: None)
    try:
        with get_context('spawn').Pool(count, _start, (os.environ.get('RAPIDTT_LIB'), setup, args)) as workers:
            yield workers
    finally:
        if ignored:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)


def wait(get, seconds, what):
    try:
        return get(seconds)
    except TimeoutError:
        raise RuntimeError(f'{what} has not ended after {seconds:g} s: a process is stuck or was killed (memory). '
                           'Run the same command again to resume') from None
