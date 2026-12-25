"""A copy of this tree for some of the cards of the machine:  cd "$(tools/py tools/layout.py 1x1)"

config/active.json names the layout of a process, HOSTSxCARDS, and everything in a tree is for that one: its tests and
tools/sim. The copy is build/layout/1x1. Every call brings it up to date. Edit this tree, not the copy.

Other choices of config/active.json can follow: 1x2 precision=compact
"""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PARTS = 'rapidtt', 'config', 'tests', 'tools', 'native', 'CMakeLists.txt', 'requirements.txt'     # tools/py reads the last one


def copy(layout, to=None, **chosen):
    """The directory of the copy. Files that did not change stay as they are: a program that runs there may still open them.
    chosen: other values for config/active.json."""
    to = Path(to or ROOT/'build/layout'/layout)
    files = {}
    for part in PARTS:
        for path in [ROOT/part] if (ROOT/part).is_file() else (ROOT/part).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts:
                files[path.relative_to(ROOT)] = path
    active = Path('config/active.json')
    chosen = json.loads((ROOT/active).read_text()) | chosen | {'layout': layout}
    changed = {active: json.dumps(chosen, indent=2).encode()+b'\n'}
    for part in PARTS:
        for path in (to/part).rglob('*') if (to/part).is_dir() else ():
            if path.is_file() and path.relative_to(to) not in files:
                path.unlink()
    for name, path in files.items():
        data, there = changed.get(name) or path.read_bytes(), to/name
        if not there.is_file() or there.read_bytes() != data:
            there.parent.mkdir(parents=True, exist_ok=True)
            new = there.with_name(there.name+f'.{os.getpid()}')
            new.write_bytes(data)
            new.chmod(path.stat().st_mode)
            new.replace(there)
    return to


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    print(copy(sys.argv[1], **dict(a.split('=') for a in sys.argv[2:])))
