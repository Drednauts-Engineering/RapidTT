"""Where the kernels are, and what tells their versions apart."""
from functools import lru_cache
import hashlib
from pathlib import Path
import re

KERNELS = Path(__file__).with_name('kernels')
INCLUDE = re.compile(rb'^\s*#\s*include\s*"([^"/]+)"', re.M)


@lru_cache(maxsize=None)
def version(name):
    """Of a kernel and the files beside it that it includes. It goes into the defines: TT-Metal compiles a kernel again if its path or its
    defines are new. Other files do not count, or a change to one kernel would cost the compilation of all, 3 minutes of the cards."""
    digest, todo, seen = hashlib.sha256(), [name], set()
    while todo:
        path = KERNELS/todo.pop(0)
        if path not in seen and path.exists():              # the others are those of TT-Metal
            seen.add(path)
            text = path.read_bytes()
            digest.update(text)
            todo += [n.decode() for n in INCLUDE.findall(text)]
    return '0x'+digest.hexdigest()[:8]
