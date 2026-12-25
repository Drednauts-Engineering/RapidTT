"""The official release: safetensors in a directory of this machine, or the same asked for through the standard streams.

A host may lack the release, and the recordings. There the program asks for them on stdout, one
line of JSON {"ask": [what, name, ...]} for each, and reads the answer from stdin. All other lines tell something. serve()
is the other end.
"""
import json
import os
from pathlib import Path
import struct
import sys
from threading import Lock

import numpy as np

RESERVE = 20 << 30              # bytes that stay free on a host
STORAGE = {'F32': '<f4', 'BF16': '<u2', 'I8': 'u1', 'F8_E4M3': 'u1', 'F8_E8M0': 'u1'}


class Release:
    def __init__(self, root):
        self.root, self.heads = Path(root), {}
        self.files = json.loads((self.root/'model.safetensors.index.json').read_text())['weight_map']

    def tensor(self, name, first=0, last=None):
        """The stored values of a tensor, or of some rows."""
        path = self.root/self.files[name]
        if path not in self.heads:
            with path.open('rb') as f:
                size, = struct.unpack('<Q', f.read(8))
                self.heads[path] = 8+size, json.loads(f.read(size))
        start, head = self.heads[path]
        dtype, shape = np.dtype(STORAGE[head[name]['dtype']]), head[name]['shape']
        shape = (min(shape[0], shape[0] if last is None else last)-first, *shape[1:])
        row = int(np.prod(shape[1:]))
        return np.fromfile(path, dtype, shape[0]*row, offset=start+head[name]['data_offsets'][0]+first*row*dtype.itemsize
                           ).reshape(shape)

    def file(self, name):
        return np.memmap(self.root/name, np.uint8, 'r')

    def recorded(self, name):
        raise FileNotFoundError(f'{name} is not on this machine')

    def tell(self, **record):
        print(json.dumps(record), flush=True)


class Channel:
    def __init__(self):
        # What else is printed here, by TT-NN for example, must not get between the requests.
        self.inp, self.out, self.lock = sys.stdin.buffer, os.fdopen(os.dup(1), 'wb'), Lock()
        os.dup2(2, 1)

    def tell(self, **record):
        self.out.write(json.dumps(record).encode()+b'\n')
        self.out.flush()

    def _ask(self, *request):
        with self.lock:
            self.tell(ask=request)
            head = json.loads(self.inp.readline() or '{"error": "the channel was closed"}')
            if 'error' in head:
                raise OSError(head['error'])
            data = np.empty(head['bytes'], np.uint8)
            view = memoryview(data)
            while view:
                n = self.inp.readinto(view)
                if not n:
                    raise EOFError('the channel ended within an answer')
                view = view[n:]
        return data.view(head['dtype']).reshape(head['shape'])

    def tensor(self, name, first=0, last=None):
        return self._ask('tensor', name, first, last)

    def file(self, name):
        return self._ask('file', name)

    def recorded(self, name):
        """A file below the weights of the other host."""
        return self._ask('recorded', name)


def serve(release, inp, out, recorded, record):
    """Answer the requests of one program until it ends. recorded(name): context manager, size and stream of a file below the
    weights of the other host. record(...) gets every line that is no request."""
    def answer(dtype, shape, size):
        out.write(json.dumps(dict(dtype=dtype, shape=shape, bytes=size)).encode()+b'\n')

    for line in inp:
        told = json.loads(line)
        if 'ask' not in told:
            record(told)
            continue
        what, name, *rows = told['ask']
        try:
            if what == 'recorded':
                with recorded(name) as (size, f):
                    answer('|u1', [size], size)
                    while size:
                        block = f.read(min(size, 1 << 24))
                        if not block:
                            raise EOFError(f'{name} ended early')
                        out.write(block)
                        size -= len(block)
            else:
                a = dict(tensor=release.tensor, file=release.file)[what](name, *rows)
                answer(a.dtype.str, a.shape, a.nbytes)
                out.write(memoryview(np.ascontiguousarray(a)).cast('B'))
        except (OSError, KeyError, ValueError) as exc:
            out.write(json.dumps(dict(error=f'{type(exc).__name__}: {exc}')).encode()+b'\n')
        out.flush()


def save(contents, config):
    """Write what the programs found out about converted sets into the manifests in config/, which the engine checks.
    contents: [(name of the manifest, its entries)]. Returns the names of those that changed."""
    def merge(old, new):
        for key, value in new.items():
            if isinstance(value, dict):
                merge(old.setdefault(key, {}), value)
            else:
                old[key] = value

    changed = []
    for name in dict.fromkeys(name for name, _ in contents):
        path = config/name
        before = json.loads(path.read_text()) if path.is_file() else {}
        after = json.loads(json.dumps(before))
        for other, content in contents:
            if other == name:
                merge(after, content)
        if after != before:
            path.write_text(json.dumps(after, indent=1)+'\n')
            changed.append(name)
    return changed
