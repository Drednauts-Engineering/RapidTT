"""Record every program a run sends to its cards, in order: what a refactor of this package must not change.

``--record-programs`` (run.py) wraps ``ttnn.generic_op``. When the mesh closes, or at exit, a receipt goes to stderr.
A receipt is JSON, deflated, in base64 and in numbered lines:

  kinds     programs without their arguments: kernels (file, digest of the text, defines, compile-time arguments,
            config, cores), circular buffers, semaphores
  args      runtime arguments of one kernel: [common, words], a word being a number or [i] for columns[i]
  columns   words that vary: one number per core, in the order of the kernel's core ranges (x outside, y inside)
  tensors   [address, shape, type]
  programs  [card, kind, [args of each kernel], [tensors]], or [-1, reason] for one that could not be read
  sent      the sequence, as steps from one index of programs to the next

Every send is read in full. One descriptor is sent many times, and ``desc.kernels[i].runtime_args[x][y]`` is a
reference into it, so the same object can hold another program at its next send: a cache by identity would miss that.
Nothing of the binding is kept, so the recorder never holds a buffer, a program or the mesh.
"""
import atexit
import base64
import hashlib
import json
import re
import sys
import time
import zlib
from array import array
from contextlib import suppress
from itertools import zip_longest
from operator import itemgetter
from pathlib import Path

FORMAT = 2
WIDTH = 3000            # payload per line: a line below PIPE_BUF (4096 bytes) reaches the log in one piece
INCLUDE = re.compile(rb'^\s*#\s*include\s*"([^"]+)"', re.M)


class Table(dict):
    """Distinct values, numbered in order of appearance."""
    def __missing__(self, value):
        self[value] = n = len(self)
        return n


class Words(dict):
    """{n: function that reads a bound vector of n words}. itemgetter takes a fifth of the time of tuple(vector). It
    gets word 0 twice, because for a single index it would return a bare number."""
    def __missing__(self, n):
        self[n] = read = itemgetter(0, *range(n)) if n else tuple
        return read


_words, _fields = Words(), {}


def _config(config):
    kind = type(config)
    if kind not in _fields:
        _fields[kind] = [a for a in dir(config) if a[0] != '_']
    values = [getattr(config, a) for a in _fields[kind]]
    return kind.__name__, *[tuple(v) if hasattr(v, '__len__') else v for v in values]


def _definition(desc, kernels):
    """A program without its runtime arguments, as nested tuples of plain values."""
    return (
        tuple([(k.kernel_source, tuple(k.defines), tuple(k.compile_time_args), tuple(k.named_compile_time_args),
                _config(k.config), str(k.core_ranges)) for k in kernels]),
        tuple([(c.total_size, str(c.core_ranges), c.address_offset, c.buffer_address(),
                tuple([(f.buffer_index, f.data_format_as_uint8, f.page_size,
                        (t := f.tile) and (t.height, t.width, t.transpose)) for f in c.format_descriptors]))
               for c in desc.cbs]),
        tuple([(s.id, s.initial_value, str(s.core_type), str(s.core_ranges)) for s in desc.semaphores]))


def _vectors(kernel):
    """The kernel's common runtime arguments, then those of each core (None: it has none), as bound vectors."""
    view, out = kernel.runtime_args, [kernel.common_runtime_args]
    left = len(view)                            # cores with arguments; asking for a missing one costs 2 us
    if left:
        for r in kernel.core_ranges.ranges():
            ys = range(r.start.y, r.end.y+1)
            for x in range(r.start.x, r.end.x+1):
                column = view[x]
                for y in ys:
                    try:
                        out.append(column[y])
                        left -= 1
                    except IndexError:
                        out.append(None)
        if left:                                # for cores without this kernel: no effect, but not left out silently
            out.append((left,))
    return out


class Recorder:
    def __init__(self, rank=None):
        self.rank = rank
        self.kinds, self.args, self.columns, self.tensors, self.programs = [Table() for _ in range(5)]
        self.definitions, self.hashes, self.sources = {}, {}, {}        # what was read before -> its number or digest
        self.sent = array('I')
        self.start, self.cost, self.unread, self.printed = time.time(), 0., 0, 0

    def add(self, io, desc):
        t = time.perf_counter()
        try:
            n = self.programs[self.read(io, desc)]
        except Exception as exc:                # must not reach the engine; diff never calls such a run identical
            n = self.programs[-1, f'{type(exc).__name__}: {exc}'[:200]]
            self.unread += 1
        self.sent.append(n)
        self.cost += time.perf_counter()-t

    def read(self, io, desc):
        kernels = desc.kernels
        definition = _definition(desc, kernels)
        kind = self.definitions.get(definition)
        if kind is None:
            kind = self.definitions[definition] = self.kinds[self.describe(definition, kernels)]
        args, last = [], None
        for k in kernels:
            vectors = _vectors(k)
            if vectors != last:                 # reader and writer mostly share theirs, and comparing is nearly free
                last = vectors
                words = tuple([None if v is None else _words[len(v)](v) for v in vectors])
                key = hash(words)               # 64 bits, and one changed word always changes it; words are too big
                n = self.hashes.get(key)
                if n is None:
                    n = self.hashes[key] = self.encode(words)
            args.append(n)
        tensors = tuple([self.tensors[t.buffer_address(), str(t.shape), str(t.dtype)] for t in io])
        return io[0].device().get_device_ids()[0], kind, tuple(args), tensors

    def encode(self, words):
        common, *cores = [() if w is None else w[1:] for w in words]
        return self.args[common, tuple([c[0] if c.count(c[0]) == len(c) else (self.columns[c],)
                                        for c in zip_longest(*cores)])]

    def describe(self, definition, kernels):
        """A definition as the receipt has it: names for positions, a digest of the text for its path."""
        parts, cbs, semaphores = definition
        kind = dict(
            kernels=[dict(file=Path(path).name, source=self.source(path, k.compiler_include_paths), args=args,
                          defines=dict(reversed(defines)),          # TT-Metal keeps the first of two with one name
                          named_args=dict(named), config=dict(zip(_fields[type(k.config)], config[1:]), type=config[0]),
                          cores=cores) for (path, defines, args, named, config, cores), k in zip(parts, kernels)],
            cbs=[dict(size=size, cores=cores, offset=offset, buffer=buffer,
                      formats=[dict(zip(('index', 'format', 'page', 'tile'), f)) for f in formats])
                 for size, cores, offset, buffer, formats in cbs],
            semaphores=[dict(zip(('id', 'value', 'type', 'cores'), s)) for s in semaphores])
        return json.dumps(kind, sort_keys=True, default=str)

    def source(self, path, folders):
        """Digest of a kernel and of all our files that it includes, however deep."""
        if path not in self.sources:
            digest, seen, todo = hashlib.sha256(), set(), [Path(path)]
            for p in todo:
                if p in seen or not p.is_file():
                    continue
                seen.add(p)
                text = p.read_bytes()
                digest.update(hashlib.sha256(text).digest())
                for name in INCLUDE.findall(text):
                    found = [q for f in (p.parent, *folders) if (q := Path(f)/name.decode()).is_file()]
                    todo += found[:1]           # none: a header of TT-Metal, which comes with the runtime
            self.sources[path] = digest.hexdigest()[:16] if seen else '?'
        return self.sources[path]

    def dump(self):
        """Print what was sent so far. Each line names rank and receipt, so the lines of two ranks may be mixed."""
        if len(self.sent) == self.printed:
            return
        self.printed = len(self.sent)
        try:
            body = json.dumps(dict(
                format=FORMAT, rank=self.rank, argv=sys.argv, seconds=round(time.time()-self.start, 1),
                cost=round(self.cost, 2), unread=self.unread, kinds=[json.loads(k) for k in self.kinds],
                args=list(self.args), columns=list(self.columns), tensors=list(self.tensors),
                programs=list(self.programs), sent=[b-a for a, b in zip([0, *self.sent], self.sent)]),
                separators=(',', ':')).encode()
            digest = hashlib.sha256(body).hexdigest()
            data = base64.b64encode(zlib.compress(body)).decode()
            parts = [data[i:i+WIDTH] for i in range(0, len(data), WIDTH)]
            for i, part in enumerate(parts, 1):
                sys.stderr.write(f'RAPIDTT_PROGRAMS rank={self.rank} {i}/{len(parts)} {digest[:16]} {part}\n')
            sys.stderr.write(f'RAPIDTT_PROGRAMS rank={self.rank} end lines={len(parts)} programs={len(self.sent)} '
                             f'kinds={len(self.kinds)} unread={self.unread} cost_s={self.cost:.1f} sha256={digest}\n')
            sys.stderr.flush()
        except Exception as exc:                # a lost receipt must not cost a clean close
            with suppress(Exception):
                sys.stderr.write(f'RAPIDTT_PROGRAMS rank={self.rank} lost: {type(exc).__name__}: {exc}\n')


def install(tt, rank=None):
    """Record from now on. Call it before the first graph is built: graphs keep the function they were given."""
    recorder, send, close = Recorder(rank), tt.generic_op, tt.close_mesh_device

    def generic_op(io, desc, *args, **kwargs):
        recorder.add(io, desc)
        return send(io, desc, *args, **kwargs)

    def close_mesh_device(*args, **kwargs):
        recorder.dump()
        return close(*args, **kwargs)

    tt.generic_op, tt.close_mesh_device = generic_op, close_mesh_device
    atexit.register(recorder.dump)              # for a run that ends without closing the mesh
    return recorder
