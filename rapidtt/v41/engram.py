"""The n-gram rows of a step, for the card that projects them.

There are two caches of the table, one on the card and one in the memory of this host. native/engram.cpp knows what they have, and reads from the file what neither has. In every step:

    begin_step(histories)       which rows all of its microbatches need. From here on a thread reads what is nowhere yet, first for the first layer.
    stage(g, layers, first)     for the graph of a microbatch: the commands of its programs for these layers (output()), and the rows that the card lacks. Waits for no others.

A chunk of a prompt needs so many rows that it reads all of them (table_rows, chunk_engram.py).
"""
from array import array
from ctypes import CFUNCTYPE, POINTER, c_int, c_int32, c_int64, c_uint32, c_void_p
from functools import lru_cache
import os

import numpy as np

from ..images import FIRST
from ..ops import backend
from ..spec import HUB, LAYOUT, MODEL
from .weight_stream import HostPair


_HEADS, _WIDTH = MODEL.ngram.rows, MODEL.ngram.dim
_ORDER, _TABLES = MODEL.ngram.order, (MODEL.ngram.order-1, MODEL.ngram.heads)
_LAYERS = MODEL.ngram_layers
# Rows in the cache of the host: 128 MiB.
_HOST_ROWS = 262144
# 24 MiB, leaving room for both layers' gathers, uploads and bank padding.
_ROWS = 48 * 1024
_READ = CFUNCTYPE(c_int, c_int, POINTER(c_int64), POINTER(c_int32), c_int64, c_int64, c_void_p)


def _reader():
    """What the thread calls to read rows of the file: (file, keys, places, how many, rows of the file, a table of BF16 rows with these places)."""
    return _READ(('rapid_ngram_places', backend()))


@lru_cache(maxsize=1)
def _caches():
    lib, p, i = backend(), c_void_p, c_int
    for fn, result, *args in ((lib.rapid_engram_new, p, p, c_int64, c_int64, p, c_int32, c_int32, p, c_int64, _READ), (lib.rapid_engram_delete, None, p),
                              (lib.rapid_engram_step, i, p, i, p, i), (lib.rapid_engram_wait, i, p), (lib.rapid_engram_commands, i, p, i, i, i, c_uint32, c_uint32, p, p),
                              (lib.rapid_engram_rows, i, p, i, p, i, p), (lib.rapid_engram_counts, None, p, p)):
        fn.argtypes, fn.restype = args, result
    return lib


@lru_cache(maxsize=1)
def _table_reader():
    fn = backend().rapid_ngram_table
    fn.argtypes = (c_int, c_void_p, c_int64, c_int64, c_void_p, c_void_p)
    fn.restype = c_int64
    return fn


class _Codes:
    """engram_ids for many histories at once. Exact: every product of a compressed ID and a factor is below 2**64 (in the
    1214 table below 2**63), and XOR and modulo of non-negative integers are the same in uint64 as in Python ints."""
    def __init__(self, hash):
        self.hash, self.pad = hash, hash.pad
        if (max(hash.tokens)*max(map(max, hash.factors.values())) >= 1 << 64 or
                max(map(max, hash.offsets.values()))+max(map(max, hash.primes.values())) >= 1 << 63):
            raise ValueError('n-gram hash outside the exact uint64 range')
        self.remap = np.asarray(hash.tokens, np.uint64)
        self.layers = {l: (np.asarray(hash.factors[l], np.uint64), np.asarray(hash.primes[l], np.uint64).reshape(_TABLES),
                           np.asarray(hash.offsets[l], np.uint64).reshape(_TABLES)) for l in _LAYERS}

    def _tokens(self, histories):
        pad = self.pad
        return np.asarray([(h[-1] if len(h) > 0 else pad, h[-2] if len(h) > 1 else pad,
                            h[-3] if len(h) > 2 else pad, h[-4] if len(h) > 3 else pad) for h in histories],
                          np.int64)

    def _compressed(self, histories):
        """The compressed IDs of the last tokens, the last one first."""
        tokens = self._tokens(histories)
        try:
            return self.remap[tokens]
        except IndexError:                      # the ID of an image, beyond the table: a step of text pays nothing for them
            tokens[np.logical_or.accumulate(tokens >= FIRST, axis=1)] = self.pad       # no n-gram reaches over an image
            return self.remap[tokens]

    def __call__(self, layer, histories):
        """(len(histories), 24) uint64 rows, row j = engram_ids(hash, layer, histories[j])."""
        mul, sizes, offsets = self.layers[layer]
        code = np.bitwise_xor.accumulate(self._compressed(histories)*mul, axis=1)
        return (offsets + code[:, 1:, None] % sizes).reshape(len(histories), _HEADS)


def direct(store):
    """The file with the table, opened again for random reads that leave the page cache alone. Whoever asks closes it."""
    return os.open(f'/proc/self/fd/{store._fd()}', os.O_RDONLY | os.O_DIRECT)


def table_rows(fd, keys, rows, stop, out):
    """BF16 rows of the table (of so many rows) for all the keys of a chunk, in one native call that reads every row once. fd: open with
    O_DIRECT. stop: an int32 of NumPy that another thread may set. Returns how many rows were read, None: it was stopped."""
    status = _table_reader()(fd, keys.ctypes.data, keys.size, rows, stop.ctypes.data, out.ctypes.data)
    return None if status == -10003 else _checked(status)


def _checked(status):
    if status < 0:
        message = {-2: 'Engram row out of bounds', -3: 'short Engram read',
                   -10002: 'nonfinite Engram row', -10001: 'inexact BF16 Engram row',
                   -20001: 'the step needs more Engram rows than a cache has', -20002: 'the step did not begin with these rows'}.get(status)
        if message:
            raise ValueError(message)
        raise OSError(-status, 'official Engram read failed')
    return status


class Engram:
    def __init__(self, storage):
        self.storage, self.store = storage, storage.dev.store
        hash, lib = self.store.ngram, _caches()
        self.pad = (hash.pad,)*_ORDER
        tokens = np.asarray(hash.tokens, np.uint64)
        numbers = np.asarray([v for l in _LAYERS for part in (hash.factors, hash.primes, hash.offsets) for v in part[l]], np.uint64)
        self.table = np.empty((_HOST_ROWS, _WIDTH), np.uint16)
        self.table[::8, 0] = 0                  # map the pages now, not during a step
        self.read, self.file = _reader(), None
        self.caches = lib.rapid_engram_new(tokens.ctypes.data, len(tokens), hash.pad, numbers.ctypes.data, _ROWS, _HOST_ROWS, self.table.ctypes.data,
                                           self.store.engram['rows'], self.read)
        if not self.caches:
            raise ValueError('invalid Engram caches')
        self.hosts = {}

    def close(self):
        if self.caches:
            _caches().rapid_engram_delete(self.caches)
        if self.file is not None:
            os.close(self.file)
        self.caches = self.file = None
        self.hosts.clear()

    def output(self, g, layer):
        """The rows of a layer for each token of a graph, one behind the other: [batch, 24*256] BF16."""
        if (g.rank != LAYOUT.ngram_rank or g.card != HUB or g.pages is not self.storage.pages[HUB]
                or layer not in _LAYERS or not 1 <= g.batch <= 32):
            raise ValueError('invalid Engram graph')
        cache = g.buffer('engram.rows', _ROWS, _WIDTH, g.tt.bfloat16, g.pages)
        indices = g.temp(('engram.indices', layer), g.batch, 2*_HEADS)
        g.temp(('engram.upload', layer), g.batch*_HEADS, _WIDTH//2)             # a page for a row: 72 KiB with six tokens
        out = g.bf16(g.batch, _HEADS*_WIDTH)
        g.op('v41_engram_gather', [indices, cache, out], work=g.batch*_HEADS, scratch=64+2*_WIDTH)
        return out

    def begin_step(self, histories):
        if self.file is None:
            self.file = direct(self.store)
        tokens = array('q', [t for h in histories for t in (*h[:-_ORDER-1:-1], *self.pad[len(h):])])
        _checked(_caches().rapid_engram_step(self.caches, self.file, tokens.buffer_info()[0], len(histories)))

    def stage(self, g, layers=_LAYERS, first=0):
        """first: the row of the step with which the graph begins."""
        lib, cache, needed = _caches(), g.pages['engram.rows'].buffer_address(), []
        for layer in layers:
            i, (commands, rows, wanted), upload = _LAYERS.index(layer), self._host(g, layer), g.locals['engram.upload', layer]
            n = _checked(lib.rapid_engram_commands(self.caches, i, first, g.batch, cache, upload.buffer_address(), commands.next().ctypes.data, wanted.ctypes.data))
            commands.send(g.locals['engram.indices', layer])
            if n:
                needed.append((i, rows, wanted, n, upload))
        for i, rows, wanted, n, upload in needed:
            _checked(lib.rapid_engram_rows(self.caches, i, wanted.ctypes.data, n, rows.next().ctypes.data))
            rows.send(upload)

    def _host(self, g, layer):
        """Host memory for the commands and for the rows of a layer, and the places of these rows. All graphs of as many tokens have the same."""
        key = g.batch, layer
        if key not in self.hosts:
            n = g.batch*_HEADS
            self.hosts[key] = HostPair(g.tt, (g.batch, 2*_HEADS)), HostPair(g.tt, (n, _WIDTH//2)), np.empty(n, np.int32)
        return self.hosts[key]

    def prefetch(self, histories):
        """Brings the rows of tokens that come later into the memory of this host. Not beside a step."""
        self.begin_step(histories)
        _checked(_caches().rapid_engram_wait(self.caches))

    def warm(self, histories):
        """The same, for tokens that may come. If the file cannot be read, their step says so."""
        try:
            self.prefetch(histories)
        except (OSError, ValueError):
            pass

    def stats(self):
        counts = np.empty(7, np.int64)
        _caches().rapid_engram_counts(self.caches, counts.ctypes.data)
        hits, misses, coalesced, evictions, rows, found, read = counts.tolist()
        return dict(hits=hits, misses=misses, coalesced=coalesced, evictions=evictions, rows=rows, host_hits=found, host_misses=read,
                    row_bytes=misses*2*_WIDTH, index_bytes=(hits+misses+coalesced)*8)
