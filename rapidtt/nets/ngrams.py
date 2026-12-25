"""The n-grams of a text on the host: what a step gets from a table that is too large for the cards.

    ngrams = NGrams(folder, hash)           # the table that tools.convert --ngrams makes, and the spec.ngram.Hash of the model
    x = ngrams.rows(text, start, count)     # BF16 as uint16 [count, n-grams x width], for the tokens from `start` on
    ngrams.ahead(text, tokens)              # one of these tokens may come next: start to read what its row will need

The table has a file. What was read stays in the memory of the host as long as there is room for it, so it works with any amount.
What is not in memory comes from the disk, all rows of a step at the same time. With load=True all of it is read beside everything else,
from the first rows on, if the host has the room: in a new text most rows are new, and one from the disk takes as long as a hundred from
memory. That is behind the weights, so the start does not take longer.
"""
from concurrent.futures import ThreadPoolExecutor
from ctypes import byref, c_int, c_int64, c_void_p
import json
import mmap
import os
from pathlib import Path
from threading import Thread

import numpy as np

from ..nn.weights import check_versions
from ..ops import backend


def available():
    """Bytes of memory that the host can give without swapping: files that were read count as free."""
    with open('/proc/meminfo') as f:
        return 1024*next(int(line.split()[1]) for line in f if line.startswith('MemAvailable:'))


class NGrams:
    def __init__(self, folder, hash, image=None, load=False):
        """image: the token that the IDs beyond the vocabulary, the positions of images, count as. None: there are none."""
        folder, (layer,) = Path(folder), hash.factors
        about = json.loads((folder/'ngrams.json').read_text())
        check_versions(folder/'ngrams.json', about)
        factors, primes, offsets = hash.factors[layer], hash.primes[layer], hash.offsets[layer]
        self.table_rows, self.width, self.pad = about['rows'], about['width'], hash.pad
        self.before, self.heads = len(factors)-1, len(primes)
        if offsets[-1]+primes[-1] > self.table_rows:
            raise ValueError(f'{folder}: a table of {self.table_rows} rows, the hash looks up {offsets[-1]+primes[-1]}')
        known = len(hash.tokens)
        self.hash = np.array([len(factors), self.heads//self.before, hash.pad, known, known-1 if image is None else image,
                              *factors, *primes, *offsets], np.uint64)
        self.file = os.open(folder/'ngrams.bin', os.O_RDONLY | os.O_CLOEXEC)
        os.posix_fadvise(self.file, 0, 0, os.POSIX_FADV_RANDOM)
        lib = backend()
        self._keys, self._read, self._ahead = lib.rapid_ngram_keys, lib.rapid_ngram_read, lib.rapid_ngram_ahead
        self._keys.argtypes = c_void_p, c_void_p, c_int64, c_int64, c_void_p
        self._read.argtypes, self._read.restype = (c_int, c_void_p, c_int64, c_int, c_void_p, c_int64, c_void_p), c_int64
        self._ahead.argtypes, self._ahead.restype = (c_int, c_int, c_void_p, c_int64), None
        self.from_disk = 0                  # rows of the table that were not in memory when they were wanted
        self.pool = ThreadPoolExecutor(1, thread_name_prefix='ngrams')
        self.pending = None                # at most one hint: older ones would arrive after their steps
        self.table = self.loading = None    # where all of it is in memory, and the thread that brings it there
        self.load, self.stop = load, c_int(0)

    def _load(self):
        """In a thread of its own."""
        size, load = os.fstat(self.file).st_size, backend().rapid_ngram_load
        if size < .8*available():
            self.map = np.frombuffer(mmap.mmap(self.file, size, prot=mmap.PROT_READ), np.uint8)
            load.argtypes = c_int, c_void_p, c_int64, c_void_p
            if not load(self.file, self.map.ctypes.data, size, byref(self.stop)):
                self.table = self.map.ctypes.data

    def close(self):
        self.stop.value = 1
        if self.loading:
            self.loading.join()
        self.pool.shutdown()
        os.close(self.file)

    def ids(self, text, start, count):
        """The rows of the table [count, n-grams]."""
        first = start-self.before
        tokens = text[max(first, 0):start+count]
        if first < 0:
            tokens = [self.pad]*-first+list(tokens)
        tokens, keys = np.array(tokens, np.int64), np.empty((count, self.heads), np.uint64)
        if len(tokens) != self.before+count:
            raise ValueError(f'the text ends before {start+count}')
        self._keys(self.hash.ctypes.data, tokens.ctypes.data, 1, count, keys.ctypes.data)
        return keys

    def rows(self, text, start, count, out=None):
        """text: all tokens of the sequence, at least up to start+count. out: where the rows go, uint16 [count, n-grams x width]."""
        keys = self.ids(text, start, count)
        if out is None:
            out = np.empty((count, self.heads*self.width), np.uint16)
        elif out.dtype != np.uint16 or out.shape != (count, self.heads*self.width) or not out.flags.c_contiguous:
            raise ValueError(f'the rows do not fit in {out.dtype} {out.shape}')
        self._fill(keys, out)
        return out

    def rows_of(self, runs):
        """The rows of [(text, start, count)] as of rows(), one behind the other. One read for all of them: what is not in memory comes from the disk at the
        same time. For eight people with a row each that takes half as long as eight reads."""
        keys = np.concatenate([self.ids(*run) for run in runs])
        out = np.empty((len(keys), self.heads*self.width), np.uint16)
        self._fill(keys, out)
        return out

    def _fill(self, keys, out):
        if self.load:
            self.load, self.loading = False, Thread(target=self._load, name='ngrams load')
            self.loading.start()
        missed = self._read(self.file, self.table, self.table_rows, self.width, keys.ctypes.data, keys.size, out.ctypes.data)
        if missed < 0:
            raise OSError(-missed, 'cannot read the table of the n-grams')
        self.from_disk += missed

    def ahead(self, text, tokens):
        """Does not wait for the disk."""
        self.ahead_of((text, token) for token in tokens)

    def ahead_of(self, following):
        """One (text, next token) per sequence, while the cards draft the tokens after that. Only hints: rows_of still reads the exact rows."""
        if self.table or self.pending and not self.pending.done():
            return
        pad = [self.pad]*self.before
        windows = np.array([[*(pad+list(text[-self.before:]))[-self.before:], token] for text, token in following], np.int64)
        keys = np.empty((len(windows), self.heads), np.uint64)
        self._keys(self.hash.ctypes.data, windows.ctypes.data, self.before+1, len(windows), keys.ctypes.data)
        self.pending = self.pool.submit(lambda: self._ahead(self.file, self.width, keys.ctypes.data, keys.size))
