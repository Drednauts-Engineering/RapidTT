"""Operations of librapidtt.so on NumPy arrays. Tokens are FP32, weights FP32 or BF16."""
from ctypes import CDLL, c_int, c_int64, c_size_t, c_void_p
from functools import lru_cache
import math
import os

import numpy as np


@lru_cache(maxsize=1)
def backend():
    """librapidtt.so (native/). RAPIDTT_LIB names it; tools/native.py builds it."""
    path = os.environ.get('RAPIDTT_LIB')
    if not path:
        raise OSError('RAPIDTT_LIB must name librapidtt.so of this tree: RAPIDTT_LIB=$(tools/py tools/native.py)')
    lib = CDLL(path)
    lib.rapid_activation.argtypes = (c_void_p, c_int, c_int, c_int, c_int, c_void_p)
    lib.rapid_tile_rows.argtypes = (c_void_p, c_int, c_int, c_size_t, c_void_p)
    lib.rapid_rows.argtypes = (c_int, c_void_p, c_size_t, c_int, c_int, c_void_p, c_int, c_void_p)
    lib.rapid_stream_weights.argtypes = (c_void_p, c_size_t, c_int, c_int, c_void_p, c_size_t, c_void_p)
    lib.rapid_rotate.argtypes = (c_int, c_void_p, c_void_p, c_void_p)
    lib.rapid_rotate_batch.argtypes = (c_int, c_size_t, c_void_p, c_void_p, c_void_p)
    lib.rapid_index.argtypes = (c_void_p, c_int, c_int, c_void_p, c_void_p, c_void_p)
    lib.rapid_gather.argtypes = (c_void_p, c_int, c_int, c_void_p, c_int, c_int, c_int, c_void_p)
    lib.rapid_tb1920.argtypes = (c_void_p, c_int64, c_void_p)
    return lib


def _page_address(page):
    if page.dtype != np.float16 or page.shape != (256, 640) or not page.flags.c_contiguous:
        raise ValueError('invalid pages')
    return page.ctypes.data


class PageTable:
    """Own the pages and their native addresses together, including forked tails."""
    def __init__(self):
        self._pages = []
        self._addresses = np.empty(4096, np.uintp)

    def __len__(self):
        return len(self._pages)

    def __getitem__(self, i):
        return self._pages[i]

    def __setitem__(self, i, page):
        if isinstance(i, slice):
            raise TypeError('replace one page at a time')
        ptr = _page_address(page)
        self._pages[i] = page
        self._addresses[:len(self)][i] = ptr

    def append(self, page):
        if len(self) == len(self._addresses):
            raise ValueError('KV page limit exceeded')
        self._addresses[len(self)] = _page_address(page)
        self._pages.append(page)

    def __delitem__(self, tail):
        if not isinstance(tail, slice) or tail.stop is not None or tail.step is not None:
            raise TypeError('can only truncate a page table')
        del self._pages[tail]

    def copy(self):
        other = PageTable()
        other._pages = self._pages.copy()
        other._addresses[:len(self)] = self._addresses[:len(self)]
        return other


def page_pointers(pages, count):
    if not 0 < count <= 1048576 or len(pages) != (count+255)//256:
        raise ValueError('invalid pages')
    if isinstance(pages, PageTable):
        return pages._addresses[:len(pages)]
    return np.array([_page_address(p) for p in pages], np.uintp)


def gather(pages, count, ids, first, width):
    ids = np.ascontiguousarray(ids, dtype=np.int64)
    if ids.ndim != 1 or not 0 < ids.size <= 1048576 or not 0 < width <= 640:
        raise ValueError("invalid gather")
    pointers = page_pointers(pages, count)
    out = np.empty((len(ids), width), np.float32)
    result = backend().rapid_gather(pointers.ctypes.data, len(pages), count, ids.ctypes.data,
                                    len(ids), first, width, out.ctypes.data)
    if result:
        raise IndexError("invalid KV selection")
    return out


def index_scores(pages, count, q, weights):
    q = np.ascontiguousarray(q.T, dtype=np.float32)
    weights = np.ascontiguousarray(weights, dtype=np.float32)
    if q.shape != (128, 32) or weights.shape != (32,):
        raise ValueError("invalid index scan")
    pointers = page_pointers(pages, count)
    out = np.empty(count, np.float32)
    status = backend().rapid_index(pointers.ctypes.data, len(pages), count, q.ctypes.data,
                                   weights.ctypes.data, out.ctypes.data)
    if status:
        raise ValueError("invalid page count")
    return out


def rows(kind, packed, shape, x=None):
    n, k = math.prod(shape[:-1]), shape[-1]
    data = np.frombuffer(packed, dtype=np.uint8)
    if x is None:
        result = np.empty(shape, np.float32)
        ptr, batch = None, 1
    else:
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.shape[-1] != k:
            raise ValueError(f"input {x.shape} does not match weight {shape}")
        ptr, batch = x.ctypes.data, x.size // k
        result = np.empty((*x.shape[:-1], n), np.float32)
    status = backend().rapid_rows(kind, data.ctypes.data, data.size, n, k, ptr, batch, result.ctypes.data)
    if status:
        raise ValueError(f"invalid row operation {kind=} {shape=} {status=}")
    return result


def weight(store, name, index=None):
    """A tensor of the store in FP32, or one entry of its first axis."""
    t = store.tensors[name]
    return rows(t.kind, store.read(name, index), t.shape if index is None else t.shape[1:])
