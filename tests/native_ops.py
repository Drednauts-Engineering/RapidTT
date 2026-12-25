"""Operations of librapidtt that only tests still use: what a host once computed beside the cards is now a second opinion
on what the kernels compute."""
from ctypes import c_int, c_void_p
from functools import lru_cache

import numpy as np

from rapidtt.ops import backend


@lru_cache(maxsize=1)
def _native():
    lib = backend()
    lib.rapid_combine.argtypes = (c_int, c_int, c_void_p, c_void_p, c_void_p, c_void_p)
    lib.rapid_residual.argtypes = (c_int, c_void_p, c_void_p, c_void_p, c_void_p)
    lib.rapid_hyper.argtypes = (c_int, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p)
    return lib


def residual(h, comb, post, y):
    n = len(h)
    if (h.shape != (n,4,5120) or comb.shape != (n,4,4) or post.shape != (n,4)
            or y.shape != (n,5120) or not h.flags.writeable):
        raise ValueError('invalid residual geometry')
    data = [np.ascontiguousarray(a, np.float32) for a in (h, comb, post, y)]
    if _native().rapid_residual(n, *(a.ctypes.data for a in data)):
        raise FloatingPointError('nonfinite residual')
    return data[0]


def combine(src, lengths, half=False):
    src = np.ascontiguousarray(src, np.float32)
    lengths = np.ascontiguousarray(lengths, np.uint8)
    if lengths.ndim != 1 or not len(lengths) or src.shape != (len(src),5120):
        raise ValueError('invalid EP reduction')
    out = (np.empty((np.count_nonzero(lengths),5120), np.float16) if half
           else np.empty((len(lengths),5120), np.float32))
    ptr = out.ctypes.data
    status = _native().rapid_combine(len(lengths),len(src),lengths.ctypes.data,
                                     src.ctypes.data,None if half else ptr,ptr if half else None)
    if status == -2:
        raise FloatingPointError('FP16 output overflow')
    if status != len(out):
        raise ValueError('invalid reduction counts')
    return memoryview(out.ravel()).cast('B') if half else out


def hyper(h, logits, scale, base):
    n = len(h)
    h, logits, scale, base = [np.ascontiguousarray(a, np.float32) for a in (h, logits, scale, base)]
    if h.shape != (n,4,5120) or logits.shape != (n,24) or scale.size != 3 or base.size != 24:
        raise ValueError('invalid hyper-connection geometry')
    result = np.empty_like(logits)
    if _native().rapid_hyper(n, *(a.ctypes.data for a in (h, logits, scale, base, result))):
        raise ValueError('invalid hyper-connection batch')
    return result[:, :4], result[:, 4:8], result[:, 8:].reshape(n,4,4)
