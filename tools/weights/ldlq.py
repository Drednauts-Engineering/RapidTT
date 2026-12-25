"""Rounding to BFP2 and BFP4 with error feedback (LDLQ: GPTQ with 16 neighbours that share an exponent).

A matrix W multiplies inputs whose second moment is H = E[x x^T]. Its columns are rounded from left to right. The error of
each is taken out again through the later ones, so that (W-Q) H (W-Q)^T becomes small and not W-Q. For that they need the
upper factor U with U^T U = H^-1.
"""
from contextlib import contextmanager
from ctypes import CDLL, byref, c_int, c_int64, c_void_p
from functools import cache
import sys
from threading import Lock

import numpy as np

from rapidtt.ops import backend

GROUP, BLOCK, WIDE = 16, 128, 1024      # columns with one exponent, of one call of the kernel, of one trailing update


@cache
def _blas(name):
    """A function of the BLAS and LAPACK that NumPy uses, which must be OpenBLAS. The wheels of NumPy rename its functions: those
    of 1.26 add 64_, and those of 2 also put scipy_ in front."""
    library = CDLL(np.linalg._umath_linalg.__file__)            # finds what this module of NumPy is linked with
    for known in (name+'64_', f'scipy_{name}64_', name):
        if hasattr(library, known):
            return getattr(library, known)
    raise RuntimeError(f'NumPy {np.__version__} of this Python is not linked with OpenBLAS: there is no {name}')


@contextmanager
def threads(n):
    """So many threads for the products of NumPy. The last bits of a product depend on their number, on the kind of CPU, and
    on who built OpenBLAS: a set of weights comes out the same, byte for byte, only with all three as they were."""
    before = _blas('openblas_get_num_threads')()
    _blas('openblas_set_num_threads')(n)
    try:
        yield
    finally:
        _blas('openblas_set_num_threads')(before)


_in_use = Lock()


@contextmanager
def alone():
    """Around everything that uses BLAS in a process where other threads work too. If two threads call the OpenBLAS of NumPy
    1.26 at the same time, and it has several threads for each call, they disturb each other: some rows of a product, or a
    part of a factor, come out wrong without any error."""
    if not _in_use.acquire(blocking=False):
        raise RuntimeError('two threads want to use BLAS at the same time')
    try:
        yield
    finally:
        _in_use.release()


# The inverse of the lower Cholesky factor of a matrix. All three are right, and differ in the last bits. A set of weights
# can be made again, byte for byte, only with the one that made it.
def by_halves(a):
    def inverse(a):
        n = len(a)
        if n <= 256:
            return np.linalg.inv(a)
        h = n//2
        top, bottom = inverse(a[:h, :h]), inverse(a[h:, h:])
        out = np.zeros_like(a)
        out[:h, :h], out[h:, h:] = top, bottom
        out[h:, :h] = -(bottom @ (a[h:, :h] @ top))
        return out
    return inverse(np.linalg.cholesky(a))


def by_lu(a):
    return np.linalg.inv(np.linalg.cholesky(a))


def by_lapack(a):
    """All of it in FP32. NumPy would go through FP64."""
    a = np.array(a, np.float32, order='F')
    n, info = c_int64(len(a)), c_int64()        # a LAPACK with integers of 32 bits uses the lower halves
    for solve, how in (('spotrf_', (b'L',)), ('strtri_', (b'L', b'N'))):
        _blas(solve)(*how, byref(n), c_void_p(a.ctypes.data), byref(n), byref(info))
        if info.value:
            raise np.linalg.LinAlgError(f'not positive definite: {info.value}')
    return np.tril(a)


# The mean of a diagonal, for the damping: in FP64, in FP32 by pairs, and in FP32 from the first to the last. The same is
# true of these as of the inverses.
def mean(d):
    return d.mean(dtype=np.float64, keepdims=True)


def paired_mean(d):
    return d.mean(keepdims=True)


def running_mean(d):
    return np.add.accumulate(d)[-1:]/len(d)


def factor(h, damp, inverse, mean=mean):
    """The upper U in FP32 with U^T U = (h + damp*mean(diag h)*I)^-1, from the upper triangle of h, in the precision of h."""
    a = np.array(h)
    d = np.diagonal(a).copy()
    d[d <= 0] = 1
    np.fill_diagonal(a, d+(damp*mean(d)).astype(a.dtype))
    # Reversed in both directions, U becomes the inverse of a lower Cholesky factor.
    u = np.ascontiguousarray(inverse(a[::-1, ::-1])[::-1, ::-1], np.float32)
    if not np.isfinite(u).all():
        raise np.linalg.LinAlgError('the factor is not finite')
    return u


def card_factor(name, h, damp, inverse):
    """With very few rows, the card's rounding of X.T @ X can leave a negative eigenvalue even after damping."""
    value = damp
    while True:
        try:
            u = factor(h, value, inverse)
            break
        except np.linalg.LinAlgError:
            if value >= .8 or not np.isfinite(h).all():
                raise
            value = max(.1, 2*value)
    if value != damp:
        print(f'{name}: increased damping from {damp:.0%} to {value:.0%}', file=sys.stderr, flush=True)
    return u


@cache
def _kernel(up=False):
    fn = backend().rapid_ldlq_up if up else backend().rapid_ldlq
    fn.argtypes = (c_void_p, c_int64, c_void_p, c_int64, c_void_p, c_int64, c_void_p, c_int64, c_int,
                   c_void_p, c_int64, c_void_p, c_int64)
    return fn


def step(w, p, u, bits, q, e, *, up=False):
    """Round up to 128 columns of w-p (p may be None) into q, and put their errors, divided by the diagonal of u, into e.
    u: its block on these columns. up: only try the exponents e, e+1 (Mistral 5)."""
    n, k = w.shape
    for a, shape in ((w, (n, k)), (q, (n, k)), (e, (n, k)), (u, (k, k)), *(() if p is None else ((p, (n, k)),))):
        if a.dtype != np.float32 or a.shape != shape or a.strides[1] != 4:
            raise ValueError('LDLQ needs FP32 rows')
    at = lambda a: (None, 0) if a is None else (a.ctypes.data, a.strides[0]//4)
    if bits.dtype != np.uint8 or bits.shape != (n,) or not bits.flags.c_contiguous or \
            _kernel(up)(*at(w), *at(p), *at(u), bits.ctypes.data, n, k, *at(q), *at(e)):
        raise ValueError('LDLQ rounds rows of 2 or 4 bits, 16 to 128 columns at a time')


def quantize(w, u, bits):
    """w [n, k] rounded, on the CPU. bits: 2 or 4."""
    w = np.array(w, np.float32, order='C')
    n, k = w.shape
    bits = np.full(n, bits, np.uint8)
    out, e, buf = np.empty_like(w), np.zeros((n, BLOCK), np.float32), np.empty((n, WIDE), np.float32)

    def feed_back(first, last, start, stop):
        np.matmul(e[:, first%BLOCK:(last-1)%BLOCK+1], u[first:last, start:stop], out=buf[:, :stop-start])
        w[:, start:stop] -= buf[:, :stop-start]
    for first in range(0, k, BLOCK):
        last = min(first+BLOCK, k)
        for i in range(first, last, GROUP):
            j = i+GROUP
            step(w[:, i:j], None, u[i:j, i:j], bits, out[:, i:j], e[:, i-first:j-first])
            if j < last:
                feed_back(i, j, j, last)
        for i in range(last, k, WIDE):
            feed_back(first, last, i, min(i+WIDE, k))
    return out
