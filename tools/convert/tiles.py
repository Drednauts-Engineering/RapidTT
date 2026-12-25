"""pack() of rapidtt/nn/weights.py with all cores, and the MXFP4 of a release as it is (native/tiles.cpp)."""
from concurrent.futures import ThreadPoolExecutor
from ctypes import c_int, c_int64, c_void_p
from functools import cache
import os

import numpy as np

from rapidtt.nn.weights import BITS, TILE, TILE_BYTES
from rapidtt.nn import weights
from rapidtt.ops import backend

_BFP8 = np.concatenate([np.arange(128), -np.arange(128)]).astype('f')/64        # what a code is worth, in units of 2^exponent


def own_library():
    """For a command: it builds librapidtt.so of this tree itself, if nobody has named one. Who types it knows nothing of the library."""
    if not os.environ.get('RAPIDTT_LIB'):
        from tools import native                            # a run on the cards may have no such file, but it reads releases, too (tests/reference)
        os.environ['RAPIDTT_LIB'] = str(native.library())


def alone():
    """The library does not take more threads for what this one calls."""
    backend().omp_set_num_threads(1)


@cache
def workers():
    """Threads that each convert something, OMP_NUM_THREADS of them. NumPy and the library work without the lock of Python."""
    return ThreadPoolExecutor(int(os.environ.get('OMP_NUM_THREADS', os.cpu_count())), initializer=alone)


def pack(a, format):
    """a [rows, columns] in FP32, also the transpose of an array. The same bytes as weights.pack()."""
    if format not in ('bfp2', 'bfp4', 'bfp8') or a.dtype != np.float32 or a.shape[0] % TILE or a.shape[1] % TILE:
        return weights.pack(a, format)
    down, across = a.shape[0]//TILE, a.shape[1]//TILE
    row, column = (n//4 for n in a.strides)
    out = np.empty((down*across, TILE_BYTES[format]), np.uint8)
    f = backend().rapid_nn_pack
    f.argtypes = c_void_p, c_int64, c_int64, c_int64, c_int64, c_int, c_void_p
    if f(a.ctypes.data, down, across, row, column, BITS[format], out.ctypes.data):
        raise ValueError(f'cannot pack {a.shape} in {format}')
    return out


def unpack(tiles, format, shape):
    """weights.unpack() of whole tiles in BFP8, in a third of the time."""
    if format != 'bfp8' or shape[0] % TILE or shape[1] % TILE:
        return weights.unpack(tiles, format, shape)
    x = np.take(_BFP8, tiles[:, 64:]).reshape(-1, 64, 16)
    x *= np.ldexp(np.float32(1), tiles[:, :64].astype(np.int32)-127)[..., None]
    return x.reshape(shape[0]//TILE, shape[1]//TILE, 2, 2, 16, 16).transpose(0, 2, 4, 1, 3, 5).reshape(shape)


def mxfp4(codes, exponents):
    """Tiles in mxfp4 of a matrix [inputs, outputs]. codes: [outputs, inputs/2] bytes, the even input in the low bits. exponents: [outputs,
    inputs/32] bytes, as FP32 has them."""
    outputs, inputs = len(codes), 2*codes.shape[1]
    out = np.empty((outputs*inputs//TILE**2, TILE_BYTES['mxfp4']), np.uint8)
    codes, exponents = np.ascontiguousarray(codes), np.ascontiguousarray(exponents)
    f = backend().rapid_nn_mxfp4
    f.argtypes = c_void_p, c_void_p, c_int64, c_int64, c_void_p
    if exponents.shape != (outputs, inputs//TILE) or f(codes.ctypes.data, exponents.ctypes.data, outputs, inputs, out.ctypes.data):
        raise ValueError(f'these are not codes and exponents of {inputs} inputs and {outputs} outputs')
    return out


def slot_values(units, width, up='mxfp4'):
    """w1 [slots, 32 x width] and w2 [32 x width, slots] in FP32 of the units of an expert in mxfp4 (fewer_units() of rapidtt/nn/moe.py), whose width in tiles this is.
    up: the format of w1, if it is another one."""
    count, (columns, size) = len(units), (units.shape[1]//(2*width), units.shape[2])
    pages = units.reshape(count, -1, 8, 8*size)
    t = np.stack([np.roll(x, -u, 1) for u, x in enumerate(pages)]).reshape(count, -1, size)          # unit u begins in bank u
    first = t[:, :columns*width].reshape(count, width, columns, size).transpose(1, 0, 2, 3).reshape(-1, size)[:, :TILE_BYTES[up]]
    down = t[:, columns*width:].reshape(count, 8, columns, width//8, size).transpose(0, 2, 1, 3, 4).reshape(-1, size)
    slots = count*columns*TILE
    return weights.unpack(first, up, (TILE*width, slots)).T, weights.unpack(down, 'mxfp4', (slots, TILE*width)).T
