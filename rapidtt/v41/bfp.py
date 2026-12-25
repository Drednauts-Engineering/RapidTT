"""Host packing for the optional BFP_B weight streams; pages hold eight tiles."""
from ctypes import c_int, c_size_t, c_void_p
from functools import lru_cache

import numpy as np

from ..ops import backend


def page_bytes(bits):
    if not isinstance(bits, (int, np.integer)) or bits not in (4, 8, 16):
        raise ValueError('unsupported stream weight width')
    return {4: 4608, 8: 8704, 16: 16384}[bits]


@lru_cache(maxsize=1)
def _packer():
    fn = backend().rapid_bfp_weights
    fn.argtypes = (c_int, c_void_p, c_size_t, c_void_p, c_size_t)
    fn.restype = c_int
    return fn


def compress(buf, bits):
    """Convert BF16 pages from weight_stream.pack without changing face order or stripe padding."""
    pitch = page_bytes(bits)
    if (bits == 16 or not isinstance(buf, np.ndarray) or buf.dtype != np.uint32 or
            buf.ndim != 2 or not len(buf) or buf.shape[1] != 4096 or
            not buf.flags.c_contiguous or not buf.flags.aligned):
        raise ValueError('expected BF16 stream pages and a 4- or 8-bit destination')
    out = np.empty((len(buf), pitch//4), np.uint32)
    if _packer()(bits, buf.ctypes.data, buf.nbytes, out.ctypes.data, out.nbytes):
        raise ValueError('invalid BFP stream geometry')
    return out


def _values(bits):
    """The values in a byte: sign and magnitude, the first one in the low bits. The top bit of a magnitude is worth 1."""
    fields = np.arange(256)[:, None] >> np.arange(0, 8, bits) & (1 << bits)-1
    top = 1 << bits-1
    return np.where(fields & top, -1, 1).astype(np.float32) * (fields % top) / np.float32(top//2)


_BYTES = {page: _values(bits) for bits, page in ((2, 2560), (4, 4608))}
_SCALE = np.exp2(np.arange(255, dtype=np.float32)-127)       # no finite number has the exponent 255


def unpack(pages, n, k):
    """BFP2 or BFP4 stream pages as an FP32 matrix [n, k]. A page has eight tiles, a stripe of 32 rows an odd number of
    pages, and a tile first the exponents, one for 16 values."""
    page = pages.shape[1]*pages.itemsize
    tiles = pages.reshape(n//32, k//256 | 1, -1)[:, :k//256].reshape(n//32, k//32, -1).view(np.uint8)
    values = _BYTES[page][tiles[..., 64:]].reshape(n//32, k//32, 64, 16) * _SCALE[tiles[..., :64], None]
    return values.reshape(n//32, k//32, 2, 2, 16, 16).transpose(0, 2, 4, 1, 3, 5).reshape(n, k)
