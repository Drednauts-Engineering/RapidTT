"""The pages of the engine for a matrix. BFP4 and BFP8 come from the engine's own packers. It has none for BFP2."""
import numpy as np

from rapidtt.v41 import bfp, expert_packets, trits
from rapidtt.v41.expert_store import PAGE
from rapidtt.v41.release_weights import Tensor
from rapidtt.v41.weight_stream import pack


def signs(layer, n):
    """The hidden layer of an expert gets these before Down, for BFP2 to spread it evenly: they are in the pages of Up. The
    layers of the draft model follow those of the model."""
    return np.random.default_rng(1517+layer).choice(np.float32([-1, 1]), n)


def rounded(name, raw, bits, scale=None):
    """BFP4 or BFP8 of BF16 bits [n, k], each group of 16 with the exponent of its largest value. scale: of every input."""
    return bfp.compress(pack(Tensor(name, raw.shape, 30), raw, scale), bits)


def _bfp2(w):
    """Of values that are zero or one power of two in every group of 16. A field is the sign over the magnitude, and a tile,
    as in bfp.unpack, first the exponents."""
    n, k = w.shape
    w = w.reshape(n, k//16, 16)
    exponents = (np.abs(w).max(-1).view('<u4') >> 23).astype(np.uint8)
    fields = ((w != 0) | (w < 0).view(np.uint8) << 1).astype(np.uint8).reshape(n, k//16, 4, 4)
    fields = fields[..., 0] | fields[..., 1] << 2 | fields[..., 2] << 4 | fields[..., 3] << 6
    parts = [a.reshape(n//32, 2, 16, k//32, 2, -1).transpose(0, 3, 1, 4, 2, 5).reshape(n//32, k//32, -1) for a in (exponents, fields)]
    pages = np.zeros((n//32, k//256 | 1, PAGE[2]), np.uint8)
    pages[:, :k//256] = np.concatenate(parts, -1).reshape(n//32, k//256, -1)
    return pages.reshape(-1, PAGE[2]).view('<u4')


def exact(name, w, bits):
    """BFP2 or BFP4 of FP32 values that this format holds without a change."""
    w = np.ascontiguousarray(w)
    pages = _bfp2(w) if bits == 2 else rounded(name, (w.view('<u4') >> 16).astype('<u2'), bits)
    if not np.array_equal(bfp.unpack(pages, *w.shape), w):
        raise ValueError(f'{name} is not BFP{bits}')
    return pages


_TRITS = np.full((256, 4), 255, np.uint8)       # four fields of a byte and a fifth one -> the byte of T1792-I that holds them
_TRITS[trits._DIG0[:243], trits._DIG1[:243]] = np.arange(243)


def t1792(live):
    """The T1792-I packets of BFP2 pages, and the table of their exponent words in order of appearance. None: too many."""
    mantissas, words = trits.split_native(live)
    words = words.reshape(-1)
    _, first, which = np.unique(words, return_index=True, return_inverse=True)
    if len(first) > 256:
        return None
    place, table = np.empty(len(first), np.uint8), np.zeros(256, '<u4')
    place[np.argsort(first)] = np.arange(len(first))
    table[:len(first)] = words[np.sort(first)]
    v = mantissas.view(np.uint8).reshape(-1, 8, 32, 2, 4).transpose(0, 1, 3, 2, 4).reshape(-1, 16, 128)     # as in trits.py
    fifth = np.stack([v[:, 12:15] >> s & 3 for s in (0, 2, 4, 6)], 2).reshape(-1, 12, 128)
    out = np.empty((len(v), 14, 128), np.uint8)
    out[:, :12], out[:, 12], out[:, 13] = _TRITS[v[:, :12], fifth], v[:, 15], place[which].reshape(-1, 128)
    if (out[:, :12] == 255).any():
        raise ValueError('BFP2 pages with a negative zero')
    return out.reshape(-1, 7, 2, 32, 4).transpose(0, 1, 3, 2, 4).reshape(-1, 1792), table


def packed(matrices, blocks):
    """(format, [arrays]) of the BFP2 pages of Gate and Up, or of Down, for PCIe: one page for every bank in turn, as T1792-I
    with a table for each matrix, or as they are if one needs too long a table."""
    live = [np.ascontiguousarray(m.reshape(-1, blocks | 1, m.shape[1])[:, :blocks]).view(np.uint8).reshape(expert_packets.PAGES, -1)
            for m in matrices]
    small = [t1792(a) for a in live]
    if None in small:
        form, small = 2, [(a, b'') for a in live]
    else:
        form = expert_packets.TI
    out = []
    for a, table in small:
        banks = np.empty_like(a)
        banks[expert_packets.swizzle(blocks)] = a
        out += [banks, table]
    return form, out
