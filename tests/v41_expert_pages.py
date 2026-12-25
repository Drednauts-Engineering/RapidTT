"""The pages of experts as the converted files have them, made in NumPy: a matrix in BFPn_B with an exponent for 16 numbers along K, and the
pages of its stripes."""
import numpy as np

MB = {2: 1, 4: 3}
PAGE = {2: 2560, 4: 4608}


def _faces(w):
    n, k = w.shape
    return w.reshape(n // 32, 2, 16, k // 32, 2, 16).transpose(0, 3, 1, 4, 2, 5).reshape(n // 32, k // 32, 64, 16)


def quantize(w, bits):
    """RTN to BFPn_B, 16-groups along K (shared exponent floor(log2 amax))."""
    mb = MB[bits]
    g = w.reshape(*w.shape[:-1], -1, 16).astype(np.float32)
    a = np.abs(g)
    e = np.floor(np.log2(np.maximum(a.max(-1, keepdims=True), 1e-30)))
    unit = np.exp2(e - (mb - 1))
    m = np.minimum(np.rint(a / unit), 2 ** mb - 1)
    return (np.sign(g) * m * unit).reshape(w.shape).astype(np.float32)


def pack(w, bits):
    mb = MB[bits]
    rows = _faces(w.astype(np.float32))
    a = np.abs(rows)
    amax = a.max(-1)
    e = np.where(amax > 0, np.floor(np.log2(np.maximum(amax, 1e-38))), -127).astype(np.int32)
    unit = np.exp2((e - (mb - 1)).astype(np.float32))[..., None]
    m = np.rint(a / unit)
    assert m.max() <= (1 << mb) - 1 and np.array_equal(m * unit, a), 'not exactly representable'
    sign = (rows < 0) & (m > 0)
    exp = np.clip(e + 127, 0, 255).astype(np.uint8).reshape(-1, 64)
    d = ((sign.astype(np.uint8) << mb) | m.astype(np.uint8)).reshape(-1, 1024)
    mant = d[:, 0::2] | (d[:, 1::2] << 4) if bits == 4 else d[:, 0::4] | (d[:, 1::4] << 2) | (d[:, 2::4] << 4) | (d[:, 3::4] << 6)
    return np.concatenate([exp, mant.astype(np.uint8)], 1)


def pages(w, bits):
    """Exact BFP matrix -> engine stream pages u32 [stripes*(k/256|1), pitch/4] (odd stride)."""
    n, k = w.shape
    p = pack(w, bits).reshape(n // 32, k // 256, PAGE[bits])
    if (k // 256) % 2 == 0:
        p = np.concatenate([p, np.zeros((n // 32, 1, PAGE[bits]), np.uint8)], 1)
    return np.ascontiguousarray(p.reshape(-1, PAGE[bits])).view(np.uint32)


def bf16_bits(x):
    """Round-to-nearest-even float32 -> BF16 bits (uint16)."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bf16(x):
    return (bf16_bits(x).astype(np.uint32) << 16).view(np.float32)


def hadamard32():
    h = np.array([[1.0]])
    while h.shape[0] < 32:
        h = np.block([[h, h], [h, -h]])
    return (h * bf16(np.float32(1 / np.sqrt(32)))).astype(np.float32)
