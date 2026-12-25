"""The official storage formats of the keys and values (tt-kernel.py and model.py of the release), on the CPU.

model.py quantizes in place, on BF16 activations:
  window KV      act_quant(kv, 32, "ue8m0")             FP8 E4M3, power-of-two scale per 32
  index Q and K  fp4_act_quant(x, 32)                   FP4 E2M1, power-of-two (E8M0) scale per 32
  compressed KV  fp4_act_quant(latent, 16, e4m3 scale)  FP4 E2M1, E4M3 scale per 16
`official_*` follow the reference arithmetic (FP32 compute, FP32 1/448 and 1/6, round-to-nearest-
even casts, satfinite E4M3). `sfpu_*` mirror the integer decisions of kernels/v41_kv_formats.hpp, so that
CPU tests prove the device algorithm equal to the reference before any hardware run.

Device layouts (RapidTT containers; every dequantized value is exact in BF16):
  window, ring keys, index queries: FP32 rows of dequantized values.
  rank 1 index keys: BF16 rows (256 B). Rank 0 index keys: BFP8_b tiles (4 per 32-key panel).
  compressed KV: 384 B record per entry = 64 code words (word w, nibble t = dim 64t+w,
  sign<<3 | E2M1 magnitude) + a BF16 scale image (4 rows x 16 columns; row r, column 2x holds
  group 4x+r, column 2x+1 group 16+4x+r, x < 4; columns 8..15 zero).
"""
import numpy as np

F32 = np.float32
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], F32)
RECORD_WORDS = 96


def bf16(x):
    """Round FP32 to BF16 (nearest even), returned as FP32."""
    b = np.ascontiguousarray(x, F32).view(np.uint32).astype(np.uint64)
    b = (b + 0x7fff + ((b >> 16) & 1)) & 0xffff0000
    return b.astype(np.uint32).view(F32)


def _cast(v, min_exp, bits, top):
    """Round float64 v to a sign-magnitude float with `bits` mantissa bits (nearest even)."""
    v = np.asarray(v, np.float64)
    a = np.abs(v)
    e = np.maximum(np.floor(np.log2(np.where(a > 0, a, 1))), min_exp)
    step = np.ldexp(1.0, (e-bits).astype(int))
    q = np.rint(a/step)*step
    return np.copysign(np.minimum(q, top), v)


def cast_e4m3(v):
    return _cast(v, -6, 3, 448.0)


def cast_e2m1(v):
    return _cast(np.clip(v, -6, 6), 0, 1, 6.0)


def _ceil_log2_scale(amax, inv):
    p = (amax.astype(F32)*F32(inv)).astype(F32)
    b = p.view(np.uint32)
    e = (b >> 23).astype(np.int64)-127+((b & 0x7fffff) != 0)
    return np.ldexp(np.float64(1), e).astype(F32)


def _groups(x, block):
    x = bf16(x)
    return x.reshape(-1, block).astype(F32)


def official_fp8(x, block=32):
    """act_quant(x, block, 'ue8m0', e8m0, inplace=True)."""
    g = _groups(x, block)
    amax = np.maximum(np.abs(g).max(axis=1, keepdims=True), F32(1e-4))
    s = _ceil_log2_scale(amax, 1/448)
    q = cast_e4m3(np.clip(g/s, -448, 448))
    return (q*s).astype(F32).reshape(np.shape(x))


def official_mxfp4(x, block=32):
    """fp4_act_quant(x, block, inplace=True) with E8M0 scales (index Q and K)."""
    g = _groups(x, block)
    amax = np.maximum(np.abs(g).max(axis=1, keepdims=True), F32(6*2.0**-126))
    s = _ceil_log2_scale(amax, 1/6)
    return (cast_e2m1(g/s)*s).astype(F32).reshape(np.shape(x))


def official_nvfp4(x, *, parts=False):
    """fp4_act_quant(x, 16, inplace=True, scale_dtype=e4m3) (compressed KV)."""
    g = _groups(x, 16)
    amax = np.maximum(np.abs(g).max(axis=1, keepdims=True), F32(6*2.0**-9))
    s = cast_e4m3((amax/F32(6)).astype(F32)).astype(F32)
    y = (g/s).astype(F32)  # FP32 division, as the reference kernel
    q = cast_e2m1(y).astype(F32)
    if parts:
        return q.reshape(np.shape(x)), s.reshape(*np.shape(x)[:-1], -1)
    return (q*s).astype(F32).reshape(np.shape(x))


# --- integer decisions of kernels/v41_kv_formats.hpp ---------------------------------------------

def _bits(x):
    return np.ascontiguousarray(x, F32).view(np.uint32).astype(np.int64)


def sfpu_e8m0(amax, fp8):
    """Biased exponent of 2^ceil(log2(fl(amax*fl(1/max)))): thresholds 448 (FP8) or 6 (FP4)."""
    b = _bits(amax)
    e, m = b >> 23, b & 0x7fffff
    return np.where(fp8, e-8+(m > 0x600000), e-2+(m > 0x400000))


def sfpu_e4m3_scale(amax):
    """RNE_e4m3(amax/6) via an approximate quotient and the exact tie repair of the kernel."""
    amax = np.asarray(amax, F32)
    t = np.minimum((amax*F32(1/6)).astype(F32), F32(448))
    bias = np.where(t < F32(2.0**-6), F32(2.0**-6), F32(0))
    b = _bits((t+bias).astype(F32))
    r = (b+0x7ffff+((b >> 20) & 1)) & 0xfff00000
    c = r.astype(np.uint32).view(F32).astype(F32)
    half = ((r & 0x7f800000)-(4 << 23)).astype(np.uint32).view(F32)
    odd = (r & 0x100000) != 0
    tie = odd & (amax == (F32(6)*((c-half).astype(F32)-bias)).astype(F32))
    c = np.where(tie, (c-half-half).astype(F32), c)
    return (c-bias).astype(F32)


def sfpu_e2m1(a, s):
    """Magnitude index from exact comparisons of |x| with s times the E2M1 midpoints."""
    a, s = np.asarray(a, F32), np.asarray(s, F32)
    c = np.zeros(np.broadcast(a, s).shape, np.int64)
    for i, (mid, strict) in enumerate(((.25, 1), (.75, 0), (1.25, 1), (1.75, 0), (2.5, 1), (3.5, 0), (5, 1))):
        bound = (s*F32(mid)).astype(F32)
        c = np.where(a > bound if strict else a >= bound, i+1, c)
    return c


def sfpu_e4m3(y):
    """RNE of |y| <= 448 to E4M3 with the subnormal bias, sign restored."""
    y = np.asarray(y, F32)
    a = np.abs(y)
    bias = np.where(a < F32(2.0**-6), F32(2.0**-6), F32(0))
    b = _bits((a+bias).astype(F32))
    r = ((b+0x7ffff+((b >> 20) & 1)) & 0xfff00000).astype(np.uint32).view(F32)
    return np.copysign((r-bias).astype(F32), y)


def sfpu_fp8(x, block=32):
    g = _groups(x, block)
    amax = np.maximum(np.abs(g).max(axis=1, keepdims=True), F32(1e-4))
    k = sfpu_e8m0(amax, True)
    s = (k << 23).astype(np.uint32).view(F32)
    inv = ((254-k) << 23).astype(np.uint32).view(F32)
    y = np.clip((g*inv).astype(F32), -448, 448)
    return (sfpu_e4m3(y)*s).astype(F32).reshape(np.shape(x))


def sfpu_mxfp4(x, block=32):
    g = _groups(x, block)
    amax = np.maximum(np.abs(g).max(axis=1, keepdims=True), F32(6*2.0**-126))
    k = sfpu_e8m0(amax, False)
    s = (k << 23).astype(np.uint32).view(F32)
    inv = ((254-k) << 23).astype(np.uint32).view(F32)
    q = E2M1[sfpu_e2m1(np.abs((g*inv).astype(F32)), F32(1))]
    return np.copysign(q*s, g).astype(F32).reshape(np.shape(x))


def sfpu_nvfp4(x, block=16, *, parts=False):
    g = _groups(x, block)
    amax = np.maximum(np.abs(g).max(axis=1, keepdims=True), F32(6*2.0**-9))
    s = sfpu_e4m3_scale(amax)
    q = np.copysign(E2M1[sfpu_e2m1(np.abs(g), s)], g)
    if parts:
        return q.reshape(np.shape(x)), s.reshape(*np.shape(x)[:-1], -1)
    return (q*s).astype(F32).reshape(np.shape(x))


# --- compressed KV record -------------------------------------------------------------

def encode(rows):
    """[n, 512] FP32 cache rows (RoPE applied) -> [n, 96] uint32 records."""
    rows = np.asarray(rows, F32).reshape(-1, 512)
    q, s = official_nvfp4(rows, parts=True)  # q: signed E2M1 values, s: [n, 32]
    mag = np.searchsorted(E2M1, np.abs(q)).astype(np.uint32)
    assert np.array_equal(E2M1[mag], np.abs(q))
    nib = mag | (np.signbit(q).astype(np.uint32) << 3)
    out = np.zeros((len(rows), RECORD_WORDS), np.uint32)
    for t in range(8):
        out[:, :64] |= nib[:, 64*t:64*t+64] << (4*t)
    image = np.zeros((len(rows), 4, 16), np.uint16)
    sb = (s.astype(F32).view(np.uint32) >> 16).astype(np.uint16)
    assert np.array_equal((sb.astype(np.uint32) << 16).view(F32), s)
    for r in range(4):
        for x in range(4):
            image[:, r, 2*x] = sb[:, 4*x+r]
            image[:, r, 2*x+1] = sb[:, 16+4*x+r]
    out[:, 64:] = image.reshape(len(rows), 64).view(np.uint32)
    return out


def scales(records):
    records = np.asarray(records, np.uint32).reshape(-1, RECORD_WORDS)
    image = records[:, 64:].copy().view(np.uint16).reshape(-1, 4, 16)
    s = np.zeros((len(records), 32), np.uint32)
    for r in range(4):
        for x in range(4):
            s[:, 4*x+r] = image[:, r, 2*x]
            s[:, 16+4*x+r] = image[:, r, 2*x+1]
    return (s << 16).view(F32)


def decode(records):
    """[n, 96] records -> [n, 512] dequantized FP32 rows (what the device decoder writes)."""
    records = np.asarray(records, np.uint32).reshape(-1, RECORD_WORDS)
    nib = np.stack([(records[:, :64] >> (4*t)) & 15 for t in range(8)], 1).reshape(-1, 512)
    q = np.where(nib & 8, -1, 1)*E2M1[nib & 7]
    return (q.astype(F32)*np.repeat(scales(records), 16, axis=1)).astype(F32)
