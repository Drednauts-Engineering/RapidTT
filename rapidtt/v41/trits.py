"""TB1920: bit-sliced lossless transport of a native BFP2 page (8 tiles, 8,192 ternary weights).

A native page is 8 x (64 exponent bytes + 256 mantissa bytes).  Every mantissa field is 2 bits, (sign, magnitude),
and only 00 / 01 / 11 occur (10 = negative zero is rejected, exactly as the T1792-I packer does).

Packet = 480 little-endian U32 words = 1,920 B:
  words 0..447   14 SFPU vectors (vector v, lane l  <->  word 64*(v//2) + 2*l + v%2)
                 IN = [W1_0 W2_0 F_01 W1_1 W2_1 W1_2 W2_2 F_23 W1_3 W2_3 W1_4 W2_4 F_4 LIT]
  words 448..479 128 exponent-dictionary indices, byte 1792 + 16*tile + j  (16 four-exponent words per tile)
The 512 mantissa words are 16 output vectors V (tile V//2, word 2*l + V%2).  Round r = 0..4 carries the three
vectors V = 3r, 3r+1, 3r+2 as 3 trits in 5 bits per field position i (bits 2i+1:2i):
  t2 =  0: W1 = c0, W2 = c1, F = 0          t2 = -1, t0 != 0: W1 = 10, W2 = c1, F = sign(t0)
  t2 = +1: W1 = c0, W2 = c1, F = 1          t2 = -1, t0 == 0: W1 = c1, W2 = 10, F = 0
F of an even round sits on the even bits of its F vector, of an odd round on the odd bits.  V = 15 is literal.
The device decode (kernels/v41_home_sfpu.hpp) is ~32 bitwise SFPU instructions per round: no radix arithmetic.
No RISC-V arithmetic: movers copy packets and dictionary words by index only.
"""
import numpy as np

from ..ops import backend

PACKET, WORDS, VECTORS, INDEX = 1920, 480, 14, 1792
W1 = (0, 3, 5, 8, 10)
W2 = (1, 4, 6, 9, 11)
F = (2, 2, 7, 7, 12)
LIT = 13
K55 = np.uint32(0x55555555)


def _words(a, n):
    """[pages, n] little-endian U32 view of u8 or u32 input."""
    a = np.ascontiguousarray(a)
    if a.dtype.itemsize == 1:
        a = a.reshape(-1, 4*n).view('<u4')
    return np.ascontiguousarray(a, '<u4').reshape(-1, n)


def _vec(a, v):
    """32 lanes of SFPU vector v in a [n, words] U32 array."""
    return a[:, 64*(v//2)+(v % 2):64*(v//2)+64:2]


def valid(mant):
    """True where no coded mantissa field is 10 (negative zero). Vector 15 is literal and carries any bytes."""
    m = _words(mant, 512)
    bad = (m >> np.uint32(1)) & ~m & K55
    return not bool(bad[:, :448].any() or _vec(bad, 14).any())


def _encode_vecs(m32, index):
    """Vectorized encoder on [n, 16, 32] little-endian U32 vectors and [n, 128] u8 indices -> [n, 480] U32."""
    n = len(m32)
    c0, c1, c2 = m32[:, 0:15:3, :], m32[:, 1:15:3, :], m32[:, 2:15:3, :]
    one = np.uint32(1)
    m0, s0 = c0 & K55, (c0 >> one) & K55
    m2, s2 = c2 & K55, (c2 >> one) & K55
    e0 = s2 & m0
    e1 = s2 & (~m0) & K55
    both0 = e0 | (e0 << one)
    both1 = e1 | (e1 << one)
    w1 = (((c0 & ~both0) | (e0 << one)) & ~both1) | (c1 & both1)
    w2 = (c1 & ~both1) | (e1 << one)
    f = (m2 & ~s2) | (e0 & s0)
    ov = np.empty((n, 14, 32), '<u4')
    ov[:, [0, 3, 5, 8, 10], :] = w1
    ov[:, [1, 4, 6, 9, 11], :] = w2
    ov[:, 2, :] = f[:, 0, :] | (f[:, 1, :] << one)
    ov[:, 7, :] = f[:, 2, :] | (f[:, 3, :] << one)
    ov[:, 12, :] = f[:, 4, :]
    ov[:, 13, :] = m32[:, 15, :]
    out = np.empty((n, WORDS), '<u4')
    out[:, :448] = ov.reshape(n, 7, 2, 32).transpose(0, 1, 3, 2).reshape(n, 448)
    out.view('u1').reshape(n, PACKET)[:, INDEX:] = index
    return out


def encode(mant, index):
    """mant u32 [n,512] (8 x 64 mantissa words per page), index u8 [n,128] -> packets u32 [n,480]."""
    mant = _words(mant, 512)
    index = np.ascontiguousarray(index, 'u1').reshape(-1, 128)
    if len(mant) != len(index):
        raise ValueError('mantissa/index page counts differ')
    if not valid(mant):
        raise ValueError('negative-zero BFP2 field: TB1920 cannot carry this page')
    m32 = mant.reshape(-1, 8, 32, 2).transpose(0, 1, 3, 2).reshape(-1, 16, 32)
    return _encode_vecs(m32, index)


def decode(packets):
    """Reference inverse (field-wise selects, independent of the device instruction sequence)."""
    p = _words(packets, WORDS)
    mant = np.empty((len(p), 512), '<u4')
    for r in range(5):
        w1, w2 = _vec(p, W1[r]), _vec(p, W2[r])
        f = (_vec(p, F[r]) >> np.uint32(r % 2)) & K55
        out = [np.zeros_like(w1) for _ in range(3)]
        for i in range(16):
            sh = np.uint32(2*i)
            a, b, bit = (w1 >> sh) & 3, (w2 >> sh) & 3, (f >> sh) & 1
            e0, e1 = a == 2, b == 2
            if (e0 & e1).any():
                raise ValueError('invalid TB1920 codeword')
            t0 = np.where(e0, np.where(bit == 1, 3, 1), np.where(e1, 0, a))
            t1 = np.where(e1, a, b)
            t2 = np.where(e0 | e1, 3, bit)
            for o, t in zip(out, (t0, t1, t2)):
                o |= t.astype('<u4') << sh
        for j in range(3):
            _vec(mant, 3*r+j)[:] = out[j]
    _vec(mant, 15)[:] = _vec(p, LIT)
    return mant, p.view('u1').reshape(-1, PACKET)[:, INDEX:].copy()


# ---------------------------------------------------------------------------------------------- T1792-I
_DIGITS = np.zeros((256, 2), 'u1')   # byte -> (four base-4 digits packed as native fields, fifth digit)
for _n in range(243):
    _d = [(_n // 3**k) % 3 for k in range(5)]
    _c = [3 if x == 2 else x for x in _d]
    _DIGITS[_n] = (_c[0] | _c[1] << 2 | _c[2] << 4 | _c[3] << 6, _c[4])
_DIG0 = np.ascontiguousarray(_DIGITS[:, 0])
_DIG1 = np.ascontiguousarray(_DIGITS[:, 1])


def _t1792_vecs(packets):
    p = np.ascontiguousarray(packets, 'u1').reshape(-1, 7, 32, 2, 4)
    pv = p.transpose(0, 1, 3, 2, 4).reshape(-1, 14, 128)
    b = pv[:, :12, :]
    if b.size and b.max() > 242:
        raise ValueError('invalid T1792-I trit byte')
    mv = np.empty((len(pv), 16, 128), 'u1')
    mv[:, :12, :] = _DIG0[b]
    d1 = _DIG1[b].reshape(-1, 3, 4, 128)
    mv[:, 12:15, :] = (d1[:, :, 0, :] | (d1[:, :, 1, :] << np.uint8(2)) |
                       (d1[:, :, 2, :] << np.uint8(4)) | (d1[:, :, 3, :] << np.uint8(6)))
    mv[:, 15, :] = pv[:, 12, :]
    return mv, np.ascontiguousarray(pv[:, 13, :])


def from_t1792(packets):
    """T1792-I packets u8 [n,1792] -> (mant u32 [n,512], index u8 [n,128]); raises on a non-ternary byte."""
    mv, idx = _t1792_vecs(packets)
    mant = np.ascontiguousarray(mv.reshape(-1, 8, 2, 32, 4).transpose(0, 1, 3, 2, 4)).view('<u4').reshape(-1, 512)
    return mant, idx


def transcode(packets, out=None):
    """T1792-I [n,1792] u8 -> TB1920 [n,480] u32 (lossless: both decode to the same native page), or to [n,1920] u8 that the caller
    has for it. In C++, for the engine does it with 40 GB when it starts: what encode(*from_t1792(packets)) says takes 24 times as long."""
    packets = np.ascontiguousarray(packets, 'u1').reshape(-1, 1792)
    if out is None:
        out = np.empty((len(packets), WORDS), '<u4')
    if out.nbytes != PACKET*len(packets) or not out.flags.c_contiguous:
        raise ValueError('not the room for these packets')
    if backend().rapid_tb1920(packets.ctypes.data, len(packets), out.ctypes.data):
        raise ValueError('invalid T1792-I trit byte')
    return out


def native(mant, index, lut):
    """(mant, index) + 256-word dictionary -> native BFP2 pages u8 [n,2560]."""
    mant = _words(mant, 512).reshape(-1, 8, 64)
    out = np.empty((len(mant), 8, 80), '<u4')
    out[:, :, :16] = np.asarray(lut, '<u4')[np.asarray(index, 'u1').reshape(-1, 8, 16)]
    out[:, :, 16:] = mant
    return out.view('u1').reshape(-1, 2560)


def split_native(pages):
    """native BFP2 pages u8 [n,2560] -> (mant u32 [n,512], exponent words u32 [n,8,16])."""
    p = np.ascontiguousarray(pages, 'u1').reshape(-1, 8, 320).view('<u4')
    return np.ascontiguousarray(p[:, :, 16:]).reshape(-1, 512), np.ascontiguousarray(p[:, :, :16])
