"""Byte-level oracles for weight pages. No TT runtime or weight cache required."""
import os
import unittest

import numpy as np

from rapidtt.v41.bfp import compress, page_bytes
from rapidtt.v41.release_weights import Tensor
from rapidtt.v41.weight_stream import pack


native = unittest.skipUnless(os.getenv('RAPIDTT_LIB') or os.getenv('RAPIDTT_WEIGHTS'),
                             'requires native library')


def fp32_reference(weights, bits):
    """Row-major finite FP32 [N,K] after any column scale -> expected stream words."""
    n, k = weights.shape
    # BF16 rounding precedes BFP quantization. Pad each stripe to an odd page count.
    u = np.ascontiguousarray(weights, np.float32).view(np.uint32)
    bf = np.rint(u.astype(np.float64)/65536).astype(np.uint16)
    if k % 512 == 0:
        bf = np.pad(bf, ((0, 0), (0, 256)))
    tiles = bf.reshape(n//32, 2, 16, -1, 2, 16).transpose(0, 3, 1, 4, 2, 5)
    if bits == 16:
        return tiles.reshape(-1, 8192).view(np.uint32)

    # Quantize numerically on a uniform grid per face row, independent of
    # the integer bit alignment and rounding in the native converter.
    x = (tiles.reshape(-1, 64, 16).astype(np.uint32) << 16).view(np.float32)
    x[np.abs(x) < np.finfo(np.float32).tiny] = 0
    peak = np.max(np.abs(x), axis=-1)
    _, e = np.frexp(peak)
    exp = np.where(peak == 0, 0, e+126).astype(np.uint8)
    sign = 1 << (bits-1)
    q = np.rint(np.ldexp(x, bits-1-e[..., None])).clip(1-sign, sign-1)
    codes = (np.abs(q) + (q < 0)*sign).astype(np.uint8)
    if bits == 4:
        codes = codes[..., ::2] | (codes[..., 1::2] << 4)
    data = np.column_stack((exp, codes.reshape(len(x), -1)))
    return data.reshape(-1, 8*data.shape[1]).view(np.uint32)


class ReferenceTests(unittest.TestCase):
    def test_page_geometry(self):
        self.assertEqual([page_bytes(b) for b in (4, 8, 16)], [4608, 8704, 16384])
        buf = np.zeros((2, 4096), np.uint32)
        for b in (2, 8.5, '4', 32, None):
            with self.assertRaises(ValueError):
                page_bytes(b)
        with self.assertRaises(ValueError):
            compress(buf, 16)
        for bad in (buf[:0], buf[0], buf[:, :-1], buf[::-1], buf.view('f'), buf.view('H')):
            with self.assertRaises(ValueError):
                compress(bad, 4)

    def test_known_face(self):
        w = np.zeros((32, 256), np.float32)
        w[0, :16] = [1, -1, 1.125, 1.375, -1.125, -1.375, 1.9921875, -1.9921875,
                     .125, -.125, .375, -.375, 1.0078125, -1.0234375, -2**-126, -0.0]
        w[1] = -2**-127
        w[0, 16], w[16, 0], w[16, 16] = 2, .25, 2**-5
        for bits, payload in ((4, 'c464ecf700a2c400'), (8, '40c04858c8d87fff0888189840c20000')):
            data = fp32_reference(w, bits).view(np.uint8).ravel()
            np.testing.assert_array_equal(data[:64:16], [127, 128, 125, 122])
            self.assertEqual(data[64:64+2*bits].tobytes(), bytes.fromhex(payload))
            self.assertEqual(data[64+2*bits:64+4*bits].tobytes(), bytes(2*bits))

    @native
    def test_bf16_input_pages(self):
        rng = np.random.default_rng(1214)
        raw = (rng.standard_normal((64, 512), np.float32).view(np.uint32) >> 16).astype(np.uint16)
        w = (raw.astype(np.uint32) << 16).view(np.float32)
        for scale in (None, rng.standard_normal(512, np.float32)):
            pages = pack(Tensor('w', raw.shape, 30), raw, scale)
            np.testing.assert_array_equal(pages, fp32_reference(w if scale is None else w*scale, 16))


@native
class NativeTests(unittest.TestCase):
    def check_pages(self, pages, weights):
        original = pages.copy()
        pages.flags.writeable = False
        for bits in (4, 8):
            with self.subTest(bits=bits):
                out = compress(pages, bits)
                self.assertEqual(out.dtype, np.uint32)
                self.assertEqual(out.strides, (page_bytes(bits), 4))
                self.assertFalse(np.shares_memory(pages, out))
                np.testing.assert_array_equal(out, fp32_reference(weights, bits))
                np.testing.assert_array_equal(pages, original)

    def test_finite_bf16(self):
        # Exercise every finite BF16 value, both with nearby exponents and
        # mixed across face rows to force large exponent gaps and underflow.
        raw = np.arange(65536, dtype=np.uint16).reshape(256, 256)
        raw[(raw & 0x7f80) == 0x7f80] = 0
        t = Tensor('bf16', raw.shape, 30)
        for i in range(2):
            if i:
                np.random.default_rng(1017).shuffle(raw.ravel())
            self.check_pages(pack(t, raw), (raw.astype(np.uint32) << 16).view(np.float32))
