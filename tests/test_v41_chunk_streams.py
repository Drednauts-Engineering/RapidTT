"""Matrices, router and residual streams of a chunk (chunk_matrix, chunk_router, chunk_streams): on which cores they are, and on one card what they compute,
against recorded results."""
import os
from types import SimpleNamespace as NS
import unittest
from unittest import mock

import numpy as np

from rapidtt.v41 import chunk_streams, chunk_router, chunk_matrix, weight_stream, parallel, chunk_fifos, fpu_products
from tests.v41_recorded import Recorded, bf16

# name: dimensions, bits of the weights, and whether one program multiplies by two matrices
MATRICES = {
    'compressor and window': ((1024, 5120, 1, weight_stream.LINEAR), 16, True),
    'compressor': ((512, 5120, 1, weight_stream.LINEAR), 16, False),
    'n-grams, quarter': ((6400, 6144, 1, weight_stream.LINEAR), 8, False),
    'Q_a': (weight_stream.QKV[0], 8, False),
    'Q_b': ((8192, 1280, 1, weight_stream.SECOND), 4, False),
    'O_a': (weight_stream.OA_SLICE, 4, False),
    'O_b': ((1280, 8192, 1, weight_stream.SECOND), 4, False),
    'Gate and Up': (weight_stream.EXPERT[0], 4, False),
    'Down': (weight_stream.EXPERT[1], 4, False),
}
HALF = (12800, 6144, 1, weight_stream.LINEAR), 8, False            # n-grams, on two cards


def gates(rng, rows):
    """Gates near a mean of the four streams, and a mix that keeps most of each stream."""
    out = np.zeros((rows, 32), 'f')
    for first in 0, 4:
        out[:, first:first+4] = 0.25+rng.uniform(-0.02, 0.02, (rows, 4)).astype('f')
    for i in range(4):
        for j in range(4):
            out[:, 8+4*i+j] = (0.55 if i == j else 0.08)+rng.uniform(-0.01, 0.01, rows).astype('f')
    return out


def pages(rng, n, k, bits):
    """Weights: random numbers in BF16, or random bytes that are mantissas and exponents near one."""
    count, size = n//32*(k//256 | 1), chunk_matrix.page_bytes(bits)
    if bits == 16:
        return bf16(rng.standard_normal((count, size//2), 'f')*0.2).view('I')
    return rng.integers(118, 127, size=(count, size), dtype='u1').view('I')


def tilized(plane, k):
    """Rows of k values in BF16 -> for every 32 rows their k/32 tiles, one in a page of 512 words."""
    rows = plane.view('H').reshape(-1, k)
    x = rows.reshape(len(rows)//32, 2, 16, k//32, 2, 16)            # panel, face row, row, tile, face column, column
    return list(np.ascontiguousarray(x.transpose(0, 3, 1, 4, 2, 5)).reshape(len(rows)//32, k//32, 1024).view('I'))


def passed(rng, *shapes):
    """Numbers of cases that are gone: the recorded ones came after them."""
    for shape in shapes:
        rng.standard_normal(shape, 'f')


class Places(unittest.TestCase):
    def test_grids(self):
        """Column 10 is for the links, and the circular buffers end below the FIFO of the chunks."""
        for name, (dims, bits, _) in (MATRICES | {'n-grams, half': HALF, 'square': ((5120, 5120, 1, weight_stream.LINEAR), 8, False)}).items():
            with self.subTest(name):
                g = chunk_matrix.geometry(dims, bits)
                self.assertLessEqual(g['MATRIX_X'], 10)
                self.assertIn(g['MATRIX_Y'], (8, 10))
        for size, room in (65536, 1_073_152), (131072, 1_015_808):
            with mock.patch.object(chunk_fifos, 'SIZE', size):
                self.assertLessEqual(chunk_matrix.cb_limit(), room)

    def test_every_row_is_on_one_core(self):
        for experts in (False, True):
            starts, counts, banks = chunk_streams._bank2d_partition(512, of_experts=experts)
            self.assertEqual((len(starts), len(counts), len(banks)), (110, 110, 110))
            self.assertEqual(sorted((start+i)*8+bank for start, n, bank in zip(starts, counts, banks) for i in range(n)), list(range(512)))


class Streams(Recorded):
    WANT = {
        'streams before the experts': '6c4a9ea21e16eb95',
        'gates': 'c9a9f44546b4bb37',
        'streams behind the experts': '86aeb76b670d4eed',
        'compressor and window': 'b55346109346600a',
        'compressor': '6615e30ca91cb626',
        'n-grams, quarter': '87974ca0ee8db7a9',
        'Q_a': '22f01d38d2864314',
        'Q_b': 'cd6c1ce6c309c7c6',
        'O_a': '6200285dce54d745',
        'O_b': 'e0fb9e1b8d131fb5',
        'Gate and Up': '7467566100dfc873',
        'Down': '439b279170165bb5',
        'router': '0e15db79bb3d7a2d',
        'n-grams, half': '907ef9f294b46fb2',
    }

    def tiles(self, g, rows, words=None):
        """A buffer of tiles in BF16, one in a page of 512 words -> as the programs see it, and the buffer."""
        from rapidtt.v41.chunk_views import View
        back = g.empty(rows, 512) if words is None else g.const(np.ascontiguousarray(words).view('I').reshape(rows, 512))
        return View(back, rows, 1024, self.tt.bfloat16, 2048, 0), back

    def matrix(self, name, dims, bits, both, rng, *, inputs=None, weights=None, replays=1, **options):
        """One matrix times 512 rows. inputs, weights: instead of random ones."""
        n, k, groups, mode = dims
        with self.graph(512) as g:
            box = chunk_matrix.mailbox(g)
            if inputs is None:
                inputs = [bf16(rng.standard_normal((k*groups//32, 1024), 'f')*0.25) for _ in range(16)]
            xs = [self.tiles(g, x.size*x.itemsize//2048, x)[0] for x in inputs]
            w = g.const(pages(rng, n//2 if both else n, k, bits) if weights is None else weights)
            more = g.const(pages(rng, n//2 if both else n, k, bits)) if both or mode == weight_stream.GATE else None
            joined = [g.empty(32, 34560) for _ in range(16)] if mode == weight_stream.QUERY else []
            if mode in (weight_stream.GATE, weight_stream.GROUPED, weight_stream.QUERY):
                ys, backs = zip(*(self.tiles(g, 40 if mode == weight_stream.QUERY else n//32) for _ in range(16)))
            else:
                shape = (n//16, 512) if mode == weight_stream.LINEAR else (32, 34560 if k == 1280 else n)
                ys = backs = [g.empty(*shape) for _ in range(16)]
            first = len(g.ops)
            chunk_matrix.dense(g, dims, xs, ys, w.buffer_address(), up=more.buffer_address() if mode == weight_stream.GATE else 0,
                            second=more.buffer_address() if both else 0, joined=joined, bits=bits, **options)
            result = self.check(name, g, g.ops[first:], [*backs, *joined], replays=replays)
            self.assertFalse(self.read(box).any(), f'{name}: the counters of the cores are zero again')
            return result

    def streams(self, rng):
        rows, prefix = 1024, 'blk.3.'
        with self.graph(rows, layer=3) as g:
            h_words = (rng.standard_normal((rows, 20480), 'f')*0.2).view('I')
            y, gates_in = g.const((rng.standard_normal((rows, 5120), 'f')*0.05).view('I')), g.const(gates(rng, rows).view('I'))
            gamma = g.const((1.0+rng.standard_normal((1, 5120), 'f')*0.05).view('I'))
            scale, base = np.zeros((1, 16), 'f'), np.zeros((1, 32), 'f')
            scale[0, :3] = 0.1
            base[0, :24] = rng.standard_normal(24).astype('f')*0.1
            g.weights |= {prefix+'ffn_norm.weight': gamma, prefix+'attn_norm.weight': gamma, prefix+'hc_ffn_scale.weight': g.const(scale.view('I')),
                          prefix+'hc_ffn_base.weight': g.const(base.view('I')),
                          ('vec_mfpu', prefix+'hc_ffn_fn.weight'): g.const(fpu_products._pages(rng.standard_normal((24, 20480), 'f')*0.05))}
            reply = g.const((rng.standard_normal((10240, 512), 'f')*0.05).view('I'))
            common = g.const((rng.standard_normal((rows, 5120), 'f')*0.05).view('I'))
            act, act_back = self.tiles(g, 2560)
            t = NS(h=g.const(h_words), y=y, gates_in=gates_in, gates_out=g.empty(rows, 32), x=g.empty(rows, 5120), sumsq=g.empty(rows, 64),
                   partials=g.empty(640, 1024), act=act)
            middle = g.empty(rows, 20480)
            parallel._slab(g)

            def of_a_block(*tensors):
                return [self.read(x)[:512] for x in tensors]+[self.read(t.sumsq)[:512, :33]]
            chunk_streams._rows(g, t, 0, g.input(prefix+'ffn_norm.weight'), hmid=middle)
            self.check('streams before the experts', g, g.ops[-1:], [middle, t.x, t.sumsq], read=lambda: of_a_block(middle, t.x))
            chunk_streams._hc(g, t, 0, prefix+'hc_ffn_')             # reads what the program before it has left in L1
            self.check('gates', g, g.ops[-1:], [t.gates_out], read=lambda: [self.read(t.gates_out)[:512]])
            chunk_streams._rows(g, t, 0, g.input(prefix+'attn_norm.weight'), ep=dict(y=common, reply=reply))
            self.check('streams behind the experts', g, g.ops[-1:], [t.x, act_back, t.sumsq], before=lambda: self.fill(t.h, h_words),
                       read=lambda: [self.read(t.h)[:512], self.read(t.x)[:512], self.read(act_back), self.read(t.sumsq)[:512, :33]])

    def router(self, rng):
        rows = 1024
        with self.graph(rows, layer=3) as g:
            g.ctrl_view = g.const(np.zeros((4*rows, 256), 'I'))
            weight, bias = rng.standard_normal((384, 5120), 'f')*0.05, rng.standard_normal((1, 384), 'f')*0.02
            g.weights['vec_mfpu', 'blk.3.ffn_gate_inp.weight'] = g.const(fpu_products._pages(weight))
            for name, values in zip(chunk_router.BIASES, (bias, -bias)):       # the rows are text: the second one is not used
                g.weights[f'blk.3.{name}.bias'] = g.const(values.view('I'))
            x = g.const((rng.standard_normal((rows, 5120), 'f')*0.25).view('I'))
            info, scores = g.empty(rows, 32), g.empty(rows, 384)
            request, back = self.tiles(g, 5*rows)
            parallel._slab(g)
            chunk_matrix.mailbox(g)
            first = len(g.ops)
            chunk_router.route(g, x, info, scores, request)
            self.check('router', g, g.ops[first:], [info, scores, back], read=lambda: [self.read(info), self.read(back)])

    def test_recorded(self):
        rng = np.random.default_rng(20261218)
        passed(rng, (2560, 1024))
        self.streams(rng)
        passed(rng, (384, 5120), (256, 5120), (128, 20480), (128, 5120))
        gates(rng, 128)
        passed(rng, (1, 5120))
        rng.standard_normal(24)
        passed(rng, (24, 20480))
        for name, case in MATRICES.items():
            self.matrix(name, *case, rng)
        rng = np.random.default_rng(20261219)
        self.router(rng)
        self.matrix('n-grams, half', *HALF, rng)
        # Q_a tilizes rows as they come: the same product as of tiles.
        rows, (dims, bits, _) = bf16(rng.standard_normal((2560, 1024), 'f')*0.5), MATRICES['Q_a']
        weights = pages(rng, *dims[:2], bits)
        a = self.matrix('Q_a of tiles', dims, bits, False, rng, inputs=tilized(rows, 5120), weights=weights)
        b = self.matrix('Q_a of rows', dims, bits, False, rng, inputs=[rows], weights=weights, raw_x=True)
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(y, x)

    def test_many_times(self):
        """1,280 times in a row, the same product comes out."""
        rng = np.random.default_rng(31415)
        for name, case in (MATRICES | {'n-grams, half': HALF}).items():
            with mock.patch.object(self, 'WANT', {}):
                self.matrix(name, *case, rng, replays=2 if 'RAPIDTT_SIMULATED' in os.environ else 1280)


if __name__ == '__main__':
    unittest.main()
