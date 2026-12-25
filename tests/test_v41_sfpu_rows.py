"""Products of up to eight rows with an FP32 matrix (rapidtt/v41/sfpu_products.py): every kernel gives the same bits.

    tools/sim 1 -m unittest tests.test_v41_sfpu_rows.Exact
    bin/rapidtt python -m tests.on_cards tests.test_v41_sfpu_rows.Time.test_all                      # how long each takes, for every matrix of V4.1
    bin/rapidtt python -m tools.measure --cards 1 --test tests.test_v41_sfpu_rows.Time.test_where    # and in which lines, for the largest one
"""
from collections import defaultdict
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.v41 import kv_plan, sfpu_products
from rapidtt.v41.executor import controls
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.weight_stream import host_u32
from tests import on_cards
from tools import measure

FIRST = 512         # position from which on the queries of the index count
# Outputs and inputs: the queries of the index, the weights of its heads, its keys, the gates and the router of the draft.
SHAPES = {'queries': (4096, 1280), 'heads': (32, 5120), 'keys': (128, 512), 'gates': (24, 20480), 'router': (128, 5120)}


def reference(w, x):
    """Every eighth input has a sum of its own, in the order of the inputs. Then these are added from left to right. All products are rounded."""
    lanes = np.zeros((len(x), len(w), 8), 'f')
    for k in range(0, x.shape[1], 8):
        np.add(lanes, np.multiply(x[:, None, k:k+8], w[None, :, k:k+8]), out=lanes)
    out = np.zeros(lanes.shape[:2], 'f')
    for lane in range(8):
        np.add(out, lanes[:, :, lane], out=out)
    return out


def matrix(outputs, inputs, seed=3):
    """Random numbers, and rows that show a wrong order: big numbers that cancel, and small ones that are lost between them."""
    w = np.random.default_rng(seed).standard_normal((outputs, inputs), dtype='f')
    w[:8] = 0
    w[0, np.arange(5)*256 % inputs + np.arange(5)*256//inputs*8] = [2**25, 1, -2**25, 1, 1]
    for j in range(5):
        w[1+j, j:j+4] = [2**25, 1, -2**25, 1]
    w[6, [0, 8]], w[7, [5, inputs-3]] = [-1, 1-2**-23], [3, 4]          # with 1 + 2^-23 a product that is rounded cancels the -1
    return w


class Case(unittest.TestCase):
    def setUp(self):
        self.cards = on_cards.cards(trace_bytes=32 << 20)
        self.addCleanup(self.cards.close)
        self.matrices = {}
        self.storage = Storage(NS(tt=self.cards.tt, cards=[self.cards.mesh], weight=self.matrices.__getitem__), 0, kv_plan.SLOTS)
        self.addCleanup(self.storage.close)
        sfpu_products._mailbox(Graph(self.storage, 0, 1, []), self.cards.grid)         # as in an engine: before any trace
        on_cards.soil(self.cards)

    def put(self, t, data):
        self.cards.tt.copy_host_to_device_tensor(host_u32(self.cards.tt, np.ascontiguousarray(data).view('<u4')), t)

    def made(self, kernel, rows, w, at=None):
        """A graph with the product, its input and its results. at: the position of the first row, of a query that may end early."""
        name = f'blk.2.indexer.{"attn_q_b" if w.shape[1] == 1280 else "proj"}.weight'
        if self.matrices.get(name) is not w:
            self.matrices[name] = w
            self.storage.fixed[0].pop(('vector', name), None)
        g = Graph(self.storage, 0, rows, [])
        self.addCleanup(g.close)
        g.layer = 2
        x, y = g.empty(rows, w.shape[1]), g.empty(rows, -(-len(w)//16)*16)
        if at is not None:
            self.put(g.ctrl, controls(list(range(at, at+rows)), [0]*rows, kv_plan.LONG_CONTEXT))
        with patch.object(sfpu_products, 'choose', lambda operation, **case: kernel):
            sfpu_products.vector(g, x, name, y, *w.shape, index_start=FIRST if at is not None else None)
        return g, x, y

    def run_it(self, g):
        for fn, tensors, desc in g.ops:
            fn(tensors, desc)

    def check(self, kernel, w, data, at=None, computes=True):
        rows = len(data)
        g, x, y = self.made(kernel, rows, w, at)
        self.put(x, data)
        self.put(y, np.full(tuple(y.shape), 7, '<u4'))
        self.run_it(g)
        want = np.full(tuple(y.shape), 0 if computes else 7, '<u4')
        if computes:
            want[:, :len(w)] = reference(w, data).view('<u4')
        np.testing.assert_array_equal(y.cpu().to_numpy(), want)


def inputs(rows, k, seed=5):
    x = np.random.default_rng(seed+rows).standard_normal((rows, k), dtype='f')
    x[:, :8] = 1
    x[:, np.arange(5)*256 % k + np.arange(5)*256//k*8] = 1
    x[0, 8] = 1+2**-23
    return x


class Exact(Case):
    def test_once(self):
        """A quarter of the queries of the index, two or three strips for a core, and fewer strips than cores."""
        for shape in (1024, 1280), (128, 5120):
            w = matrix(*shape)
            for rows in (1, 3, 4, 6, 8) if shape[0] > 128 else (5, 8):
                with self.subTest(shape=shape, rows=rows):
                    self.check('once', w, inputs(rows, shape[1]))

    def test_grid(self):
        for name, rows in ('heads', 8), ('heads', 3), ('gates', 2):
            with self.subTest(name, rows=rows):
                w = matrix(*SHAPES[name])
                self.check('grid', w, inputs(rows, w.shape[1]))

    def test_nothing_to_rank(self):
        """The rows of one text before the first position that ranks: the cores end early, and the results stay as they were."""
        for kernel, shape in ('once', (512, 1280)), ('grid', (32, 5120)), ('panels', (32, 5120)):
            w = matrix(*shape)
            for at, computes in (FIRST-3, True), (FIRST-6, False):
                with self.subTest(kernel, at=at):
                    self.check(kernel, w, inputs(6, shape[1]), at, computes)


@unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'the simulator tells no time')
class Time(Case):
    def test_all(self):
        """The same bits from all kernels, and the time of each."""
        took = defaultdict(dict)
        for name, shape in SHAPES.items():
            w = matrix(*shape)
            for rows in dict(queries=(1, 4, 6, 8), gates=(3, 8), router=(3, 8)).get(name, (1, 8)):
                data, got = inputs(rows, shape[1]), {}
                for kernel in ['once', 'panels'] + ['grid']*(shape[0] <= 40):
                    g, x, y = self.made(kernel, rows, w)
                    self.put(x, data)
                    step = measure.program(self.cards, f'{name}, {rows} rows, {kernel}', lambda: self.run_it(g), times=200, reads=4*w.size)
                    got[kernel] = y.cpu().to_numpy()[:, :len(w)].copy()
                    took[name, rows][kernel] = round(getattr(step, 'wall', 0), 1)
                    g.close()
                for kernel, words in got.items():
                    with self.subTest(name, rows=rows, kernel=kernel):
                        np.testing.assert_array_equal(words, reference(w, data).view('<u4'))
                print(name, rows, took[name, rows], flush=True)

    def test_where(self):
        w = matrix(*SHAPES['queries'])
        for rows in 1, 6, 8:
            g, x, y = self.made('once', rows, w)
            data = inputs(rows, w.shape[1])
            self.put(x, data)
            measure.program(self.cards, f'queries, {rows} rows', lambda: self.run_it(g), times=200, reads=4*w.size)
            np.testing.assert_array_equal(y.cpu().to_numpy(), reference(w, data).view('<u4'))
            g.close()


if __name__ == '__main__':
    unittest.main()
