"""The fused attention (rapidtt/v41/attention_heads.py), one launch per card or per part, gives the bits of the separate launches.

    tools/sim 1 -m unittest tests.test_v41_attention_heads.Same
    bin/rapidtt python -m tests.on_cards tests.test_v41_attention_heads.Time                         # both on the real weights' shapes, and their time
"""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.spec import LAYOUT
from rapidtt.spec.kernels import KERNELS, Kernel
from rapidtt.v41 import kv_plan, parallel
from rapidtt.v41.executor import controls
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.kv_plan import LONG_CONTEXT, plan
from rapidtt.v41.weight_stream import host_u32, tile_m
from tests import kv_formats
from tests import on_cards
from tests.v41_graph import execute
from tools import measure

RECORDS, SHORT = 1024, 32768                        # of a slot, and the positions of each if there are eight
MOST = 8 if parallel.PARTS == 1 else 6                    # rows


def room(tiles):
    return -(-tiles//220)


# Pages of every core in parallel._slab(): the queries, 128 tiles of 2 KiB for each part, and the results. See kernels/v41_attention_slab.hpp.
QUERIES = 24
RESULTS = QUERIES+room(128*parallel.PARTS)+max(room(160*parallel.PARTS), 2)


class Case(unittest.TestCase):
    slots = 1
    rank = 0

    def setUp(self):
        before = kv_plan.SLOTS, kv_plan.SLOT_CONTEXT
        self.addCleanup(lambda: kv_plan.configure(*before))
        kv_plan.configure(*((self.slots, SHORT) if self.slots > 1 else (1, LONG_CONTEXT)))
        self.cards = on_cards.cards(trace_bytes=32 << 20)
        self.addCleanup(self.cards.close)
        tt, self.rng = self.cards.tt, np.random.default_rng(51215)
        self.sinks = self.rng.standard_normal(64, 'f')*np.float32(.1)
        self.sinks[:2] = 25, -95                    # the exponential of one underflows, that of the other saturates
        dev = NS(tt=tt, cards=[self.cards.mesh]*LAYOUT.cards, weight=lambda name: self.sinks)
        self.storage = Storage(dev, self.rank, self.slots)
        self.addCleanup(self.storage.close)
        # Records and windows, others for every slot
        g = Graph(self.storage, 0, 8, [])
        self.addCleanup(g.close)
        spec = plan(2, 8)
        self.records = g.cache('attn.global.2', self.slots*spec.slot_capacity, spec.value_words)
        self.window = g.cache('attn.window.2', self.slots*160, 512)
        for s in range(self.slots):
            records = kv_formats.encode(self.rng.standard_normal((RECORDS, 512), 'f')*np.float32(.25))
            parallel.slice_copy(g, g.const(records), self.records, pages=RECORDS, dest=s*spec.slot_capacity)
        self.put(self.window, kv_formats.official_fp8(self.rng.standard_normal((self.slots*160, 512), 'f')*np.float32(.25)))
        execute(g)
        self.slab = parallel._slab(g)
        self.start = (self.rng.standard_normal((110, parallel.SLAB_PAGES, 1024), 'f')*np.float32(.1)).view('I')
        self.chosen = np.stack([np.sort(self.rng.choice(RECORDS, 512, replace=False)) for _ in range(8)]).astype('I')
        self.coeffs = self.rng.uniform(-.5, .5, (8, 128)).astype('f')

    def put(self, tensor, words):
        self.cards.tt.copy_host_to_device_tensor(host_u32(self.cards.tt, np.ascontiguousarray(words).view('I')), tensor)

    def graph(self, layer, positions, slots=None, holes=None):
        rows = len(positions)
        g = Graph(self.storage, 0, rows, [])
        self.addCleanup(g.close)
        g.layer, g.spec = layer, plan(layer, rows)
        ctrl = np.stack([controls([p], [0], LONG_CONTEXT)[0] for p in positions])
        ctrl[:, 1], ctrl[:, 4] = slots or 0, holes or 0
        g.ctrl = g.const(ctrl)
        g.args = g.const(self.coeffs[:rows]), self.window, [self.records, g.const(self.chosen[:rows])] if layer else []
        g.out = g.buffer('test.out', 2*rows, 4096, self.cards.tt.bfloat16)
        return g

    def heads(self, g, kernel, reuse=False):
        """The programs of the heads. reuse: with the records that the layer before has left."""
        g.ops.clear()
        with patch.dict(KERNELS, {'attention.heads': (Kernel(kernel),)}):
            parallel._local_heads(g, g.spec, *g.args, reuse, g.out)
        return g


class Same(Case):
    def check(self, label, layer, positions, slots=None, holes=None):
        rows = len(positions)
        slots = slots or [0]*rows
        g = self.graph(layer, positions, slots, holes)

        def run(kernel, reuse, words):
            self.heads(g, kernel, reuse)
            self.put(self.slab, words.reshape(-1, 1024))
            execute(g)
            return self.slab.cpu().to_numpy().reshape(self.start.shape).copy()
        shape, m = (110, parallel.SLAB_PAGES, 2, 512), tile_m(rows)
        i = (128*np.arange(parallel.PARTS)[:, None]+np.arange(16*rows)).ravel()
        queries = i % 110, QUERIES+i//220, i//110 % 2   # tiles of 512 words
        i = np.arange(4*m*parallel.PARTS)
        results = i % 110, RESULTS+i//110               # pages: faces of m rows with 8 words
        want = run('parts', False, self.start)
        marked = self.start.copy()
        for reuse in (False, True) if layer else (False,):
            with self.subTest(label, rows=rows, reuse=reuse):
                if reuse:
                    marked = got.copy()                 # with the records of the first run
                marked.reshape(shape)[queries] = 0xDEAD0012
                marked[results] = 0xDEAD0013
                got = run('crush', reuse, marked)
                if parallel.PARTS == 1 or rows > 6:          # one piece per launch: only the last one's rotated queries remain
                    np.testing.assert_array_equal(*(x.reshape(shape)[queries][:16*rows] for x in (got, want)))
                # No program touches a row of an invalid slot, and the rows behind the last one are zeros.
                a, b = (x[results].reshape(len(i), 128//m, m, 8) for x in (got, want))
                for r in range(m):
                    if slots[min(r, rows-1)] < self.slots:
                        np.testing.assert_array_equal(a[:, :, r], b[:, :, r], f'row {r}')
                        self.assertFalse((a[:, :, r] == 0xDEAD0013).all())
                    else:
                        self.assertTrue((a[:, :, r] == 0xDEAD0013).all())

    def test_one_slot(self):
        """Every number of panels that have keys, tree rows with holes, a row of an invalid slot, and a layer without records."""
        invalid = [0, 35, 127, 492, 494, 495, 639, 700], [0, 0, 1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 1, 0, 3]
        for rows in (6, 7, 8) if MOST == 8 else (3, 4, 5, 6):
            self.check('an invalid slot', 2, *(x[:rows] for x in invalid))
        # 1, 4, 8, 13, 14, 18, 19 and 20 panels
        for first in 5, 113, 245, 405, 437, 563, 597, 8190:
            self.check(f'from {first} on', 2, list(range(first, first+MOST)))
        self.check('holes', 2, list(range(8190, 8190+MOST)), None, [0, 0, 0, 1, 2, 3, 0, 1][:MOST])
        self.check('no records', 0, list(range(117, 117+MOST)))
        for rows in 1, 2, 3:
            for first in 5, 597, 8190:
                self.check(f'from {first} on', 2, list(range(first, first+rows)))
            self.check('no records', 0, list(range(117, 117+rows)))


class SameSlots(Same):
    """The texts of several people."""
    slots = 8
    rank = LAYOUT.ranks-1             # together 1x2 and 2x1 check all four ranges of sinks
    test_one_slot = None

    def test_launches(self):
        """Without forcing the choice: split ordinary layers only on two cards."""
        for rows in 7, 8:
            for layer in 0, 2, 3:
                g = self.graph(layer, [159]*rows, list(range(rows)))
                parallel._local_heads(g, g.spec, *g.args, layer == 3, g.out)
                launches = 1 if parallel.PARTS == 1 else 2 if parallel.PARTS == 2 and layer != 2 else 5*parallel.PARTS
                self.assertEqual(len(g.ops), 1 + launches + (layer == 2))  # plus KV decode at the selector

    def test_grouped_windows(self):
        slots = [3, 7, 1, 4, 0, 5, 6, 2]
        self.check('eight full windows', 3, [159]*8, slots)
        self.check('eight, mixed ring offsets', 2, [127, 638, 639, 98, 160, 8190, 96, 640], slots, [0, 1, 0, 2, 31, 0, 0, 4])
        self.check('eight, one with too few panels', 2, [8190, 639, 160, 159, 654, 1, 250, 78], slots)
        self.check('eight without records', 0, [159, 167, 171, 671, 127, 128, 160, 319], slots)

    def test_several_slots(self):
        def runs(*texts):
            return [p+i for p, _, n in texts for i in range(n)], [s for _, s, n in texts for _ in range(n)]
        self.check('one text', 2, *runs((490, 3, 8)))
        # Non-adjacent rows share one cached window. Include pages on either side of the wrap and beyond a hole.
        self.check('scattered slots', 2, [9, 157, 4, 159, 5, 160, 165, 199], [8, 3, 0, 3, 0, 3, 3, 2], [0, 0, 0, 1, 0, 0, 4, 31])
        self.check('two', 2, *runs((8190, 5, 4), (124, 0, 4)))
        self.check('four', 2, *runs((1000, 7, 2), (0, 1, 2), (SHORT-2, 2, 2), (639, 6, 2)))
        self.check('eight, one invalid', 2, *runs((1500, 1, 1), (0, 0, 1), (300, 8, 1), (127, 7, 1), (5000, 3, 1), (639, 2, 1), (90, 4, 1), (2047, 5, 1)))
        self.check('seven', 2, *runs((1500, 1, 1), (0, 0, 1), (300, 6, 1), (127, 7, 1), (5000, 3, 1), (639, 2, 1), (90, 4, 1)))
        self.check('no records', 0, *runs((8190, 5, 4), (124, 0, 4)))


class Stages(Case):
    """One set of stamps per shape, on a single card. Each core's clock relative to its first kernel, at 1350 MHz."""
    slots = 8

    @unittest.skipUnless(parallel.PARTS == 1, 'the heads of one of four cards')
    def test_stages(self):
        self.stages(((8, 1), (4, 2), (1, 6)), (False, True))

    @unittest.skipIf(parallel.PARTS == 4, 'one card keeps the separate launches')
    def test_windows(self):
        self.stages(((8, 1),), (True,))

    def stages(self, shapes, reuse_cases):
        from rapidtt.v41.attention_heads import attention
        from rapidtt.nn.rows import everywhere
        tables = [everywhere(self.cards, 5*32) for _ in range(parallel.PARTS)]

        def stamped(g, slab, sinks, config, coeffs, window, panels, piece):
            config = dict(config, RAPIDTT_CRUSH_STAMPS=tables[piece].buffer_address())
            return attention(g, slab, sinks, config, coeffs, window, panels, piece)
        self.put(self.slab, self.start.reshape(-1, 1024))
        for first in 159, 8190:
            for people, rows in shapes:
                g = self.graph(3, list(range(first, first+rows))*people, np.repeat(np.arange(people), rows).tolist())
                for reuse in reuse_cases:
                    for table in tables:
                        self.put(table, np.zeros((110, 5*32), 'I'))
                    g.ops.clear()
                    with patch('rapidtt.v41.attention_heads.attention', stamped):
                        parallel._local_heads(g, g.spec, *g.args, reuse, g.out)
                        execute(g)
                    for piece, table in enumerate(tables):
                        log = table.cpu().to_numpy().reshape(110, 5, 32)
                        self.show(f'{people} x {rows} from {first}, reuse={reuse}, piece={piece}', log)

    def show(self, name, log):
        if not log.any():             # tools/sim 0 only compiles
            return
        self.assertTrue(log[:, :, 0].all())
        times = (log-log[:, :1, :1]).view('i').astype(float)
        times -= times[:, :, 0].min(1)[:, None, None]
        us = np.where(log, times/1350, np.nan)
        last = np.nanargmax(us)//(5*32)
        print(f'### {name}, last: {last}, {np.nanmax(us):.2f} us', flush=True)
        for i, risc in enumerate(('NCRISC', 'BRISC', 'unpack', 'math', 'pack')):
            active = np.flatnonzero(log[:, i].any(0))
            for key, at in (('last', us[last, i]), ('median', np.nanmedian(us[:, i, active], 0)), ('max', np.nanmax(us[:, i, active], 0))):
                values = at[active] if key == 'last' else at
                print(risc, key, ' '.join(f'{k}:{x:.2f}' for k, x in zip(active, values) if np.isfinite(x)))


class Time(Case):
    """Of all launches of a layer, both ways."""
    def test_time(self):
        took = {}
        for text, first in ('short', 100), ('long', 8190):
            for rows in 1, 3, 6, 8:
                if rows > MOST:
                    continue
                g = self.graph(2, list(range(first, first+rows)))
                for reuse in False, True:
                    for kernel in 'parts', 'crush':
                        self.heads(g, kernel, reuse)
                        step = measure.program(self.cards, f'{text}, {rows} rows, {kernel}{", records of the layer before"*reuse}', lambda: execute_all(g))
                        took[text, rows, reuse, kernel] = getattr(step, 'wall', None)
        print(took)


def execute_all(g):
    for fn, tensors, desc in g.ops:
        fn(tensors, desc)


if __name__ == '__main__':
    unittest.main()
