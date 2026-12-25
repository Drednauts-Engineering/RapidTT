"""The index of a chunk on one card, 512 rows at once: its matrices, queries and choice against recorded results; its records, keys and tiles against the
programs of the steps, one panel of 32 rows after the other; and the changes of page sizes."""
import gc
import os
from types import SimpleNamespace as NS
import unittest

import numpy as np

from rapidtt.v41 import compressor, index_keys, kv_plan, index_top, executor, chunk_index_keys, parallel, chunk_index_products
from rapidtt.v41.kv_plan import LONG_CONTEXT
from tests.v41_recorded import Recorded

FIRST = 1025            # the first position whose row asks the index of the layers here


def controls(rows, position, rng=None):
    """The controls of rows at one position, with random angles for the rotation."""
    words = np.zeros((rows, 256), 'I')
    words[:, 0] = position
    if rng is not None:
        angles = rng.uniform(-np.pi, np.pi, size=(rows, 32)).astype('f')
        words[:, 80:112], words[:, 112:144] = np.cos(angles).view('I'), np.sin(angles).view('I')
    return words


def context(keys):
    return {'RAPIDTT_ATTN_CONTEXT': LONG_CONTEXT, 'RAPIDTT_ATTN_PREFIX': keys, 'RAPIDTT_KVFMT': 1}


def of_a_block(positions, start, rows):
    """The controls of 512 rows from start on, of which only so many have a token."""
    words = np.vstack([executor.controls(range(start+i, start+i+32), [0]*32, positions) for i in range(0, 512, 32)])
    if rows < 512:
        words[rows:, 1] = 1
        words[rows:, 2:4] = 0
        words[rows-1, 3] = 0
    return words


class Index(Recorded):
    WANT = {
        'queries': 'fd1d5ec3fb90f5fb',
        'queries from a packet': 'fd1d5ec3fb90f5fb',
        'head weights': 'a66561d78ce19c47',
        'keys': '35e16e1777255059',
        'queries of rows that do not ask': 'dbc9967b489d2663',
        'rotation': 'e00a539a68243191',
        'rotation of rows that do not ask': 'd46be67127615c00',
        'rotation, 32 rows': '82b6f2b12e8bda51',
        'choice in a short text': '1c5c8b9668015e05',
    }
    unwritten = 0xcafebabe      # as when the results were recorded: rows that do not ask keep it

    def matrix(self, name, n, k, rows, rng, *, position=4096, packet=False):
        """The keys (chunk_index_keys), or the queries or head weights that four cards share (chunk_index_products)."""
        from rapidtt.v41.chunk_views import Panel
        weight, x = rng.standard_normal((n, k), np.float32)*np.float32(0.1), rng.standard_normal((rows, k), np.float32)*np.float32(0.5)
        if name is None or 'RAPIDTT_SIMULATED' in os.environ:       # a case that is gone. The simulator has no SFPLOADMACRO, which this kernel needs
            return
        self.storage.dev.weight = lambda _: weight
        with self.graph(rows) as g:
            panels, y = rows//32, g.empty(rows, n)
            ys = [Panel(y, i, panels) for i in range(panels)]
            whole = g.const(x.view('I').reshape(rows*k//512, 512) if packet else x.view('I'))
            xs = [whole] if packet else [Panel(whole, i, panels) for i in range(panels)]
            if (n, k) == chunk_index_keys.KEY:
                chunk_index_keys.project(g, f'w_{n}_{k}_{rows}', xs, ys)
            else:
                chunk_index_products.project(g, xs, ys, n, k, first=FIRST, ctrl=g.const(controls(32, position)), weight=g.const(chunk_index_products.pack(weight)), x_page2k=packet)
            self.check(name, g, g.ops, [y])

    def test_recorded(self):
        rng = np.random.default_rng(202604)
        self.matrix('queries', 4096, 1280, 128, rng)
        self.matrix(None, 4096, 1280, 512, rng)
        self.matrix('head weights', 32, 5120, 1024, rng)
        self.matrix(None, 32, 5120, 512, rng)
        self.matrix('keys', 128, 512, 512, rng)
        self.matrix('queries of rows that do not ask', 4096, 1280, 128, rng, position=100)
        self.matrix('queries from a packet', 4096, 1280, 128, np.random.default_rng(202604), packet=True)
        for name, rows, position in ('rotation', 128, 4096), ('rotation of rows that do not ask', 128, 100), ('rotation, 32 rows', 32, 4096):
            with self.graph(rows) as g:
                g.ctrl = g.const(controls(rows, position, rng))
                x = g.const((rng.standard_normal((rows, 4096), np.float32)*np.float32(0.4)).view('I'))
                out = g.empty(rows*32, 128)
                compressor.query(g, x, out, context(LONG_CONTEXT//2), index_start=FIRST)
                self.check(name, g, g.ops, [out])
        with self.graph(128) as g:
            g.ctrl = g.const(controls(128, 2047))
            scores, out = g.const((rng.standard_normal((128, 2048), np.float32)*np.float32(2.0)).view('I')), g.empty(128, 512)
            index_top.top512(g, scores, out, context(LONG_CONTEXT), 'short')
            self.check('choice in a short text', g, g.ops, [out])

    # ---- 512 rows at once, against 16 panels of 32 rows
    def graphs(self, layer, words, order):
        """A graph of 512 rows, and a function for others in the same order, with its buffers."""
        from rapidtt.v41.graph import Graph

        def make(card, rows):
            g = Graph(self.storage, 0, rows, order)
            g.layer, g.panel_views, g.in_panels = layer, True, True
            self.addCleanup(g.close)
            return g
        root = make(0, 512)
        root.panel_shared = root.locals

        def more(card, rows):
            g = make(card, rows)
            g.panel_shared, g.pages = root.locals, root.pages
            return g
        root.ctrl = root.const(words)
        return root, more

    def run_all(self, order):
        for g, i in order:
            run, io, desc = g.ops[i]
            run(io, desc)
        self.tt.synchronize_device(self.card)

    def test_records(self):
        """Also of a block whose last 19 rows have no token: they leave no records and no carries."""
        from rapidtt.v41.chunk_views import Panel
        from rapidtt.v41.chunk_index_four import Wide
        for layer, rows in (2, 512), (2, 493), (20, 512):               # a record of two rows, and one of each row
            with self.subTest(layer=layer, rows=rows):
                rng, spec = np.random.default_rng(202605+layer*10+rows), kv_plan.plan(layer, 32)
                norm = rng.standard_normal((1, 512), np.float32)*np.float32(0.5)+np.float32(1.0)
                self.storage.dev.weight = lambda _: norm
                words = of_a_block(self.storage.context, 4096, rows)
                raw = [rng.standard_normal((64 if spec.paired else 32, 512), np.float32)*np.float32(0.4) for _ in range(16)]
                carried = (rng.standard_normal((17, 1024), np.float32)*np.float32(0.2)).view('I')

                def run(block):
                    order = []
                    root, more = self.graphs(layer, np.tile(words, (8, 1)), order)
                    values = root.const(np.full((6000, spec.value_words), 0x13572468, 'I'))         # enough for these rows
                    wide = root.pages[f'attn.global.{spec.source}'] = Wide(values, spec.capacity, spec.value_words, self.tt.uint32, values.buffer_page_size())
                    partial = root.pages[f'attn.partial.{layer}'] = root.const(carried.copy()) if spec.paired else None
                    groups = [NS(g=more(0, 32)) for _ in range(16)]
                    for i, a in enumerate(groups):
                        a.g.ctrl = Panel(Panel(root.ctrl, 0, 8), i, 16)
                    ys = [root.const(y.view('I')) for y in raw]
                    if block:
                        compressor.compress_block(groups, NS(g=root, block=0, make=more, chunk_ranking=NS(ctrl=root.ctrl)), spec, ys)
                        self.run_all(order)
                        latent = self.read(root.locals['ranking.dsa.latent.blk'])
                        carries = self.read(root.locals['panels.carry.blk']).reshape(16, 24, 1024)[:, :17] if spec.paired else None
                    else:
                        ones = []
                        for a, y in zip(groups, ys, strict=True):
                            ones.append(compressor.compress(a.g, y, wide, spec.config))
                            if spec.paired:                             # what the panel carries on to the next one
                                parallel.copy(a.g, partial, a.g.temp('panels.carry', 17, 1024), width=4096, count=17*4096)
                        self.run_all(order)
                        latent = np.vstack([self.read(t) for t in ones])
                        carries = np.stack([self.read(a.g.locals['panels.carry']) for a in groups]) if spec.paired else None
                    return latent[:rows], self.read(values), self.read(partial) if spec.paired else None, carries
                (want, *all_want, want_carries), (got, *all_got, got_carries) = run(False), run(True)
                np.testing.assert_array_equal(got, want, 'rows')
                for what, a, b in zip(('records', 'pairs'), all_want, all_got, strict=True):
                    np.testing.assert_array_equal(b, a, what)
                for row in range(0, rows, 2) if spec.paired else ():        # an even row carries its half on
                    place = row//32, int(words[row, 0])//2 % 17
                    np.testing.assert_array_equal(got_carries[place], want_carries[place], f'carry of row {row}')

    def test_keys_and_their_tiles(self):
        """Also of a block whose last 19 rows have no token: a panel that is not full has the keys that are there."""
        from rapidtt.v41.chunk_views import Panel
        from rapidtt.v41.chunk_index_four import Wide
        for layer, rows in (2, 512), (2, 493), (20, 512):
            with self.subTest(layer=layer, rows=rows):
                rng, spec = np.random.default_rng(202615+layer*10+rows), kv_plan.plan(layer, 32)
                norm = rng.standard_normal((1, 128), np.float32)*np.float32(0.5)+np.float32(1.0)
                self.storage.dev.weight = lambda _: norm
                words = of_a_block(self.storage.context, 4096, rows)
                projected = [rng.standard_normal((32, 128), np.float32)*np.float32(0.4) for _ in range(16)]

                def run(size):
                    """In parts of so many panels."""
                    order = []
                    root, more = self.graphs(layer, words, order)
                    keys = root.const(np.zeros((spec.key_rows, spec.key_words), 'I'))
                    tiles = root.const(np.full((2048, kv_plan.BFP8_TILE//4), 0x12345678, 'I'))
                    wide = Wide(tiles, *spec.tiles_shape, self.tt.uint32, tiles.buffer_page_size())
                    ys = [root.const(y.view('I')) for y in projected]
                    for part in range(16//size):
                        g = more(0, 32*size)
                        g.ctrl = Panel(root.ctrl, part, 16//size)
                        if size == 1:
                            compressor.key(g, ys[part], keys, spec.key_config)
                        else:
                            compressor.key_block(g, ys[size*part:size*(part+1)], keys, spec.key_config)
                        index_keys.append(g, keys, wide, spec.key_config)
                    self.run_all(order)
                    return self.read(keys), self.read(tiles)
                (want, want_tiles), (got, got_tiles) = run(1), run(16 if spec.paired else 8)            # the ring has room for 256 new keys
                np.testing.assert_array_equal(got, want, 'keys')
                full, rest = divmod((4096+rows)//(2 if spec.paired else 1), 32) if rows < 512 else (len(want_tiles)//4, 0)
                np.testing.assert_array_equal(got_tiles[:4*full], want_tiles[:4*full], 'tiles')
                for tile in range(4*full, 4*full+4) if rest else ():        # BFP8_B: 64 bytes of exponents, then four faces of 16 rows
                    a, b = (t[tile].view('u1') for t in (want_tiles, got_tiles))
                    faces = [(2*(r//16)+side, r % 16) for r in range(rest) for side in (0, 1)]
                    self.assertTrue(all(a[16*f+r] == b[16*f+r] for f, r in faces), 'exponents')
                    self.assertTrue(all((a[64+256*f+16*r:][:16] == b[64+256*f+16*r:][:16]).all() for f, r in faces), 'mantissas')

    # ---- a plane with other pages, on both NoCs
    def test_pages(self):
        from rapidtt.v41.chunk_views import Panel
        rng = np.random.default_rng(202604)

        def case(name, source, shape, build, want):
            with self.subTest(name), self.graph(512) as g:
                rows = rng.integers(0, 1 << 32, size=source, dtype='I')
                x, out = g.const(rows), g.empty(*shape)
                build(g, x, out)
                got, = self.check(name, g, g.ops, [out])
                want = want(rows)
                np.testing.assert_array_equal(got[:len(want)], want)
        case('three quarters of the queries', (512, 1280), (960, 512), lambda g, x, y: chunk_index_products._repage_1k(g, Panel(x, 1, 4), y, total_bytes=960*2048),
             lambda rows: rows[128:].reshape(960, 512))
        case('head weights to 2 KiB', (4096, 32), (256, 512),
             lambda g, x, y: chunk_index_products._repage_128_2k(g, Panel(x, 0, 4), Panel(y, 0, 4), pages=64, unpack=False), lambda rows: rows[:1024].reshape(64, 512))
        case('and back', (256, 512), (4096, 32), lambda g, x, y: chunk_index_products._repage_128_2k(g, x, y, pages=256, unpack=True),
             lambda rows: rows.reshape(4096, 32))


if __name__ == '__main__':
    unittest.main()
