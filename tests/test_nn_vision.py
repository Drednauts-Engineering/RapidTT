"""The encoder of images on real TT-NN against the reference: small ones of every release on simulated cards and on real ones, one of them in
an engine, and on real cards how long the whole takes. bin/rapidtt python -m tests.on_cards tests.test_nn_vision"""
from collections import defaultdict
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt import image_rows, vision
from rapidtt.engine import Sequence, complete
from rapidtt.images import CELL, Grid, plan
from rapidtt.link import Alone
from rapidtt.nn import patches
from rapidtt.nn.engine import Chunks, StepEngine
from rapidtt.nn.weights import Weights, Writer
from rapidtt.spec import MACHINE
from tests import nn_small
from tests.on_cards import cards, once
from tests.test_vision import SMALL, described, distance, encoder, picture, shared
from tests.vision_reference import Reference, Release, widen
from tools import measure
from tools.convert.vision import convert

SIMULATED = 'RAPIDTT_SIMULATED' in os.environ


class Cards(unittest.TestCase):
    def setUp(self):
        self.cards = cards(trace_bytes=32 << 20)
        self.addCleanup(self.cards.close)

    def others(self, mib):
        """Record what others compute: it writes to the free memory where the next operations put their results, so many MiB of the DRAM, and to
        some of the L1. Returns what runs it. Before that the gaps in the DRAM are filled, or some results would find room where nobody writes."""
        tt, mesh = self.cards.tt, self.cards.mesh
        wide, small = kept = [self.cards.put(np.full((1, 1, 64*n, 8192), 7, 'f'), tt.bfloat16) for n in (mib, 1)]  # 1 MiB for each 64 rows

        def room(tiles):
            """So many in each of the 8 banks."""
            return tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((1, 1, 32*tiles, 256)), tt.bfloat16, tt.TILE_LAYOUT,
                                                              buffer_type=tt.BufferType.DRAM), mesh)
        behind = room(64*mib).buffer_address()
        for tiles in (512, 64, 8, 1):
            while (t := room(tiles)).buffer_address() < behind:
                kept.append(t)
        del t

        def write():
            return tt.clone(wide), tt.clone(small, memory_config=tt.L1_MEMORY_CONFIG)
        write()                                             # a recording cannot send new programs to the cards
        trace = tt.begin_trace_capture(mesh, cq_id=0)
        address = write()[0].buffer_address()
        tt.end_trace_capture(mesh, trace, cq_id=0)
        self.assertEqual((address, room(1).buffer_address()), (behind, behind))
        self.addCleanup(tt.release_trace, mesh, trace)
        self.addCleanup(kept.clear)
        return lambda: tt.execute_trace(mesh, trace, cq_id=0, blocking=False)

    def compare(self, kind, sizes, *grids, careful=(), **options):
        """careful: layers with the attention of TT-NN."""
        with encoder(kind, self.cards, sizes, **options) as (e, v, release):
            e.careful = set(careful)
            # The engine of DeepSeek V4.1 leaves some memory alone.
            others = (lambda: None) if kind == 'deepseek' else self.others(8 if SIMULATED else 512)
            programs = self.cards.mesh.num_program_cache_entries()
            for grid in grids:
                pixels = picture(grid)
                rows = widen(shared(e.rows(grid, pixels), others)[grid.kinds() == CELL])
                want, rounded = (Reference(release, v, rounded=r)(pixels) for r in (False, True))
                off, own = distance(rows, want), distance(rounded, want)
                print(f'{kind} on {self.cards.n}, {grid}: off by {np.median(off):.4f}, at most {off.max():.4f}, the release by '
                      f'{np.median(own):.4f}', flush=True)
                self.assertLess(off.max(), .1)
            if not careful:
                self.assertEqual(self.cards.mesh.num_program_cache_entries(), programs)     # a new one would stop everybody to be compiled


@once
class Small(Cards):
    """Two layers with random weights."""
    def check(self, kind, *grids, **options):
        n = self.cards.n
        self.compare(kind, {96*n: 9, 192*n: 90}, *grids, **options)

    def test_deepseek(self):
        if self.cards.n > 1:
            self.skipTest('it runs on the leaf')
        self.compare('deepseek', {96: 9, 192: 90}, Grid(5, 7), Grid(9, 9), Grid(10, 16))

    def test_qwen4(self):
        self.check('qwen', Grid(2, 4), Grid(4, 14), Grid(10, 18))

    def test_mistral(self):
        self.check('mistral', Grid(2, 4), Grid(4, 14), Grid(10, 18))

    def test_glimmer(self):
        """Two windows, the one at the end with less than a tile and with more, a single one, and three."""
        self.check('muse', Grid(18, 10), Grid(8, 22), Grid(8, 10), Grid(4, 40))

    def test_late(self):
        """One of two hosts comes seconds later than the other one to its encoder, and again to its weights."""
        if self.cards.hosts == 1:
            self.skipTest('one host')
        stream = patches.Stream
        for late in range(2):
            def wait(*given, seconds=.4*(self.cards.rank == late)):
                time.sleep(seconds)
                return stream(*given)
            with patch.object(patches, 'Stream', wait):
                time.sleep(2*(self.cards.rank == late))
                self.check('qwen', Grid(4, 14))

    def test_careful(self):
        """What a layer gets whose scores were too large, in windows and in the whole image, with room between the patches of the cards."""
        self.check('muse', Grid(18, 10), Grid(4, 40), careful=(0, 1))


class Seeing(nn_small.Small):
    """That Net with images: what a chunk leaves to the steps is the sum of the embeddings of all its rows."""
    widths, chunks, block = (8,), (64,), 0

    def __init__(self, cards, weights, state):
        from rapidtt.nn.embed import Embed
        super().__init__(cards, weights, state)
        self.embed = Embed(cards, weights)

    def look(self, index, table):
        return super().look(index, table) if index.shape[-1] == 8 else self.tt.typecast(self.embed.chunk(index, self.given), self.tt.float32)

    def prefill(self, rows):
        self.given = rows.given
        return super().prefill(rows)


@once
class InAnEngine(Cards):
    def test_others_go_on(self):
        """StepEngine with the encoder of a converted set. Between the pieces of an image another sequence gets its steps. Both get what they
        would get alone, and the chunk gets the rows of the image."""
        hidden, folder = nn_small.HIDDEN, Path(self.enterContext(tempfile.TemporaryDirectory()))
        sizes = {96*self.cards.n: 9, 192*self.cards.n: 90}
        v = self.enterContext(described('qwen', self.cards.n, sizes, projection=((1152, 'gelu'), (hidden, None))))
        release, w = Release.random(v, hidden), Writer(folder/'standard', {})
        w.add('embed', Seeing.tokens, 'bf16')
        w.close()
        convert(folder/vision.Converted.name, v, release, {})
        self.enterContext(patch.multiple(vision.Converted, hidden=hidden, tokens=v.tokens))
        self.enterContext(patch.object(image_rows, 'FIRST', first := Seeing.vocab))
        e = StepEngine(self.cards, Alone(), Seeing, Weights(folder/'standard'), slots=2, pool_tokens=1 << 14, encoder=vision.Converted)
        self.addCleanup(e.close)
        self.assertEqual(e.image_tokens, v.tokens)
        rng, grid, s, other = np.random.default_rng(1), Grid(10, 18), Sequence(), Sequence()
        pixels, prompt = picture(grid), [5, 6, 7, *grid.ids(first+40), 8, 9]
        e.reserve([s, other])
        for q in (s, other):
            e.paged_kv.allocate_for_slot(e.slots[q], 256)
        e.add_image(first+40, grid, pixels)

        def step(q, left):
            tokens = rng.integers(0, first, 8).tolist()
            got = e.run([q], [tokens], True, full=True)
            np.testing.assert_allclose(got, np.stack([Seeing.expect(t, e.slots[q], left) for t in tokens]), atol=.5)
        before = [3, 1, 4]
        complete(Chunks(e).run_chunk(before, 0, len(before), slot=e.slots[other]))
        other.tokens.extend(before)
        left = Seeing.expect_left(before, 64)
        pieces = [step(other, left) for ms in e.encode_image(prompt)]
        self.assertEqual(len(pieces), v.layers+2)
        rows = e.images.ready[first+40]
        np.testing.assert_array_equal(rows, complete(e.images.encoder.rows(grid, pixels)))
        off = distance(widen(rows), Reference(release, v, rounded=False)(pixels))
        print(f'in an engine on {self.cards.n}: {len(pieces)} pieces, off by {np.median(off):.4f}, at most {off.max():.4f}', flush=True)
        self.assertLess(off.max(), .1)
        for ms in Chunks(e).run_chunk(prompt, 0, len(prompt), slot=e.slots[s]):
            step(other, left)
        s.tokens.extend(prompt)
        embedded = np.concatenate([Seeing.tokens[prompt[:3]], widen(rows), Seeing.tokens[[*prompt[-2:], *[0]*(64-len(prompt))]]])
        step(s, embedded.sum(0)/256)


def full(size, merge):
    """The image with the most patches for so many rows, not longer than twice its width."""
    each = [Grid(r, size//r//merge*merge) for r in range(merge, int(size**.5)+1, merge) if size//r <= 2*r+merge]
    return max(each, key=lambda grid: grid.rows*grid.columns)


class Released(Cards):
    """The encoders of the releases, each in one test, for its weights take a while: what it computes, how long images take, and where the time of a
    common one goes.

        bin/rapidtt python -m tools.measure --passes time,lines --cards 2 --name image --test tests.test_nn_vision.Released

    Where the weights are on a host (MACHINE.weights), the folder of a model has the set of vision.Converted, made by tools/convert/vision.py, and in
    vision-answers.npz three pictures with what tests/vision_reference.py computes of them: `rows` exactly, `bf16` rounded wherever the release
    rounds, and of the first picture `states`, the patches before the first layer and after each one."""
    def test_qwen4(self):
        self.release('qwen')

    def test_mistral(self):
        self.release('mistral')

    def test_flash(self):
        """The other release of Mistral 5. Its encoder is as large as that of Nano, and gives wider rows."""
        with patch.dict(SMALL, mistral=('mistral-5-flash', SMALL['mistral'][1])):
            self.release('mistral')

    def test_glimmer(self):
        self.release('muse')

    def release(self, kind):
        v, e, answers = self.encoder(kind)
        far = self.answers(kind, e, answers) if measure.PASS == 'time' else []
        if measure.PASS == 'time':
            self.again(kind, e, answers)
        pixels = picture(grid := plan(1024, 1024))
        measure.step(self.cards, f'{SMALL[kind][0]}: image of 1024x1024', lambda: complete(e.rows(grid, pixels)), times=8, warm=2)
        if measure.PASS == 'time':
            if self.cards.n == 1:
                self.layers(v, e, answers)
            self.times(kind, v, e)              # last: behind the largest images a card computes slower for seconds (docs/measure.md)
        self.assertEqual(far, [])

    def encoder(self, kind):
        folder, n, start, each = MACHINE.weights/SMALL[kind][0], self.cards.n, time.monotonic(), []
        if not (folder/vision.Converted.name).exists():
            self.skipTest(f'no {folder}/{vision.Converted.name}')
        sizes = vision.SIZES[kind, n]
        v = self.enterContext(described(kind, n, sizes, small=False, layers=None))
        if measure.PASS != 'time':                          # that of the one image is enough
            size = n*vision.Encoder.room(SimpleNamespace(sizes=sizes), vision.order(plan(1024, 1024), n)[2])
            vision.SIZES[kind, n] = {size: sizes[size]}

        def first(work):
            begun = time.monotonic()
            complete(work)
            each.append(time.monotonic()-begun)
        with patch.object(vision, 'complete', first):
            e = vision.Converted(self.cards, SimpleNamespace(folder=folder/'standard'))
        self.addCleanup(e.close)
        print(f'\n{kind} on {n}: ready in {time.monotonic()-start:.1f} s, of these {sum(each):.1f} for the programs of {len(e.sizes)} sizes, '
              f'{self.cards.mesh.num_program_cache_entries()} programs: {", ".join(f"{t:.2f}" for t in each)}', flush=True)
        return v, e, np.load(folder/'vision-answers.npz')

    def answers(self, kind, e, answers):
        """The pictures whose rows are farther off than they should be."""
        known, far, programs = set(e.careful), [], self.cards.mesh.num_program_cache_entries()
        for name in ('text', 'photo', 'large'):
            grid = Grid(*answers[name+' grid'].tolist())
            rows = widen(complete(e.rows(grid, answers[name+' pixels'])))
            off, own = (distance(r, answers[name+' rows']) for r in (rows, answers[name+' bf16']))
            print(f'{kind} on {self.cards.n}, {name}, {grid.rows}x{grid.columns}: off by {np.median(off):.4f}, one row of 20 by {np.quantile(off, .95):.3f}, at most '
                  f'{off.max():.3f}. The release: {np.median(own):.4f}, {np.quantile(own, .95):.3f}, {own.max():.3f}. Alarm in the layers '
                  f'{sorted(e.careful-known)}', flush=True)
            if np.median(off) > 3*np.median(own):
                far.append(name)
        with self.subTest('no program is built for them'):
            self.assertEqual(self.cards.mesh.num_program_cache_entries(), programs)
        return far

    def again(self, kind, e, answers, times=20):
        """The same picture gives the same bits every time. What is ready too early, or gone too early, shows here first."""
        for name in ('text', 'photo', 'large'):
            grid, known = Grid(*answers[name+' grid'].tolist()), set(e.careful)
            first, *others = [complete(e.rows(grid, answers[name+' pixels'])) for _ in range(times)]
            with self.subTest(kind=kind, picture=name):
                self.assertEqual(([i for i, rows in enumerate(others, 1) if (rows != first).any()], set(e.careful)), ([], known))

    def layers(self, v, e, answers):
        """The patches of the first picture before the layers and behind each."""
        grid = Grid(*answers['text grid'].tolist())
        row, column, lengths = vision.order(grid)
        room = e.room(lengths)
        *_, [(begin, some)] = vision.stand(lengths, room)
        work, found = e.rows(grid, answers['text pixels']), []
        next(work)
        for _ in work:                                      # x stays in its place
            found.append(self.cards.read(e.place('x', (1, 1, room, v.dim), self.cards.tt.bfloat16))[0][0, 0, begin:begin+some.stop])
        self.assertEqual(len(found), v.layers+1)
        far = [distance(x, want) for x, want in zip(found, answers['text states'][:, row*grid.columns+column])]
        print('    before and behind the layers off by ' + ', '.join(f'{np.median(off):.4f}' for off in far), flush=True)

    # ---- how long it takes ---------------------------------------------------------------------------------------------
    def times(self, kind, v, e):
        """For vision.SIZES: an image as large as each size, the median of three in a row."""
        table, most = {}, v.tokens*v.merge**2
        for size in e.sizes:
            if size > most:                                 # it is there for images whose windows leave much room
                table[size] = round(table[max(table)]*size/max(table))
                continue
            grid = full(size, v.merge)
            pixels, took = picture(grid), []
            for _ in range(3):
                start = time.perf_counter()
                complete(e.rows(grid, pixels))
                took.append(1e3*(time.perf_counter()-start))
            table[size] = round(sorted(took)[1])
            print(f'{kind} on {self.cards.n}, {size}: {grid.rows}x{grid.columns} patches in {", ".join(f"{ms:.1f}" for ms in took)} ms', end='')
            # On two hosts the waiting takes longer than some of the parts.
            print('. '+', '.join(f'{part} {ms:.1f}' for part, ms in self.clock(e, grid, pixels).items()) if self.cards.hosts == 1 else '', flush=True)
        print(f'{(kind, self.cards.n)}: {table}', flush=True)

    def clock(self, e, grid, pixels):
        """{part: ms} of an image where the cards are waited for behind every part. What the host does before the layers is `host`."""
        spent, mesh, stage, at = defaultdict(float), self.cards.mesh, 'embed', time.perf_counter()
        behind = iter(['projection', 'order of the rows'])  # what comes before the rows are read, and before the alarms are

        def lap(part):
            nonlocal at
            self.cards.tt.synchronize_device(mesh)
            now = time.perf_counter()
            spent[part] += 1e3*(now-at)
            at = now

        def host(f):
            def run(*args, **kw):
                lap(stage)
                out = f(*args, **kw)
                lap('host')
                return out
            return run

        def read(x, read=e.read):
            lap(next(behind))
            out = read(x)
            lap('read')
            return out
        mine = {name: host(getattr(vision, name)) for name in ('order', 'angles', 'by_patch', 'taps')}
        with patch.multiple(vision, **mine), patch.object(e, 'read', read):
            work = e.rows(grid, pixels)
            next(work)
            for _ in work:
                lap(stage)
                stage = 'layers'
        lap('order of the rows')
        return spent


if __name__ == '__main__':
    unittest.main()
