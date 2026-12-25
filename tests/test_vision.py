"""The encoder of images: its weights, what the release computes, and what it computes itself, in NumPy and on a card."""
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import random
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt import images, vision
from rapidtt.v41 import release_weights
from rapidtt.engine import complete
from rapidtt.images import CELL, END, NEWLINE, START, Grid, plan
from rapidtt.v41.card_weights import WORKSPACE
from rapidtt.spec import CONFIG, LEAF, MODEL, model
from rapidtt.vision import TILE, VISION, bf16, on_leaf
from rapidtt.vision_weights import is_matrix, tensors
from rapidtt.nn import patches
from rapidtt.nn.weights import pack, unpack
from tests import small_patches, small_torch, small_ttnn, vision_reference as reference
from tests.srv_harness import release
from tests.vision_reference import Reference, Release, shapes, widen
from tools.convert.vision import Images


def picture(grid, seed=0):
    """Smooth shapes with some noise, of the size of a grid and of images.pixel_type()."""
    rng, (height, width) = np.random.default_rng(seed), grid.size
    y, x = np.mgrid[:height, :width].astype('f')/100
    waves = [np.sin(a*x+b*y+c)*d for a, b, c, d in rng.uniform(-3, 3, (12, 4))]
    a = np.stack([sum(waves[i::3]) for i in range(3)], -1)
    a = (127+40*a+rng.normal(0, 4, a.shape)).clip(0, 255)
    return a.astype(np.uint8) if images.pixel_type() == np.uint8 else bf16((a/255-.5)/.5)


def distance(rows, want):
    """Of every row from the right one, relative to its length."""
    return np.linalg.norm(rows-want, axis=1)/np.linalg.norm(want, axis=1)


def shared(work, others):
    """What such work returns, where others() runs between its pieces."""
    while True:
        try:
            next(work)
        except StopIteration as end:
            return end.value
        others()


# A small encoder of every release: the file of its description, and what is smaller. A head is as large as in the release.
SMALL = dict(deepseek=('deepseek-v4.1-flash-1214', dict(dim=256, heads=4, inner=96, projection=((160, 'gelu'), (160, None)))),
             qwen=('qwen4-35b-a3b', dict(dim=576, heads=8, inner=112, table=6, projection=((2304, 'gelu'), (128, None)))),
             mistral=('mistral-5-nano', dict(dim=512, heads=4, inner=96, projection=((512, None), (128, 'gelu_tanh'), (128, None)))),
             muse=('muse-glimmer-1.5', dict(dim=384, heads=4, inner=96, table=8, window=16, whole=(1,),
                                            projection=((128, 'gelu'), (192, 'gelu'), (128, None)))))


@contextmanager
def described(kind, n, sizes, small=True, layers=2, **changes):
    """rapidtt/vision.py for a release on n cards. Gives its Vision. sizes: {rows: ms}, as in vision.SIZES. small: SMALL[kind], and blocks of the
    attention that fit; otherwise it is as wide as the release. layers: how many it has, None: as many as the release."""
    name, less = SMALL[kind]
    v = model.load(CONFIG/f'models/{name}.json').vision
    v = replace(v, **dict(layers=layers or v.layers) | (less if small else {}) | changes)
    blocks = dict(Q_CHUNK=2*TILE, K_CHUNK=4*TILE) if small else {}
    with (patch.multiple(vision, VISION=v, MODEL=NS(hidden=v.projection[-1][0]), SIZES={(kind, n): sizes}, **blocks),
          patch.object(images, 'VISION', v)):
        yield v


@contextmanager
def encoder(kind, cards, sizes, layers=2, **options):
    """The encoder of a release as described(), on some cards with random weights, its Vision and the weights. If it has as many layers as the
    release, all have the same weights."""
    with (described(kind, cards.n, sizes, layers=layers, **options) as v,
          small_patches.instead() if isinstance(cards, small_ttnn.Cards) else nullcontext()):
        own = layers or 1
        release = Release.random(some := replace(v, layers=own), v.projection[-1][0])
        formats = {True: cards.tt.bfloat8_b, False: cards.tt.bfloat16}
        weights, tiles = {}, {}
        for n, a in tensors(some, release) if kind == 'deepseek' else patches.prepare(some, tensors(some, release), Images(some)):
            if a.dtype == np.uint8:
                tiles[n] = a
            else:
                weights[n] = cards.put(a[None, None], formats[is_matrix(n, a)])

        def every(some):
            """By their names, for more layers than there are."""
            def get(name):
                first, dot, rest = name.partition('.')
                return some.get(f'{int(first) % own}.{rest}' if first.isdigit() else name)
            return get
        e = vision.Encoder(cards, every(weights), None if v.marks else {START: 1, NEWLINE: 2, END: 3}, every(tiles))
        try:
            yield e, v, release
        finally:
            e.close()


class Weights(unittest.TestCase):
    def test_the_manifest_has_the_whole_encoder(self):
        cfg = json.loads(release_weights.CONFIG.read_text())
        archive, want = cfg['archives']['vision'], shapes()
        self.assertEqual((archive['hosts'], set(archive['members'])), ([0, 1], set(want)))
        self.assertEqual({n: t for n, t in cfg['tensors'].items() if n in want},
                         {n: dict(kind=30, op='bf16', src=[['vision', n]], shape=[*s]) for n, s in want.items()})


    def test_a_neuron_that_writes_a_giant_has_a_copy(self):
        """One weight of `down` is 150 times the others, and its neuron is a loud one. In BFP8 the 15 beside it are wrong, and the copy has what
        they lack."""
        rng = np.random.default_rng(0)
        x, up, down = (rng.normal(0, scale, shape).astype('f') for scale, shape in ((1, (100, 64)), (.125, (64, 256)), (.02, (128, 64))))
        up[:, [5, TILE+5]] *= 5                             # its gate, and what this multiplies
        up[:, 192:], down[96:], down[5, 7] = 0, 0, 3        # neurons 96 to 127 do nothing

        def mlp(up, down):
            gate, value = np.moveaxis((x @ up).reshape(len(x), -1, 2, TILE), 2, 0)
            return np.delete((reference.silu(gate)*value).reshape(len(x), -1) @ down, 7, 1)

        def off(up, down):
            return np.median(distance(mlp(up, unpack(pack(down, 'bfp8'), 'bfp8', down.shape)), want))
        want = mlp(up, down)
        before = off(up, down)
        some, copies = patches.twice(up, None, down, 2)
        self.assertEqual((set(copies), 5 in some), ({*range(96, 128)}, True))
        np.testing.assert_allclose(mlp(up, down), want, atol=1e-5)                      # each does with its copy what it did alone
        self.assertLess(off(up, down), before/2)            # five bits of every weight alone make a third of what was wrong


class Small(unittest.TestCase):
    """An encoder of two layers with random weights."""
    def setUp(self):
        self.v, self.hidden, rng = replace(VISION, layers=2, dim=256, heads=4, inner=96), 160, np.random.default_rng(5)
        self.weights = {n: widen(bf16(rng.normal(0, s[-1]**-.5, s))) for n, s in shapes(self.v, self.hidden).items()}

    def test_the_reference_is_the_release(self):
        """Its own code runs here, from the pixels on, with as much of torch as it needs."""
        v, folder, grid = self.v, Path(release())/'inference', Grid(5, 7)
        args = NS(vision_n_layers=v.layers, vision_dim=v.dim, vision_n_heads=v.heads, vision_inter_dim=v.inner, dim=self.hidden,
                  vision_patch_size=v.patch, vision_rope_theta=v.theta, vision_downsample_ratio=v.merge)
        pixels = picture(grid)
        image = NS(width=pixels.shape[1], height=pixels.shape[0], convert=lambda mode: image)
        code = small_torch.load(folder/'image_processor.py', PIL=dict(
            Image=NS(open=lambda f: nullcontext(image)), ImageOps=NS(pad=lambda image, size, color: pixels)))
        code.plan_image_grid = lambda *_: (*grid.cells, *grid.size)
        patches, *found = code.load_image(dict(data=b''), NS(vision_patch_size=v.patch, vision_max_wh_ratio=None))
        self.assertEqual(found, [grid.rows, grid.columns, *grid.cells])
        np.testing.assert_array_equal(patches.flatten(1).a, reference.patches(pixels))
        code = small_torch.load(folder/'vision.py')
        for kind, rounded, off in ((small_torch.FLOAT, False, 1e-5), (small_torch.BFLOAT16, True, 1e-2)):
            model = NS(vision=code.ViT(args), aligner=code.Aligner(args))
            for name, value in self.weights.items():
                *path, last = name.split('.')
                part = model
                for key in path:
                    part = part[int(key)] if key.isdigit() else getattr(part, key)
                if path:            # the three rows of image_start and so on belong to model.py
                    setattr(part, last, small_torch.Tensor(value, small_torch.FLOAT if 'norm' in name else kind))
            want = model.aligner(model.vision(patches.to(kind), grid.rows, grid.columns), grid.rows, grid.columns).a
            got = Reference(self.weights.get, v, rounded)(pixels)
            self.assertEqual(got.shape, (grid.cells[0]*grid.cells[1], self.hidden))
            self.assertLess(np.linalg.norm(got-want), off*np.linalg.norm(want))

    def test_the_encoder_is_the_reference(self):
        """Its operations in NumPy. The last patches fill a tile or do not, and the last cells have all patches or not."""
        store = NS(read=lambda name: memoryview(bf16(self.weights[name]).reshape(-1).view('u1')),
                   tensors={n: NS(shape=s) for n, s in shapes(self.v, self.hidden).items()})
        card = small_ttnn.Card()
        with patch.multiple(vision, VISION=self.v, MODEL=NS(hidden=self.hidden), SIZES={('deepseek', 1): {64: 1, 96: 2, 192: 3}}, CELLS=32):
            encoder = on_leaf(store, NS(tt=small_ttnn.ttnn, cards=[card]))
            self.assertEqual(card.bytes, vision.reservation()-vision.PROGRAMS)
            for grid in (Grid(5, 7), Grid(8, 8), Grid(9, 9), Grid(1, 90), Grid(10, 16)):
                pixels, kinds = picture(grid), grid.kinds()
                rows = complete(encoder.rows(grid, pixels))
                want = Reference(self.weights.get, self.v, rounded=False)(pixels)
                self.assertEqual((rows.shape, rows.dtype), ((grid.tokens, self.hidden), np.uint16))
                self.assertLess(distance(widen(rows[kinds == CELL]), want).max(), .01, grid)
                for kind, name in ((START, 'image_start'), (NEWLINE, 'image_newline'), (END, 'image_end')):
                    self.assertTrue((widen(rows[kinds == kind]) == self.weights[name]).all())


    def test_the_operations_of_deepseek(self):
        """Its speed was measured with these. What another release needs must not change them."""
        calls, sent = [], 'host_tensor_from_bytes to_layout '
        cards = small_ttnn.Cards()
        cards.tt = small_ttnn.noted(calls)
        with encoder('deepseek', cards, {192: 9}) as (e, _, _):
            calls.clear()
            complete(e.rows(grid := Grid(10, 16), picture(grid)))
        attention = 'slice scaled_dot_product_attention '*2+'concat minimal_matmul add '
        layer = ('rms_norm minimal_matmul nlp_create_q_heads_split minimal_matmul nlp_create_qkv_heads rotary_embedding_hf rotary_embedding_hf '
                 'typecast '+attention+'rms_norm minimal_matmul minimal_matmul add ')
        self.assertEqual(' '.join(calls), (
            sent*2+'host_tensor_from_bytes '+sent+'minimal_matmul '+layer*2+'rms_norm '+sent+'multiply to_layout '
            + 'host_tensor_from_bytes embedding '*9+'concat minimal_matmul gelu minimal_matmul to_layout bitcast'))


class Four(unittest.TestCase):
    """The other releases, in small, on one card and on more. The largest images are computed in pieces of a layer, and between all pieces
    others compute."""
    def check(self, kind, *grids, sizes=({64: 9, 192: 90, 384: 500}, {64: 9, 192: 90, 384: 360}, {128: 9, 256: 90, 512: 360})):
        for n, sizes in zip((1, 2, 4), sizes):
            cards = small_ttnn.Cards(n)
            with encoder(kind, cards, sizes) as (e, v, release):
                cards.record()
                for grid in grids:
                    pixels = picture(grid)
                    want = Reference(release, v, rounded=False)(pixels)
                    for careful in (), (0, 1):              # with the attention as it is, and with that for scores of any size
                        e.careful = set(careful)
                        rows = shared(e.rows(grid, pixels), cards.others)
                        self.assertEqual((rows.shape, rows.dtype), (want.shape, np.uint16))
                        self.assertLess(distance(widen(rows), want).max(), .01, (n, grid, careful))

    def test_qwen4(self):
        """Heads of 72 in 96, and a table of positions."""
        self.check('qwen', Grid(2, 4), Grid(4, 14), Grid(8, 8), Grid(10, 14), Grid(2, 90), Grid(16, 16))

    def test_mistral(self):
        """Rows and columns turn at different speeds, and the pixels are BF16."""
        self.check('mistral', Grid(2, 2), Grid(4, 14), Grid(8, 8), Grid(10, 14), Grid(2, 90), Grid(16, 16))

    def test_glimmer(self):
        """Windows of 16 patches on a side, which have whole tiles except at the lower right. Each is on one card."""
        self.check('muse', Grid(2, 2), Grid(8, 8), Grid(10, 14), Grid(2, 90), Grid(16, 16), Grid(18, 10), Grid(18, 18), Grid(16, 22),
                   sizes=({64: 9, 192: 90, 384: 500}, {128: 9, 256: 90, 512: 360}, {128: 9, 512: 90, 1024: 360}))


class TwoHosts(unittest.TestCase):
    """Each host sends to its own two cards of the four, and reads from these."""
    def setUp(self):
        self.numbers = np.random.default_rng(0).integers(0, 1 << 15, (4, 1, 1, 64, 32), '<u2') % 0x7000

    def encoder(self, rank):
        cards = small_ttnn.Cards(4, hosts=2)
        cards.first = 2*rank
        return NS(cards=cards, tt=cards.tt)

    def test_send(self):
        for rank, mine in enumerate(np.split(self.numbers, 2)):
            on_cards = vision.Encoder.bits(self.encoder(rank), mine, 'bfloat16', split=True)
            for part, want in zip(on_cards.parts[2*rank:2*rank+2], mine, strict=True):
                np.testing.assert_array_equal(part, widen(want))

    def test_read(self):
        for rank in range(2):
            got = vision.Encoder.read(self.encoder(rank), small_ttnn.Tensor([widen(part) for part in self.numbers], 'bfloat16', layout='rows'))
            np.testing.assert_array_equal(got.swapaxes(0, 1).reshape(4, 64, 32), self.numbers[:, 0, 0])

    def test_rows(self):
        """All layers see only their windows, so each host has the right rows of its own cards, whatever it has of the others' pixels. What the cards
        gather was built with the encoder."""
        off = defaultdict(list)
        for rank in range(2):
            cards = small_ttnn.Cards(4, hosts=2)
            cards.first = 2*rank
            small_ttnn.gathered.clear()
            with encoder('muse', cards, {128: 9, 512: 90, 1024: 360}, whole=()) as (e, v, release):
                built = set(small_ttnn.gathered)
                for grid in Grid(2, 2), Grid(8, 8), Grid(10, 14), Grid(2, 90), Grid(18, 18), Grid(16, 22):
                    rows = complete(e.rows(grid, pixels := picture(grid)))
                    off[grid].append(distance(widen(rows), Reference(release, v, rounded=False)(pixels)))
                self.assertEqual(small_ttnn.gathered, built)
        for grid, both in off.items():
            self.assertLess(np.minimum(*both).max(), .01, grid)


class Sizes(unittest.TestCase):
    def test_every_image_has_one(self):
        r = random.Random(3)
        sizes = [(1, 1), (1, 20000), (20000, 1), (1344, 1344)]
        sizes += [tuple(int(math.exp(r.uniform(0, math.log(20000)))) for _ in range(2)) for _ in range(20000)]
        for width, height in sizes:
            grid = plan(width, height)
            self.assertGreater(grid.rows*grid.columns, TILE)
            self.assertLess(grid.rows*grid.columns, max(vision.SIZES['deepseek', 1]))
            self.assertLessEqual(math.prod(grid.cells), vision.CELLS)

    def test_whole_blocks(self):
        for size in vision.SIZES['deepseek', 1]:
            self.assertEqual((size % vision.Q_CHUNK, size % vision.K_CHUNK), (0, 0))

    def test_of_the_other_releases(self):
        """The largest image fits, and it takes longer in a larger size."""
        for (kind, n), sizes in vision.SIZES.items():
            if kind == 'deepseek':
                continue
            with described(kind, n, sizes, small=False) as v:
                most = {'qwen': (4096, 4096), 'mistral': (v.side, v.side), 'muse': (3000, 3000)}[kind]
                grid = plan(*most)
                self.assertGreaterEqual(grid.tokens, .98*v.tokens)
                self.assertLessEqual(v.tokens*v.merge**2, max(sizes), (kind, n))
                for rows in range(2, 129, 2) if v.window else ():           # the largest images: the fullest card has room for its windows
                    for shape in (rows, v.tokens*2//rows*2), (v.tokens*2//rows*2, rows):
                        *_, lengths = vision.order(Grid(*shape), n)
                        self.assertLessEqual(max(sum(-(-patches//TILE) for patches in some) for some in lengths), max(sizes)//n//TILE, shape)
            self.assertTrue(all(size % (vision.EVEN*n) == 0 for size in sizes))
            self.assertEqual(sorted(sizes.items()), list(sizes.items()))
            self.assertEqual(sorted(sizes.values()), list(sizes.values()))


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free Blackhole host with the weights')
class Card(unittest.TestCase):
    def setUp(self):
        from rapidtt.v41.card_mesh import Blackhole
        self.store = release_weights.Store()
        self.device = Blackhole(self.store, trace_bytes=256 << 20, chunked=True)
        self.addCleanup(self.device.close, lambda: None)
        self.tt, self.card = self.device.tt, self.device.cards[LEAF]

    def view(self, kind):
        return self.tt.get_memory_view(self.card, getattr(self.tt.BufferType, kind))

    def used(self):
        v = self.view('DRAM')
        return v.num_banks*v.total_bytes_allocated_per_bank

    def leave(self, kind, free):
        """Take memory until only so many bytes of a bank are free in one piece."""
        tt, view = self.tt, self.view(kind)
        pages = (view.largest_contiguous_bytes_free_per_bank-free)//4096
        taken = tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape([pages*view.num_banks, 1024]), tt.uint32, tt.ROW_MAJOR_LAYOUT,
                                                           buffer_type=getattr(tt.BufferType, kind)), self.card)
        self.addCleanup(taken.deallocate)
        self.assertLessEqual(self.view(kind).largest_contiguous_bytes_free_per_bank, free+4096)

    def test_images(self):
        """Beside what an engine leaves: the L1 that every program of the chunked prefill can have, and WORKSPACE in DRAM."""
        from rapidtt.v41.chunk_run import cb_guard
        before, start = self.used(), time.monotonic()
        encoder = on_leaf(self.store, self.device)
        self.addCleanup(encoder.close)
        taken, programs = self.used()-before, self.card.num_program_cache_entries()
        print(f'\nbuilt in {time.monotonic()-start:.1f} s: {programs} programs, {taken} of {vision.reservation()} bytes', flush=True)
        self.assertLessEqual(taken, vision.reservation())
        self.leave('L1', cb_guard())
        self.leave('DRAM', WORKSPACE//8)
        used = self.used()

        def read(name):
            return widen(np.frombuffer(self.store.read(name), '<u2')).reshape(self.store.tensors[name].shape)
        for grid in (Grid(24, 40), Grid(23, 43)):           # without and with patches beside whole tiles
            pixels, exact = picture(grid), [Reference(read, rounded=r) for r in (False, True)]
            want, rounded = (r(pixels) for r in exact)
            off = distance(widen(complete(encoder.rows(grid, pixels))[grid.kinds() == CELL]), want)
            own = distance(rounded, want)
            print(f'{grid}: off by {np.median(off):.4f}, the release by {np.median(own):.4f}', flush=True)
            self.assertLess(np.median(off), .1)
        for rows, columns in ((39, 39), (51, 74), (52, 92), (64, 100), (78, 113), (6, 1530)):
            grid = Grid(rows, columns)
            pixels, times = picture(grid), []
            for _ in range(4):
                start = time.monotonic()
                complete(encoder.rows(grid, pixels))
                times.append(time.monotonic()-start)
            print(f'{rows*columns} patches: {1e3*min(times):.0f} ms', flush=True)
            self.assertLess(min(times), .3)
        self.assertEqual((self.used(), self.card.num_program_cache_entries()), (used, programs))


if __name__ == '__main__':
    unittest.main()
