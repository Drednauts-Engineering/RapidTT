"""The engine of every model in its real size, with all of its layers, its encoder of images and all programs that a server has, on cards that compute
nothing: whether that fits into the L1 and the GDDR of one, two and four cards, and how many positions are left for the KV. It needs no weights, and no line:

    tools/sim 0 -m unittest tests.test_nn_whole         # one card. 0x2: two of them, 0x4: four, with the programs that two hosts have
    WHOLE_LEVEL=high tools/sim 0x2 -m unittest tests.test_nn_whole.Whole.test_nano          # another level of config/precision

The shapes and the formats of the matrices are those of the sets on the hosts. If a converter makes other ones, these files have to follow:

    python3 -m tests.test_nn_whole FOLDER...            # sets, like ~/.local/share/rapidtt/qwen4-35b-a3b/standard, or vision beside it"""
import gc
import gzip
from itertools import product
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nn import mail
from rapidtt.nn.weights import BITS, TILE, TILE_BYTES, Weights
from rapidtt.spec import CONFIG, precision
from rapidtt.spec.model import load
from rapidtt.spec.room import NN
from tests.on_cards import cards
from tests.test_nn_feeding import SIZES

SETS, LEVEL = Path(__file__).parent/'fixtures/sets', os.environ.get('WHOLE_LEVEL', 'standard')


class Hollow(Weights):
    """The names, shapes and formats of a set, and nothing in it but ones where somebody looks at the numbers."""
    def __init__(self, model, set=''):
        """set: '' or '.vision'"""
        index = json.loads(gzip.decompress((SETS/f'{model}{set}.json.gz').read_bytes()))
        self.folder, self.about, self.files, self.live = Path('/nowhere'), index['about'], {}, None
        self.tensors = {name: dict(shape=shape, format=format, file='') for name, (*shape, format) in index['tensors'].items()}
        if not set and LEVEL != 'standard':
            formats = precision.load(CONFIG/f'precision/{model}/{LEVEL}.json', None)
            for name, t in self.tensors.items():
                t['format'] = formats.of(name) if t['format'] in BITS else t['format']      # that of a norm is not one of the level
            if 'head.few' in self.tensors and self.format('head') == self.format('head.few'):
                del self.tensors['head.few']

    def tiles(self, name):
        t = self.tensors[name]
        down, across = (-(-n//TILE) for n in t['shape'])
        return np.zeros((down, across, TILE_BYTES[t['format']]), np.uint8)

    def values(self, name):
        return np.ones(self.shape(name), 'f')


class Ram:
    """The memory of a host for the experts of nn/tiers.py, of which nothing is kept."""
    def __init__(self, tt, card, lengths, xy):
        self.table, self.one = np.zeros((len(lengths), 16), '<u4'), np.empty(0, np.uint8)

    def room(self, index, offset, size):
        if len(self.one) != size:
            self.one = np.empty(size, np.uint8)
        return self.one

    def add(self, index, offset, data):
        pass

    def also(self, card):
        return self.table

    def close(self):
        pass


class Table:
    """n-grams of zeros, for nets/ngrams.py"""
    def __init__(self, width):
        self.width = width

    def rows(self, text, start, count, out=None):
        return np.zeros((count, self.width), np.uint16)

    def rows_of(self, runs):
        return np.zeros((sum(count for *_, count in runs), self.width), np.uint16)

    def close(self):
        pass


class Order:
    """Of the products whose weights the memory brings on real cards (nn/ahead.py) only whose turn it is: here the cores read them. mail: the experts of a step
    take the room for theirs."""
    mail, prompt, waits, begun = None, False, False, 0

    def __init__(self, ahead):
        self.all = ahead.matrices
        self.next, ahead.begin = len(self.all), self.begin          # no step has begun
        for m in self.all:
            m.ring = self

    def begin(self, rows=None):
        if self.next < len(self.all):
            raise AssertionError(f'a step has ended after {self.next} of {len(self.all)} products whose weights the memory brings')
        self.next = 0

    def turn(self, matrix):
        if self.next == len(self.all) or self.all[self.next] is not matrix:
            raise AssertionError(f'product {self.next} of the {len(self.all)} whose weights the memory brings is another one, or no step has begun')
        self.next += 1

    def give(self):
        return []

    def wake(self, *_, **__):
        return []

    def needed(self, matrix):
        return 0

    def answer(self):
        pass

    close = answer


class Played:
    """A recording that cannot run: it takes the letter and the parcels of its program, and answers them."""
    def __init__(self, program):
        self.program = program

    def run(self, blocking=False, first=None):
        if first:
            first()
        p = self.program
        for post in p.post:
            post.taken.last = post.number
        if p.answer and p.post:
            p.answer.told.last = p.post[0].number

    def close(self):
        pass


def recorded(program):
    """Program.record(): it runs what it has recorded, to know how long that takes."""
    program.parts, program.ms = [Played(program)], [1.]
    program.parts[0].run()


def landed(post, land=mail.Post.landed):
    """A program that is compiled takes it, too."""
    land(post)
    post.taken.last = post.number


def waits(flags, number):
    if number > getattr(flags, 'last', 0):
        raise AssertionError(f'the host waits until the cards have said {number}, and they never do: nobody takes that letter or parcel, or nobody answers')


@unittest.skipUnless('TT_METAL_MOCK_CLUSTER_DESC_PATH' in os.environ, 'tools/sim 0, 0x2 or 0x4')
class Whole(unittest.TestCase):
    def build(self, name, net, tight=False, live=None, often=None):
        """tight: the experts of the model take what they can get. The KV has its least. live, often: the weights.Live and Often of its set"""
        from rapidtt import images, vision
        from rapidtt.aside import Aside
        from rapidtt.engine import complete
        from rapidtt.link import Alone
        from rapidtt.nn import moe, push, tiers
        from rapidtt.nn.ahead import Ahead
        from rapidtt.nn.engine import Program, StepEngine
        from rapidtt.nn.launch import Launch
        from rapidtt.nn.rows import everywhere

        class Mail(mail.Mail):
            """As on real cards, but nobody reads its memory or writes there."""
            def __init__(self, cards):
                self.cards, self.used, self.landed, self.rooms = cards, 0, [], [np.zeros(mail.SIZE, np.uint8) for _ in range(cards.per_host)]
                self.parcels, self.copies = [], None

            def pin(self, bytes):
                return [], [1 << 32]*self.cards.per_host

        def none(load, which, part, parts, plain=False):                    # of the weights of experts: zeros that take no memory of this host
            return np.broadcast_to(np.zeros(1, np.uint8), (len(which), load.units(parts)*load.pages, load.bytes))

        def room(cards, parts):                                             # for them on the cards, and nothing goes there
            return moe.pages(cards, *parts[0].shape)
        begin, mesh = time.monotonic(), cards(trace_bytes=net.trace_bytes, ring=net.ring)
        self.addCleanup(mesh.close)
        if mesh.n == 4:
            mesh.hosts = mesh.per_host = 2
            self.addCleanup(setattr, mesh, 'hosts', 1)
        mesh.mail, usual = Mail(mesh), mesh.mail
        self.addCleanup(setattr, mesh, 'mail', usual)
        free, rings, fill, run, make = [], [], StepEngine._fill, Launch.run, Ahead.__init__

        def ring(ahead, cards, *args, **options):           # these cards have no cores in the memory, but in their L1 its ring takes as much
            make(ahead, cards, *args, **options)
            ahead.space, ahead.order = everywhere(cards, ahead.size//4+512), Order(ahead)
            rings.append(ahead.size)
            experts = options.get('experts')
            if experts and experts.facts():
                ahead.order.mail, cards.ahead = push.Mail(0, [0]*16, everywhere(cards, 16), experts.kind), ahead.order

        def filled(e, *args):
            fill(e, *args)
            free.append(mesh.room())

        def ran(p, *tensors):
            run(p, *tensors)
            if free:
                free.append(mesh.room())

        took = []

        class Eyes(vision.Converted):
            hidden, tokens, beside = net.model.hidden, net.model.vision.tokens, int(vision.room(net.model.vision, mesh.n)+4e3)

            def __init__(self, cards, weights):
                before = cards.room()
                super().__init__(cards, weights)
                took[:] = before-cards.room(), self.bytes(cards, weights)

            def read(self, x):
                """Nothing comes from these cards but what stood in the memory of the host. The encoder would take that for an alarm, and begin again for ever."""
                return np.zeros_like(super().read(x))
        # What has a circle of names round it stays on the cards until the collector of Python comes by. In a server that can be too late (Mistral 5 Flash, 12-24:
        # 226 MB), and nothing says that it is at the same time on two hosts. So it does not come here, and nothing may be left for it.
        gc.collect()
        gc.disable()
        self.addCleanup(gc.enable)
        # These cards cannot record. All that a recording needs has been compiled and has its memory by then. A kernel beside the programs would never end.
        weights = Hollow(name)
        weights.live, weights.often = live, often
        with (patch.object(gc, 'collect', lambda: 0), patch.object(moe.Load, '__call__', none), patch.object(moe.Load, 'each', lambda *_, **__: None),
              patch.object(moe, 'store', room), patch.object(tiers, 'store', room),
              patch.object(StepEngine, '_fill', filled), patch.object(Launch, 'run', ran), patch.object(Ahead, '__init__', ring),
              patch.object(Program, 'record', recorded), patch.object(mail.Flags, 'wait', waits), patch.object(mail.Post, 'landed', landed),
              patch.object(tiers, 'DMASegments', Ram), patch.object(tiers, 'host_free', lambda: 1 << 40), patch.object(Aside, 'start', lambda *_: None),
              patch.multiple(vision, VISION=net.model.vision, MODEL=net.model, Weights=lambda folder: Hollow(name, '.vision')),
              patch.object(images, 'VISION', net.model.vision)):
            e = StepEngine(mesh, Alone(), net, weights, encoder=Eyes)
            self.addCleanup(e.close)
            if e.images:                                    # and what they make of the largest image, beside the whole KV
                encoder, r = e.images.encoder, vision.VISION.merge
                image = images.Grid(r, (max(encoder.sizes)-1)//r//r*r)
                complete(encoder.rows(image, np.zeros((*image.size, 3), images.pixel_type())))
        left = mesh.room()
        gc.collect()
        self.assertEqual(mesh.room(), left, 'only the collector of Python has freed the rest')
        gc.enable()
        # Experts of Qwen4 in eight bits leave no room for the chunks that four cards have otherwise
        like = 2 if (name, LEVEL, mesh.n) == ('qwen4-35b-a3b', 'high', 4) else mesh.n
        self.assertEqual(tuple(e.chunk_rows), SIZES[name, like], 'tests/test_nn_feeding.py wants to know them')
        page, positions = e.storage.page_bytes(), e.paged_kv.total_pages*4096
        print(f'{name}, {LEVEL}, on {mesh.n} cards: {len(e.programs)} programs, chunks of {e.chunk_rows} rows, {positions} positions of KV ({page/1e6:.1f} MB for 4096), '
              f'MB that are left: {[n//10**6 for n in e.holes()]}. Of them the programs have {(free[0]-free[-1])/1e6:.0f}, and with what they make '
              f'{(free[0]-min(free))/1e6:.0f}. {mesh.mail.used >> 10} KB of mail, a ring of {sum(rings) >> 10} KB, '
              f'{"images" if e.images else "no images"}{f", {len(homes.spots)} places for experts" if (homes := getattr(e.net, "homes", None)) else ""}. '
              f'{time.monotonic()-begin:.0f} s', flush=True)
        if took:
            print(f'The encoder of images keeps {took[0]/1e6:.0f} MB, of {took[1]/1e6:.0f} that it has asked for', flush=True)
            self.assertLessEqual(took[0], took[1])
        page, slot, *_ = NN[name][mesh.n]
        also = [x for x in e.storage.planes.values() if x not in e.storage.paged()]
        self.assertEqual(e.storage.page_bytes(), page)
        self.assertEqual(sum(x.buffer_num_pages()*x.buffer_aligned_page_size() for x in also), slot*e.slot_count)
        self.assertGreaterEqual(positions, net.context if tight else e.slot_count*4096)
        return e

    def test_glimmer(self):
        from rapidtt.nets.glimmer import Glimmer
        e = self.build('muse-glimmer-1.5', Glimmer.of(load(CONFIG/'models/muse-glimmer-1.5.json')))
        # Every card has all matrices for the chunks: that is as fast as it gets. In 8 bits they are more than a card has
        self.assertEqual(e.net.apart, e.cards.n > 1 and LEVEL == 'standard')

    def test_qwen4(self):
        from rapidtt.nets.qwen4 import Qwen4
        spec = load(CONFIG/'models/qwen4-35b-a3b.json')
        self.build('qwen4-35b-a3b', Qwen4.of(spec, Table(spec.ngram.width)))

    @unittest.skipUnless(os.environ.get('RAPIDTT_SIMULATED') == '4' and LEVEL == 'standard', 'on four cards, beside the level that all others have')
    def test_qwen4_high(self):
        """Experts in eight bits: four cards have larger chunks than one or two, and these did not fit."""
        with patch.dict(globals(), LEVEL='high'):
            self.test_qwen4()

    def test_nano(self):
        from rapidtt.nets.mistral5 import Mistral5
        self.build('mistral-5-nano', Mistral5.of(load(CONFIG/'models/mistral-5-nano.json')), tight=True,
                   often=SimpleNamespace(shares=1, kept=64, marks=lambda name, share: dict.fromkeys(range(512), np.zeros((32, 16), np.uint8))))

    @unittest.skipUnless(os.environ.get('RAPIDTT_SIMULATED') == '4', 'it has room on four cards only')
    def test_flash(self):
        """Half of the experts of every layer have fewer units, like those of the first layers of the release, and there are places of all sizes. Whoever comes to the ring
        leaves some rows of `down` in the RAM."""
        from rapidtt.nets.mistral5 import Mistral5
        rng = np.random.default_rng(0)
        units = np.where(rng.random(512) < .5, 56, rng.integers(13, 57, 512)).astype(np.uint8)
        self.build('mistral-5-flash', Mistral5.of(load(CONFIG/'models/mistral-5-flash.json')), tight=True, live=SimpleNamespace(shares=2, units=lambda name: units),
                   often=SimpleNamespace(shares=2, kept=32 if LEVEL != 'compact' else 48, marks=lambda name, share: {e: np.zeros((n, 8), np.uint8) for e, n in enumerate(units)}))


@unittest.skipUnless('TT_METAL_MOCK_CLUSTER_DESC_PATH' in os.environ, 'tools/sim 0, 0x2 or 0x4')
class Pools(unittest.TestCase):
    """The KV that somebody asks for is there, a small one and the largest that nets.capacity() promises, in every level of precision, with images and without: whatever else
    is on the cards leaves holes of another size then. No program is made."""
    build = Whole.build

    def look(self, name, net, **options):
        from rapidtt import nets
        from rapidtt.nn.engine import StepEngine
        made, fill, n = StepEngine.__init__, StepEngine._fill, int(os.environ['RAPIDTT_SIMULATED'])

        class Filled(Exception):
            pass

        def filled(e, *args):
            fill(e, *args)
            raise Filled(e.paged_kv.total_pages*4096)
        for path, images in product(sorted((CONFIG/'precision'/name).glob('*.json')), (True, False)):
            plan = nets.capacity(name, precision.load(path, None), 1+(n == 4), min(n, 2), 32, 122, images=images)
            for pool in (1 << 17, plan[0]) if plan else ():
                def make(e, *args, encoder=None, **kwargs):
                    made(e, *args, encoder=encoder if images else None, pool_tokens=pool, **kwargs)
                with (self.subTest(level=path.stem, images=images, pool=pool), patch.dict(globals(), LEVEL=path.stem),
                      patch.object(StepEngine, '__init__', make), patch.object(StepEngine, '_fill', filled)):
                    with self.assertRaises(Filled) as there:
                        self.build(name, net, **options)
                    self.assertEqual(there.exception.args, (pool,))
                self.doCleanups()

    def test_nano(self):
        from rapidtt.nets.mistral5 import Mistral5
        self.look('mistral-5-nano', Mistral5.of(load(CONFIG/'models/mistral-5-nano.json')),
                  often=SimpleNamespace(shares=1, kept=64, marks=lambda name, share: dict.fromkeys(range(512), np.zeros((32, 16), np.uint8))))

    def test_qwen4(self):
        from rapidtt.nets.qwen4 import Qwen4
        spec = load(CONFIG/'models/qwen4-35b-a3b.json')
        self.look('qwen4-35b-a3b', Qwen4.of(spec, Table(spec.ngram.width)))


if __name__ == '__main__':
    for folder in map(Path, sys.argv[1:]):
        index = json.loads((folder/'index.json').read_text())
        small = dict(about=index['about'], tensors={name: [*t['shape'], t['format']] for name, t in index['tensors'].items()})
        name = folder.resolve().parent.name+('.vision' if folder.name.startswith('vision') else '')
        (SETS/f'{name}.json.gz').write_bytes(gzip.compress(json.dumps(small, separators=(',', ':')).encode(), 9, mtime=0))
