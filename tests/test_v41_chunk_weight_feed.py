"""The images of the weights of the chunked prefill, which borrowed cores bring from the RAM of the host beside the programs (rapidtt/v41/chunk_weight_feed.py).
Tables and Order need no card.

    tools/sim 1 -m unittest tests.test_v41_chunk_weight_feed.Copies
    bin/rapidtt python -m tests.on_cards tests.test_v41_chunk_weight_feed.Copies
    bin/rapidtt python -m tests.on_cards tests.test_v41_chunk_weight_feed.Speed          # and on the card with the narrow link, if there is one (TT_VISIBLE_DEVICES)
    bin/rapidtt python -m tests.on_cards tests.test_v41_chunk_weight_feed.Together --cards 2"""
from collections import deque
from contextlib import contextmanager, nullcontext
from functools import partial
from itertools import count, product
import random
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.spec import HUB, LAYOUT
from rapidtt.v41 import chunk_weight_feed, chunk_prime, chunk_experts_host, chunk_run
from rapidtt.v41.chunk_experts import KEY
from rapidtt.v41.chunk_layer_four import SHORTS
from rapidtt.v41.chunk_weight_feed import BURST, DONE, LOT, Stage, Stages, lot
from rapidtt.v41.host_pages import WeightPages
from rapidtt.v41.weight_stream import place
from tests import on_cards
from tests.test_v41_expert_fetch import MATRIX, SIMULATED, Fetched

CARDS, DEPTH, LAST, N, TOP_K = range(LAYOUT.cards), chunk_run.DEPTH, chunk_run.LAST, chunk_run.N, chunk_run.TOP_K
LAYER = ((10048, 512), (480, 2048), (640, 384), (640, 384), (640, 384), (160, 1024), (4, 5120), (1, 5120), (1, 5120), (1, 5120), (1, 384), (1, 384),
         (1, 32), (1, 32), (1, 16), (1, 16))            # images of a layer: rows, which are pages, and words


def words(rng, shape):
    return rng.integers(0, 1 << 32, shape, '<u4')


# ---- without a card ---------------------------------------------------------------------------------------------------------------------------
class Tensor:
    """In the memory of a card."""
    there = {}

    def __init__(self, shape):
        self.shape, self.data = shape, np.full(4*shape[0]*shape[1], 0xee, 'u1')
        self.address = 64*(1+max(self.there, default=0)//64+shape[0]*shape[1]//16)
        self.there[self.address] = self

    def buffer_address(self):
        return self.address

    def buffer_page_size(self):
        return 4*self.shape[1]


class Pinned:
    """Stands for weight_dma.DMASegments."""
    def __init__(self, tt, card, lengths, xy):
        card.ram, self.open = self, True
        self.data, self.table = [np.zeros(n, 'u1') for n in lengths], np.arange(16*len(lengths), dtype='<u4').reshape(-1, 16)

    def add(self, segment, offset, data):
        self.data[segment][offset:offset+data.nbytes] = data.reshape(-1).view('u1')

    def close(self):
        self.open = False


class Bringers:
    """Stands for expert_fetch.Fetch: how many records there have been, and how many of them are done. late: they go on only while somebody looks."""
    places, arrivals = [(14, 4), (14, 5), (14, 6)], 1 << 17

    def __init__(self, late):
        self.late, self.count, self.done = late, 0, 0

    def posted(self):
        return self.count

    def post(self, count):
        self.count += count
        if not self.late:
            self.done = self.count

    def look(self):
        self.done = min(self.done+40, self.count)
        return self.done


class Cores:
    """Stands for aside.Aside: its cores do what kernels/v41_chunk_weight_feed.cpp does. late: only while the host looks how far they are, else at once."""
    late, box = False, 0

    def __init__(self, tt, card, count):
        self.cores, self.card, self.stop, self.top, self.lots = range(count), card, 64, 128, 0
        self.l1, self.metal = [np.zeros(1 << 14, '<u4') for _ in self.cores], NS(chip=0)

    def room(self, size):
        self.top += -(-size//64)*64
        return self.top+(-size//64)*64

    def kernel(self, name, noc, args, common, **constants):
        (_, self.box, self.table, *_), self.constants = common, constants
        return name

    def start(self, kernels):
        for l1 in self.l1:
            assert (l1[self.table//4:][:self.card.ram.table.size] == self.card.ram.table.ravel()).all()

    def close(self):
        assert self.card.ram.open or not self.box       # as long as the cores read it
        self.box = 0

    def write(self, i, address, values):
        values = np.array(values, '<u4')
        self.l1[i][address//4:address//4+len(values)] = values
        if self.box:
            self.lots += address == self.box and not i
            if not self.late:
                self.work(i)

    def read(self, i, address, count=1):
        if address == self.box+DONE:
            self.work(i)
        return self.l1[i][address//4:address//4+count].copy()

    def work(self, i):
        box = self.l1[i][self.box//4:]
        first, images, there, at, others, count = map(int, box[LOT//4:LOT//4+6])
        table = box[LOT//4+6:][:6*images].reshape(-1, 6).astype(int).tolist()
        if there and box[DONE//4] != box[0]:
            fetch = self.card.fetch
            assert (there, at, others) == (14 | 4 << 16, fetch.arrivals, 3)
            if fetch.look() < count:
                return
        while box[DONE//4] != box[0]:                   # a job: a piece for each core
            number, start = (int(box[DONE//4])-first)*len(self.cores)+i, 0
            for segment, offset, home, page, size, end in table:
                if number < end:
                    at = (number-start)*BURST
                    some, to = self.card.ram.data[segment][offset+at:offset+min(at+BURST, size)], Tensor.there[home]
                    assert page == to.buffer_page_size()
                    to.data[at:at+len(some)] = some
                    break
                start = end
            box[DONE//4] += 1


@contextmanager
def no_card(late=False, segment=1 << 30):
    with (patch.multiple(chunk_weight_feed, DMASegments=Pinned, SEGMENT=segment, Aside=type('Cores', (Cores,), dict(late=late))),
          patch.dict(Tensor.there, clear=True)):
        yield


class Tables(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(27)

    def test_every_byte(self):
        """Images of any size, from several segments, for one core and for three: each byte of them arrives where it belongs, and nothing else."""
        shapes = [(int(self.rng.integers(1, 40)), 16*int(self.rng.integers(1, 40))) for _ in range(9)]+[(1, 5120), (3, 4096), (8, 1024), (1, 16)]
        for cores in 1, 2, 3:
            with self.subTest(cores=cores), no_card(segment=120000):
                arrays = [words(self.rng, s) for s in shapes]
                stage = Stage(None, NS(), arrays, cores)
                self.assertGreater(stage.aside.constants['segments'], 1)
                tensors, other = [Tensor(a.shape) for a in arrays], Tensor((8, 512))
                some = lot(list(zip(stage.images, tensors))[:-1])
                stage.ask(some)
                stage.wait(some)
                for a, t in list(zip(arrays, tensors))[:-1]:
                    np.testing.assert_array_equal(t.data, a.reshape(-1).view('u1'))
                self.assertTrue((other.data == 0xee).all() and (tensors[-1].data == 0xee).all())
                stage.close()
                stage.close()
                self.assertFalse(stage.aside.card.ram.open)

    def test_requests(self):
        """The large images first, in pieces of 16 KB, and a rest for each."""
        with no_card():
            arrays = [words(self.rng, s) for s in ((1, 16), (9, 992), (1, 32))]
            stage, tensors = Stage(None, NS(), arrays), [Tensor(a.shape) for a in arrays]
            some = lot(list(zip(stage.images, tensors)))
            self.assertEqual(some.rows[:, 5].tolist(), [3, 4, 5])
            self.assertEqual(some.rows[:, 2].tolist(), [tensors[i].address for i in (1, 2, 0)])
            for bad in Tensor((16, 1)), Tensor((1, 32)):
                with self.assertRaisesRegex(ValueError, 'an image of'):
                    lot([(stage.images[0], bad)])
            with self.assertRaisesRegex(ValueError, 'two images for one tensor'):
                lot([(stage.images[0], tensors[0])]*2)
            with self.assertRaisesRegex(ValueError, '25 images, a lot has at most 24'):
                lot([(stage.images[0], tensors[0])]*25)

    def test_what_is_there(self):
        """It is not brought again. And whoever waits for images that nobody has asked for is told so, though others are in their tensors."""
        with no_card(late=True):
            stage = Stage(None, NS(), [words(self.rng, (5, 64)) for _ in range(4)])
            homes = [Tensor((5, 64)) for _ in range(2)]
            lots, none = [lot([(image, homes[i % 2])]) for i, image in enumerate(stage.images)], lot([])
            for asked, brought, there in ((0, 1, (0,)), (0, 1, (0,)), (1, 2, (0, 1)), (0, 2, (0, 1)), (2, 3, (2, 1)), (1, 3, (2, 1)), (0, 4, (0, 1)),
                                          (3, 5, (0, 3))):
                stage.ask(lots[asked])
                stage.ask(none)                         # a card without rows needs nothing
                self.assertEqual(stage.aside.lots, brought)
                for i, some in enumerate(lots):
                    if i in there:
                        stage.wait(some)
                        self.assertEqual(homes[i % 2].data.tobytes(), stage.aside.card.ram.data[0][1280*i:1280*i+1280].tobytes())
                    else:
                        with self.assertRaisesRegex(RuntimeError, 'card 0: nobody has asked for these images, and their tensors have others'):
                            stage.wait(some)
                stage.wait(none)

    def test_experts_go_first(self):
        """Those that have been asked for before. Whatever is asked for later does not count, or the images could wait for ever."""
        for late in False, True:
            with self.subTest(late=late), no_card(late=late):
                card = NS(fetch=Bringers(late=True))
                stage, homes = Stage(None, card, [words(self.rng, s) for s in ((2, 5120), (5, 64))]), [Tensor((2, 5120)), Tensor((5, 64))]
                few, some = (lot([(image, home)]) for image, home in zip(stage.images[::-1], homes[::-1]))
                card.fetch.post(100)
                stage.ask(few, card.fetch)              # one piece is in nobody's way
                stage.wait(few)
                self.assertEqual(card.fetch.done, 0)
                stage.ask(some, card.fetch)
                card.fetch.post(1000)
                self.assertTrue((homes[0].data == 0xee).all())
                stage.wait(some)
                self.assertFalse((homes[0].data == 0xee).all())
                self.assertIn(card.fetch.done, range(100, 200))

    def test_nothing_comes(self):
        with no_card(), patch.object(Cores, 'work', lambda *_: None):
            stage = Stage(None, NS(), [words(self.rng, (5, 64))])
            stage.ask(lot([(stage.images[0], Tensor((5, 64)))]))
            with self.assertRaisesRegex(RuntimeError, 'card 0: the images are not there after 0.01 s, core 0 is at job 0 of 1'):
                stage._arrive(.01)


class Queue:
    """What a card is sent. late: it does its work only when the host waits for it, else at once."""
    def __init__(self, late):
        self.late, self.todo = late, deque()

    def put(self, work):
        self.todo.append(work)
        if not self.late:
            self.run()

    def run(self, until=None):
        while self.todo and (until is None or until in self.todo):
            self.todo.popleft()()


class Host:
    """An engine of one rank, as far as the driver of the chunks (chunk_run.apply) and the start of the server (chunk_prime.prime) know it. Every program
    looks whether it finds the images of its layer. On the hub, those behind the experts of a layer ask for the experts of the next one
    (chunk_expert_fetch.py)."""
    def __init__(self, test, late):
        self.test, rng = test, np.random.default_rng(40)
        self.tt = tt = NS(synchronize_device=lambda card: card.run(), event_synchronize=lambda event: event[0].run(event[1]), record_event=self.event)
        self.cards = [Queue(late) for _ in CARDS]
        self.fetch = Bringers(late)
        for card in self.cards:
            card.fetch = self.fetch
        shapes = (5, 64), (1, 5120), (1, 16)                    # the last one is also for what the layer before does last (Rows.bind)
        self.arrays = [words(rng, s) for _ in range(DEPTH) for s in shapes]
        self.stages = Stages(tt, self.cards, self.arrays)
        test.addCleanup(self.stages.close)
        self.banks = [[[Tensor(s) for s in (*shapes, (1, 16))] for _ in CARDS] for _ in range(2)]
        self.base = [NS(tt=tt, device=card, card=c, rank=1) for c, card in enumerate(self.cards)]
        self.chunk = NS(base=self.base, ctrl=self.base, t=[NS(emb=None) for _ in CARDS], rx=(7,), next_input=None,
                        lots=NS(chunk=lambda rows, behind: self.first()), embedding_ahead=NS(take=lambda ids, first: [None for _ in CARDS]))
        self.chunk.cache, *short = ({l: self.plan(l, rows) for l in range(DEPTH)} for rows in (N, *SHORTS))
        self.chunk.short = dict(zip(SHORTS, short))
        self.e = NS(device=NS(stages=self.stages, fetch=self.fetch, chunk_images=[None]*DEPTH), storage=NS(fixed=[{'links.rx': (7,)}]), link=NS(rank=1),
                    chunk_fill=None, embedding=lambda token: np.zeros(4))
        self.runs, self.asks = [], []                           # what the hub has computed; and which images were asked for, behind whose experts
        self.lot, self.then = None, False                       # the experts that the hub has asked for last; and whether they are the next chunk's

        def ask(p, fetch=None, ask=self.stages.ask):
            self.asks.append((p.layer, self.lot if fetch else None))
            ask(p, fetch)
        self.stages.ask = ask

    def event(self, card):
        done = lambda: None                                     # noqa: E731
        card.put(done)
        return card, done

    def plan(self, layer, rows):
        """Of a short chunk only the first card has rows. The other one needs an image in some layers."""
        images = self.stages.images[3*layer:]
        p = NS(layer=layer, rows=rows, short=rows < N, chunk=self.chunk, hold=[], seed_cmds=None, experts=None, mine=[1024 for _ in CARDS], order=[],
               upload=[], commands=NS(queues=self.base), logits=NS(cpu=lambda: NS(to_numpy=lambda: np.zeros((2, 2)))), usual=lambda: None,
               ep_cmd={KEY: NS(ep=[], second=[], left=[], commands=NS(order=[], segments=[], capture=lambda: None, close=lambda: None))})
        for c in CARDS:
            wanted = [*zip(images[:3], self.banks[layer % 2][c])]
            if layer < LAST:
                wanted.append((images[5], self.banks[layer % 2][c][3]))
            p.upload.append(wanted if not c or rows == N else wanted[:1] if layer > 2 else [])
        p.lots = [lot(some) for some in p.upload]
        p.front = lambda rows, ctrl: NS(submit=partial(self.send, p, 'front'))
        p.tail = NS(submit=partial(self.send, p, 'tail'), order=[], segments=[])
        return p

    # ---- on the cards
    def send(self, p, part):
        for c, card in enumerate(self.cards):
            card.put(partial(self.compute, p, part, c))

    def compute(self, p, part, c):
        at = {id(image): a for image, a in zip(self.stages.images, self.arrays)}
        for image, tensor in p.upload[c]:
            self.test.assertTrue(np.array_equal(tensor.data, at[id(image)].reshape(-1).view('u1')),
                                 f'{part} of layer {p.layer} on card {c}: these are not its images')
        if c == HUB:
            if part == 'experts' and p.layer < LAST:
                self.test.assertEqual(self.lot, p.layer)
                self.fetch.done = self.fetch.count              # it waits for them
            if part == 'back' and p.layer+1 < LAST:
                self.post(p.layer+1)
            self.runs.append((p.layer, p.rows, part))

    def post(self, layer):
        self.lot = layer
        self.fetch.post(171)

    def first(self):
        """Somebody asks for the experts of the first layer."""
        self.cards[HUB].put(partial(self.post, 0))

    # ---- the engine
    def admit(self, e, p, words, prime=False):
        """The host waits for the front of a whole chunk, but never for the tail: as it is if the experts come for a quarter of the rows at a time."""
        if not p.short:
            for q in self.base:
                q.tt.synchronize_device(q.device)
        self.send(p, 'experts')
        self.send(p, 'back')
        if p.layer == LAST-1 and self.then:
            self.first()
        return lambda: ([[0, N]], [dict(pairs=(self.e.chunk_fill or N)*TOP_K)]), time.perf_counter_ns()

    def read(self, fill=None, between=lambda card: None, layers=None, then=False):
        """A chunk, or its first layers: then the prompt is left. between: somebody else's work, wherever there may be some. then: another chunk follows."""
        if not self.then:
            self.first()
        self.then, stand_in = then, NS(LAG=1, agree=lambda stage: nullcontext(), settle=lambda: None, say=lambda stage, facts: facts,
                                       both=lambda stage, facts=0, n=0, ok=True: (facts, n))
        work = chunk_run.apply(self.e, [5]*N, 0, self.chunk, stand_in, fill=fill, slot=0)
        for i, _ in enumerate(work):
            if i == layers:
                self.then = False
                return work.close()
            for card in self.cards:
                between(card)

    def prime(self):
        """The start of a server: every plan is made and runs once."""
        self.chunk.cache, self.chunk.short = {}, {rows: {} for rows in SHORTS}
        self.first()
        with (patch.multiple(chunk_prime, Rows=lambda e, images, layer, chunk, rows=N: self.plan(layer, rows), _capture_tail_shared=lambda *_: (0, 0),
                             _prime_front=lambda e, p: p.front(N, None).submit(), _capture_front_cards=lambda *_: ((8, 8), (0, 0))),
              patch.object(chunk_prime.log, 'pools', lambda e: [1 << 40]*4), patch.object(chunk_prime.u, 'agree', lambda link, stage: nullcontext())):
            chunk_prime.prime(self.e, [5]*N, self.chunk, None, None)
            chunk_prime.prime_short(self.e, self.chunk, lambda rows: None, None)


@unittest.skipUnless(LAYOUT.shards == 4, 'the only host has no short chunks')
class Order(unittest.TestCase):
    """Whether every program finds the images of its layer, however fast the cards and the copies are."""
    def setUp(self):
        for target in (patch.object(chunk_run, 'controls', lambda *_, **__: None), patch.object(chunk_run, 'overdue', lambda _: None),
                       patch.object(chunk_run.log, 'emit', lambda *_, **__: None), patch.object(chunk_prime, 'upload', lambda *_: None)):
            self.enterContext(target)

    def hosts(self):
        for late, copies in product((False, True), repeat=2):
            with self.subTest(late_cards=late, late_copies=copies), no_card(late=copies):
                host = Host(self, late)
                with patch.object(chunk_experts_host, 'admit', host.admit):
                    yield host

    def whole(self, host, fill=None):
        """The programs of a chunk have all run, in their order."""
        rows = chunk_run.plan_rows(fill)
        self.assertEqual(host.runs[-4*LAST-1:], [(l, rows, part) for l in range(DEPTH) for part in ('front', 'experts', 'back', 'tail')][:4*LAST+1])

    def test_chunks(self):
        """Of any size, behind each other. The images of a layer are asked for when it is the turn of the layer before, behind the experts of that one, and
        those of the first layer when the last one of the chunk before is computed."""
        for host in self.hosts():
            fills = None, None, 700, 300, None, 40, 300, 1024, 1025, 1, None
            for i, fill in enumerate(fills):
                then, before = i+1 < len(fills), len(host.asks)
                host.read(fill, then=then)
                self.whole(host, fill)
                self.assertEqual(host.asks[before:], [(0, None), *((l+1, l) for l in range(LAST)), (0, 0 if then else LAST-1)])
            for stage in host.stages.each:
                brought = stage.aside.lots
                host.read()
                self.assertEqual(stage.aside.lots, brought+DEPTH, 'each image once')

    def test_start_of_a_server(self):
        """All 40 layers. The last one has no experts, and nothing in its tail."""
        for host in self.hosts():
            host.prime()
            parts = 'front', 'experts', 'back', 'tail'
            self.assertEqual(host.runs, [(l, rows, part) for rows in (N, *SHORTS) for l in range(DEPTH)
                                         for part in (parts if l < LAST else ('front', 'tail') if rows == N else ('front',))])
            for fill in None, 300:
                host.read(fill)
                self.whole(host, fill)

    def test_somebody_else_in_between(self):
        """A step of others, or a card that has nothing left to do."""
        rng = random.Random(7)
        for host in self.hosts():
            for fill in None, 300, 700, None:
                host.read(fill, lambda card: rng.choice((card.run, lambda: card.put(lambda: None), lambda: None))())
                self.whole(host, fill)

    def test_left_in_the_middle(self):
        """The next chunk begins with its own images, wherever the one before was left, and whether the cards are through with it or not."""
        for host in self.hosts():
            for layers, idle in product((0, 1, 2, 3, 20, 21, LAST), (False, True)):
                for left, then in product((None, 300), (None, 40, 700)):
                    host.read(left, layers=layers)
                    for card in host.cards if idle else ():
                        card.run()
                    host.read(then)
                    self.whole(host, then)

    def test_nobody_asks_for_a_layer(self):
        """The host does not queue it. Its bank has the images of another layer, and the programs would compute with them and say nothing."""
        for host in self.hosts():
            @contextmanager
            def forgotten(layer):
                with (patch.object(host.stages, 'ask', lambda p, fetch=None, ask=host.stages.ask: p.layer == layer or ask(p, fetch)),
                      self.assertRaisesRegex(RuntimeError, 'nobody has asked for these images')):
                    start = len(host.runs)
                    yield
                self.assertNotIn(layer, [l for l, *_ in host.runs[start:]])
            for layer in 0, 1, 19, LAST:
                with forgotten(layer):
                    host.prime()
            host.prime()
            before = dict(whole=host.read, short=partial(host.read, 300), left=partial(host.read, layers=8), left_early=partial(host.read, 300, layers=4))
            for (name, begin), fill, layer in product(before.items(), (None, 700), (0, 1, 2, 19, LAST)):
                if layer or 'left' in name:                     # else it is there from the end of the chunk before on
                    with self.subTest(before=name, fill=fill, layer=layer):
                        begin()
                        with forgotten(layer):
                            host.read(fill)


# ---- on a card --------------------------------------------------------------------------------------------------------------------------------
class Sockets:
    """The RAM of the host for a simulated card, where nothing can be pinned: as weight_dma.DMASegments, through the sockets of TT-NN."""
    def __init__(self, tt, card, lengths, xy):
        self.data, self.pages = [np.zeros(n, 'u1') for n in lengths], [WeightPages(tt, card) for _ in lengths]
        for pages, n in zip(self.pages, lengths):
            pages.reserve([n], segment_bytes=n)

    def add(self, segment, offset, data):
        self.data[segment][offset:offset+data.nbytes] = data.reshape(-1).view('u1')
        if segment+1 == len(self.data) and offset+data.nbytes == len(self.data[-1]):
            for pages, some in zip(self.pages, self.data):
                pages.add(some)
            self.table = np.concatenate([pages.finish().cpu().to_numpy() for pages in self.pages]).view('<u4')

    def close(self):
        for pages in self.pages:
            pages.close()


def memory():
    return patch.object(chunk_weight_feed, 'DMASegments', Sockets) if SIMULATED else nullcontext()


class Staged(Fetched):
    def setUp(self):
        super().setUp()
        if self.cards.n > 1:
            self.skipTest('for one card. Together is for several')

    def stage(self, arrays, **how):
        with memory():
            s = Stage(self.tt, self.mesh, arrays, **how)
        self.addCleanup(s.close)                        # before the card is closed
        return s

    def banks(self, shapes):
        """Two banks with a tensor for every image of a layer, and dirt in them."""
        c, tt = self.cards, self.tt
        homes = [[c.put(np.full(s, 0xeeeeeeee, '<u4'), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT) for s in shapes] for _ in range(2)]
        tt.synchronize_device(self.mesh)                # the copies do not wait for what is in the queue of the programs
        return homes

    def lots(self, stage, homes):
        n = len(homes[0])
        return [lot(list(zip(stage.images[i:i+n], homes[i//n % 2]))) for i in range(0, len(stage.images), n)]


class Copies(Staged):
    """Word for word, while the card computes and while it does not."""
    SHAPES = ((130, 512), (37, 2048), (43, 384), (9, 1024), (4, 5120), (1, 5120), (1, 384), (1, 32), (1, 16)) if SIMULATED else LAYER
    LAYERS, ROUNDS = (3, 3) if SIMULATED else (6, 60)   # what is still there from a layer before would not come again

    def setUp(self):
        super().setUp()
        self.arrays = [words(self.rng, s) for _ in range(self.LAYERS) for s in self.SHAPES]

    def right(self, homes, layer):
        n = len(self.SHAPES)
        for a, t in zip(self.arrays[n*layer:], homes[layer % 2]):
            got = self.cards.read(t)[0].view('<u4').reshape(a.shape)
            self.assertTrue(np.array_equal(got, a), f'layer {layer}: rows {np.flatnonzero((got != a).any(1))[:20]} of {a.shape} are wrong')

    def test_layers(self):
        """Layer after layer, each to the bank that the last one has not. Any number of cores, of requests, and of segments. Ended and started again."""
        homes = self.banks(self.SHAPES)
        for segment, how in (1 << 30, dict()), (sum(a.nbytes for a in self.arrays)//2, dict(cores=1, loads=3)), (1 << 30, dict(cores=3, loads=14)):
            with patch.object(chunk_weight_feed, 'SEGMENT', segment):
                stage = self.stage(self.arrays, **how)
            lots = self.lots(stage, homes)
            for i in range(self.ROUNDS):
                layer = i % self.LAYERS
                stage.ask(lots[layer])
                stage.wait(lots[layer])
                self.right(homes, layer)
                if i:
                    self.right(homes, (i-1) % self.LAYERS)
            stage.close()
            print(f'{how}: {self.ROUNDS} layers are right', flush=True)

    def test_beside_programs(self):
        """While the programs of a trace run, both are right."""
        homes, stage, (play, read) = self.banks(self.SHAPES), self.stage(self.arrays), self.product()
        lots = self.lots(stage, homes)
        play()
        want = read()
        for i in range(self.ROUNDS):
            layer = i % self.LAYERS
            for _ in range(1 if SIMULATED else 60):
                play()
            stage.ask(lots[layer])
            stage.wait(lots[layer])
            np.testing.assert_array_equal(read(), want)
            self.right(homes, layer)

    def test_behind_the_experts(self):
        """The images do not begin before the experts are there that have been asked for before them. Then both are right."""
        self.ram(2, segment=2)
        places, fetch = self.homes(3), self.fetch()
        homes, stage = self.banks(self.SHAPES), self.stage(self.arrays)
        lots = self.lots(stage, homes)
        for i in range(self.ROUNDS):
            layer, which = i % self.LAYERS, self.some(places)
            records = [self.record(m, home) for m, home in zip(which, places)]*(1 if SIMULATED else 20)
            self.assertFalse(stage.has(lots[layer]))
            fetch.post(records)
            stage.ask(lots[layer], fetch)
            stage.wait(lots[layer])
            self.assertEqual(fetch.left(), 0, f'round {i}')
            self.right(homes, layer)
            for m, home in zip(which, places):
                got = self.cards.read(home)[0].view('u1')
                self.assertEqual(int((got != 0xee).sum() > MATRIX//2), 1, f'matrix {m} is not there')
        # As if one more had been asked for: they wait until it is.
        more = NS(places=fetch.places, arrivals=fetch.arrivals, posted=lambda: fetch.posted()+1)
        layer = self.ROUNDS % self.LAYERS
        before, asked = [self.cards.read(t)[0].copy() for t in homes[layer % 2]], stage.asked
        stage.ask(lots[layer], more)
        for _ in range(200):
            self.assertEqual([int(stage.aside.read(i, stage.box+DONE)[0]) for i in range(2)], [asked]*2)
        for t, old in zip(homes[layer % 2], before):
            np.testing.assert_array_equal(self.cards.read(t)[0], old)
        fetch.post(records[:1])
        stage.wait(lots[layer])
        self.right(homes, layer)

    def test_closed_in_between(self):
        """What has begun arrives, and the next one begins anew. It also ends while it waits for experts that nobody brings."""
        homes = self.banks(self.SHAPES)
        for experts in (False, True)*(1 if SIMULATED else 5):
            stage = self.stage(self.arrays)
            nobody = NS(places=stage.aside.places, arrivals=stage.aside.stop, posted=lambda: 1 << 30)
            stage.ask(self.lots(stage, homes)[0], nobody if experts else None)
            stage.close()
            stage = self.stage(self.arrays)
            some = self.lots(stage, homes)[1]
            stage.ask(some)
            stage.wait(some)
            self.right(homes, 1)
            stage.close()


class Together(unittest.TestCase):
    """All cards of a host at once, each for itself. The engine opens and closes them."""
    def setUp(self):
        job = on_cards.JOB
        if job is None or (job['hosts'], job['per_host']) != (1, LAYOUT.cards):
            self.skipTest(f'for the {LAYOUT.cards} cards of a host')
        from rapidtt.v41.card_mesh import Blackhole
        from rapidtt.v41.fabric import OneHost
        OneHost().initialize()
        self.dev = Blackhole(None, trace_bytes=32 << 20, chunked=True)
        self.addCleanup(self.dev.close, lambda: [self.dev.tt.synchronize_device(card) for card in self.dev.cards])

    def test_every_card(self):
        tt, meshes, rng, n = self.dev.tt, self.dev.cards, np.random.default_rng(2), len(LAYER)
        arrays = [words(rng, s) for _ in range(2) for s in LAYER]
        stages = Stages(tt, meshes, arrays)
        self.addCleanup(stages.close)
        homes = [[[place(tt, mesh, np.full(s, 0xeeeeeeee, '<u4')) for s in LAYER] for _ in range(2)] for mesh in meshes]
        plans = [NS(lots=[lot(list(zip(stages.images[n*layer:], banks[layer]))) for banks in homes]) for layer in range(2)]
        x = [tt.Tensor(rng.integers(-99, 99, (1, 1, 512, 2048)).astype('f'), tt.float32, layout=tt.TILE_LAYOUT).to(mesh) for mesh in meshes]
        want = [tt.add(a, a).cpu().to_numpy() for a in x]
        for i in range(60):
            for mesh in meshes:
                tt.synchronize_device(mesh)
            for stage in stages.each:                   # so that the images come again
                stage.homes.clear()
            stages.ask(plans[i % 2])
            sums = [[tt.add(a, a) for _ in range(8)][-1] for a in x]
            stages.wait(plans[i % 2])
            for card, banks in enumerate(homes):
                np.testing.assert_array_equal(sums[card].cpu().to_numpy(), want[card])
                for a, t in zip(arrays[n*(i % 2):], banks[i % 2]):
                    self.assertTrue(np.array_equal(t.cpu().to_numpy(), a), f'round {i}: {a.shape} on card {card}')


@unittest.skipIf(SIMULATED, 'a simulator tells no time')
class Speed(Staged):
    def setUp(self):
        super().setUp()
        self.turn = count()

    def clock(self, work):
        """us"""
        start = time.perf_counter()
        work()
        return 1e6*(time.perf_counter()-start)

    def ask(self, stage, lots, behind=None):
        """For the images of the next layer. None of them is there: what is in its bank already would not come."""
        some, jobs = lots[next(self.turn) % len(lots)], stage.asked
        stage.ask(some, behind)
        self.assertNotEqual(stage.asked, jobs)
        return some

    def test_a_layer(self):
        """How long the images of a layer take, alone and beside a product that takes all that the GDDR gives; what this one loses, and how much longer the
        host waits for an answer of the card meanwhile, for its commands come over the same link."""
        tt, clock, homes, (play, read) = self.tt, self.clock, self.banks(LAYER), self.product()
        arrays, size = [words(self.rng, s) for _ in range(4) for s in LAYER], sum(4*a*b for a, b in LAYER)
        play()
        read()

        def programs(count):
            for _ in range(count):
                play()
            return tt.record_event(self.mesh, 0)

        def answer():
            return clock(lambda: tt.event_synchronize(tt.record_event(self.mesh, 0)))
        product, quiet = np.median([clock(lambda: tt.event_synchronize(programs(200))) for _ in range(5)])/200, [answer() for _ in range(500)]
        print(f'The product takes {product:.1f} us, an answer {np.median(quiet):.1f}, and {np.percentile(quiet, 95):.1f} in one of 20 cases', flush=True)
        for cores, loads in (1, 4), (1, 8), (2, 1), (2, 2), (2, 4), (2, 8), (3, 4), (4, 4):
            stage = self.stage(arrays, cores=cores, loads=loads)
            lots, alone, beside, ask, look, lost, late = self.lots(stage, homes), [], [], [], [], [], []

            def bring(times):
                ask.append(clock(lambda: self.ask(stage, lots)))
                times.append(ask[-1]+clock(stage._arrive))
                stage.there -= 1                        # so that it looks once more
                look.append(clock(stage._arrive))
            for _ in range(20):
                bring(alone)
            for _ in range(3):
                begin = time.perf_counter()
                end = programs(600)                     # long enough for some layers on the narrow link
                while time.perf_counter()-begin < 550*product/1e6:
                    bring(beside)
                tt.event_synchronize(end)
                lost.append(1e6*(time.perf_counter()-begin)/600-product)
            us = np.median(alone)
            for _ in range(100):
                self.ask(stage, lots)
                end = time.perf_counter()+.7*us/1e6
                while time.perf_counter() < end:
                    late.append(answer())
            stage._arrive()
            near, asked, looked, more = (np.median(x) for x in (beside, ask, look, lost))
            print(f'| {cores} cores, {loads} requests | {size/1e6:.1f} MB in {us:.0f} us, {size/us/1e3:.1f} GB/s | beside the product {near:.0f} us, '
                  f'{size/near/1e3:.1f} GB/s; it takes {100*more/product:.1f} % longer | an answer takes {np.median(late):.1f} us, and '
                  f'{np.percentile(late, 95):.1f} in one of 20 cases | the host asks in {asked:.0f} us and looks in {looked:.0f} |', flush=True)
            stage.close()

    def test_with_experts(self):
        """The experts that a short chunk waits for, and the images of a layer: one behind the other, or both at once."""
        self.ram(66, segment=16)
        places, fetch, homes, stage = self.homes(48), self.fetch(), self.banks(LAYER), self.stage([words(self.rng, s) for _ in range(4) for s in LAYER])
        lots, records = self.lots(stage, homes), [self.record(m, h) for m, h in zip(self.some(places), places)]
        records, found = (records*3)[:120], {}
        for _ in range(20):
            for name, behind in ('no images', None), ('at once', None), ('behind', fetch):
                start = time.perf_counter()
                fetch.post(records)
                if name != 'no images':
                    self.ask(stage, lots, behind)
                fetch.wait()
                experts = 1e6*(time.perf_counter()-start)
                stage._arrive()
                found.setdefault(name, []).append((experts, 1e6*(time.perf_counter()-start)))
        for name, times in found.items():
            print('| 40 experts, {} | they are there after {:.0f} us, all after {:.0f} |'.format(name, *np.median(times, 0)), flush=True)


if __name__ == '__main__':
    unittest.main()
