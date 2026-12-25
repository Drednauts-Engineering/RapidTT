"""The rests between two chunks (pace.py), without cards: when there is one and how long it is, and that there is none on two hosts. What two hosts ask of their
cards has to be the same, however long each of them waits between it. And on cards, whether they say their clock:
bin/rapidtt python -m tests.on_cards tests.test_pace.OnCards --cards 2"""
import os
from pathlib import Path
import random
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from rapidtt import pace, weight_dma
from rapidtt.nn.engine import StepEngine
from rapidtt.pace import FRESH, LEAST, LONGEST, NEAR, PAUSE, SHORT, STEEP, Pace
from rapidtt.spec import LAYOUT
from tests import nn_fake
from tests.on_cards import cards, count
from tests.test_nn_driver import continued, ranks, request
from tests.test_nn_engine import text

LONG = 1 << 20              # rows that are left


class Fake:
    """A card that says these clocks, one at each look, and then the last one for ever."""
    def __init__(self, *clocks):
        self.clocks = list(clocks)

    def mhz(self):
        return self.clocks.pop(0) if len(self.clocks) > 1 else self.clocks[0]


class Rests(unittest.TestCase):
    def setUp(self):
        self.now, self.done = 100., []

    def sleep(self, seconds):
        self.now += seconds
        self.done.append(seconds)

    def read(self, *cards, seconds=.4, rows=1920, left=LONG, chunks=1, parts=2):
        """The rest behind each chunk."""
        p, rests = Pace(list(cards), lambda: self.done.append('idle')), []
        with patch.object(pace, 'time', NS(monotonic=lambda: self.now, sleep=self.sleep)):
            self.assertEqual(p.rest(left), 0)                               # nothing has run
            for _ in range(chunks):
                self.now += seconds
                for _ in range(parts-1):
                    p.reads(seconds/parts)
                    self.assertEqual(p.rest(left), 0)                       # in the middle of a chunk
                p.reads(seconds/parts, rows)
                rests.append(round(p.rest(left), 6))
                self.assertEqual(p.rest(left), 0)                           # once
        return rests

    def test_near_the_least(self):
        self.assertEqual(self.read(Fake(LEAST+NEAR), chunks=3), [0]*3)
        self.assertEqual(self.done, [])
        want = round(.4*STEEP*50/(LEAST+NEAR), 6)
        self.assertEqual(self.read(Fake(1350), Fake(LEAST+NEAR-50), chunks=2), [want]*2)      # the slower card counts
        self.assertEqual([x if x == 'idle' else round(x, 6) for x in self.done], ['idle', want]*2)       # behind the last chunk
        self.assertLess(self.read(Fake(LEAST), seconds=9)[0], LONGEST+1e-6)

    def test_falls(self):
        """The same clock, once as it was before, and once on its way down."""
        self.assertEqual(self.read(Fake(1000, 1000), chunks=2), [0, 0])
        self.assertEqual(self.read(Fake(1350, 1290), chunks=2), [0, 0])
        self.assertGreater(self.read(Fake(1100, 1000), chunks=2)[1], .05)
        self.assertEqual(self.read(Fake(900, 1000), chunks=2), [0, 0])      # it rises

    def test_little_left(self):
        rows = int(SHORT/.4*1920)
        self.assertEqual(self.read(Fake(LEAST), left=rows-1), [0])
        self.assertGreater(self.read(Fake(LEAST), left=rows+1)[0], 0)
        # Behind others there is a rest all the same
        rests = self.read(Fake(LEAST), left=rows-1, chunks=9)
        self.assertEqual([rest > 0 for rest in rests], [(i+1)*.4 >= FRESH for i in range(9)])
        # And after a pause it is as in the beginning
        p = Pace([Fake(LEAST)], lambda: None)
        with patch.object(pace, 'time', NS(monotonic=lambda: self.now, sleep=self.sleep)):
            for gap, rests in (0, False), (0, False), (0, True), (PAUSE/2, True), (PAUSE*1.1, False), (0, False), (0, True):
                self.now += gap+1.2
                p.reads(1.2, 1920)
                self.assertEqual(p.rest(100) > 0, rests)

    def test_short_chunks(self):
        """Nobody looks before the cards have worked for a while, and then the rest is for all of that."""
        rests = self.read(Fake(LEAST), seconds=.051, chunks=12, parts=1)
        self.assertEqual([i for i, rest in enumerate(rests) if rest], [2, 5, 8, 11])
        self.assertAlmostEqual(rests[2], 3*.051*STEEP*NEAR/(LEAST+NEAR), 5)

    def test_no_cards(self):
        self.assertEqual(self.read(chunks=3), [0]*3)
        broken = Fake(1200)
        broken.mhz = lambda: (_ for _ in ()).throw(OSError(5, 'gone'))
        self.assertEqual(self.read(broken, chunks=3), [0]*3)

    def test_card(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for number, address in enumerate(('0000:01:00.0', '0000:02:00.0')):
                (root/'bus'/address).mkdir(parents=True)
                card = root/f'tenstorrent!{number}'
                card.mkdir()
                (card/'device').symlink_to(root/'bus'/address)
                (card/'tt_aiclk').write_text(f'{900+number}\n')
            with patch.object(weight_dma, 'chips', lambda tt: {0: (7, '0000:02:00.0'), 1: (8, '0000:01:00.0')}):
                a, b = pace.cards(None, [0, 1], root)
                self.assertEqual((a.mhz(), b.mhz(), a.device), (901, 900, '/dev/tenstorrent/1'))
            self.assertEqual(pace.cards(None, [0], root/'none'), [])


# For these both hosts have to come. What a host writes for its own cards and reads from them is its own affair: only one of two sends (nn/link.py).
ASKED = 'execute_trace', 'generic_op', 'synchronize_device'


class Two(unittest.TestCase):
    """Two hosts with one mesh. TT-Metal has both come when one waits for its cards (nn_fake.py does, too)."""
    def serve(self, r, prompts):
        r.wait_barrier(1)
        r.barrier_send({'op': 'batch'})
        for i, prompt in enumerate(prompts):
            r.fifo_send(request(f'r{i}', 20), prompt)
        done = r.wait_done([f'r{i}' for i in range(len(prompts))])
        r.wait_barrier(2)
        for i, prompt in enumerate(prompts):
            self.assertEqual(r.tokens(f'r{i}'), continued(prompt, len(r.tokens(f'r{i}'))))
        return done

    def prompts(self):
        return [text(random.Random(i), n) for i, n in enumerate((9000, 5000, 40, 3000))]

    def test_no_rests(self):
        """Not even if the cards of one of them have the lowest clock."""
        with patch.object(StepEngine, 'gauges', lambda e: [Fake(1350 if e.cards.rank else LEAST)]), patch.multiple(pace, EVERY=0, SHORT=0):
            r = ranks()
            self.assertEqual([x.driver.pace.cards for x in r.r], [[], []])
            done = self.serve(r, self.prompts())
        self.assertEqual(done['r0']['read']['cooled_s'], 0)
        r.shutdown(2)

    def test_one_alone(self):
        """What would happen otherwise: the reason for that."""
        with patch.object(nn_fake.Wires.__init__, '__defaults__', (1.,)), patch.multiple(pace, EVERY=0, SHORT=0):
            r = ranks()
            r.r[1].driver.pace = Pace([Fake(LEAST)], r.r[1].driver.model.drain)
            with self.assertRaisesRegex(Exception, 'hangs'):
                self.serve(r, self.prompts())

    def test_same_order(self):
        """Each host waits for some time of its own before every piece of a prompt. What it asks of its cards, and in which order, has to be the same."""
        asked = [], []

        def noted(name, real):
            def call(tt, *args, **kw):
                if tt.cards.wires:
                    asked[tt.cards.rank].append((name, args[1] if name == 'execute_trace' else None))
                return real(tt, *args, **kw)
            return call
        with patch.multiple(nn_fake.TT, **{name: noted(name, getattr(nn_fake.TT, name)) for name in ASKED}):
            r = ranks()
            for x in r.r:
                rng, driver = random.Random(x.driver.rank), x.driver
                driver._cool = lambda rng=rng: time.sleep(rng.choice((0, 0, .02))) or 0.
            for some in asked:
                del some[:]
            self.serve(r, self.prompts())
            a, b = (x.driver for x in r.r)
            self.assertEqual((a.steps, a.decisions, a.chunks_read), (b.steps, b.decisions, b.chunks_read))
            r.shutdown(2)
        self.assertGreater(len(asked[0]), 50)
        self.assertEqual(*asked)


@unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'a simulated card has no clock')
class OnCards(unittest.TestCase):
    def check(self, gauges, count):
        self.assertEqual(len(gauges), count)
        self.assertEqual(len({card.device for card in gauges}), count)
        for card in gauges:
            print(card.device, card.mhz(), 'MHz', flush=True)
            self.assertTrue(LEAST <= card.mhz() <= 1350)

    def test_nn(self):
        c = cards()
        self.addCleanup(c.close)
        self.check(c.gauges(), c.per_host)

    @unittest.skipUnless(count() == LAYOUT.cards, 'as many cards as DeepSeek V4.1 has on a host, and one host')
    def test_v41(self):
        from rapidtt.v41.card_mesh import Blackhole
        from rapidtt.v41.executor import Executor
        board = Blackhole(None)
        self.addCleanup(board.close, lambda: None)
        self.check(Executor.gauges(NS(device=board)), LAYOUT.cards)


if __name__ == '__main__':
    unittest.main()
