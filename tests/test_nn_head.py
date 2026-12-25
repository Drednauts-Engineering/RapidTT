"""The choice of a token on the cards (nn/head.py) against NumPy: tools/sim 2 -m unittest tests.test_nn_head"""
from contextlib import nullcontext
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nn.head import Head, Order, Turned
from rapidtt.nn.rows import Rows, Run
from rapidtt.nn.weights import Weights, Writer
from tests.on_cards import cards
from tests.test_nn_matrix import bf16, get, here, large, on_host, put, recorded
from tools.convert import turned

# 138 tiles. On 22 cores there are columns of zeros behind the part of a card, be it one of 1, 2 or 4, and the last one of 4 has fewer words.
WORDS, INPUTS = 4396, 256


def logits(rng):
    """[32, WORDS]: what the head makes of the 32 rows of x."""
    y = rng.standard_normal((32, WORDS), 'f')*3
    y[1] = -1-np.abs(y[1])
    y[2, [3400, 41, 300, WORDS-1]] = 40     # of equal ones the first, on one card and on several
    y[3] = -7
    y[4, WORDS-1] = 50
    y[5] = -np.arange(1, WORDS+1)/1024
    y[6, [33, 3200]] = 40               # and 33 gets a little less
    y[7] = -np.abs(y[7])-1
    y[7, [255, 256]] = -.5              # the last word of a group of columns, or the first one behind it
    for row in y[8:]:
        row[rng.choice(WORDS, 4, replace=False)] = 40
    y[8:16] -= 60
    y[20:28] = np.round(y[20:28])       # many equal ones
    return bf16(y)


def digits(cards, x):
    """A line in FP32: [rows, columns] from every card of this host."""
    shards = x.cpu().to(cards.tt.ROW_MAJOR_LAYOUT).host_buffer()
    return [np.asarray(shards.get_shard(cards.tt.MeshCoordinate(*divmod(i, cards.shape[1]))).__array__()).view('<f4').reshape(x.shape[-2], x.shape[-1]) for i in here(cards)]


@unittest.skipUnless(os.environ.get('RAPIDTT_TTNN'), 'cards')
class Choice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cards = cards(trace_bytes=32 << 20)
        cls.addClassCleanup(cls.cards.close)
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        rng, writer = np.random.default_rng(6), Writer(Path(folder.name)/'set', {})
        cls.want = logits(rng)
        table = bf16(rng.standard_normal((INPUTS, WORDS), 'f'))
        table[:32], table[32:64] = cls.want, 0
        table[32+6, 33] = -1
        writer.add('head', table, 'bf16')
        any_ = rng.standard_normal((INPUTS, WORDS), 'f')
        any_[:, 700:720] = any_[:, 40:60]   # equal ones, on one card or on two
        for name, format in ('plain', 'bfp8'), ('copy', 'bfp4'):
            writer.add(name, any_, format)
        writer.close()
        cls.want[6, 33] -= 2**-14       # which BF16 does not have
        cls.x = np.zeros((32, INPUTS), 'f')
        cls.x[range(32), range(32)], cls.x[range(32), range(32, 64)] = 1, 2**-14
        cls.grid, cls.weights = cls.cards.grid, Weights(Path(folder.name)/'set')

    def test_choice(self):
        """All of it recorded with an x, and then run with another one."""
        cards = self.cards
        self.addCleanup(setattr, cards, 'grid', cards.grid)
        cards.grid = cards.tt.CoreCoord(self.grid.x, 2)
        head = Head(cards, self.weights, 'head')
        each, zeros = head.words, head.width-head.words
        self.assertGreater(zeros, 0)
        for rows in 8, 32:
            x, want = put(cards, [np.zeros((rows, INPUTS), 'f')]*cards.n), self.want[:rows]
            order = np.argsort(-want, 1, kind='stable')[:, :16]
            with recorded(cards, lambda: (head.step(x), head.pick(x), head.top(x, 16))) as ((logits, best, (tokens, values)), again):
                for got, token in zip(cards.read(best), cards.read(tokens)):
                    np.testing.assert_array_equal(got, 0)       # equal logits, and those behind the last word
                    np.testing.assert_array_equal(token[0, 0], [range(16)]*rows)
                cards.tt.copy_host_to_device_tensor(on_host(cards, [self.x[:rows]]*cards.n), x)
                again()
                for i, got in zip(here(cards), get(cards, logits)):
                    part = np.pad(bf16(want), ((0, 0), (0, cards.n*each-WORDS)))[:, i*each:][:, :each]
                    np.testing.assert_array_equal(got, np.pad(part, ((0, 0), (0, zeros))))
                for got in cards.read(best):
                    np.testing.assert_array_equal(got.reshape(rows, 1), order[:, :1])
                for token, value in zip(cards.read(tokens), cards.read(values)):
                    np.testing.assert_array_equal(token[0, 0], order)
                    np.testing.assert_array_equal(value[0, 0], np.take_along_axis(want, order, 1))

    def test_groups(self):
        """Cores that have more columns than there is room for in DST at a time, and one of its own for every row."""
        cards = self.cards
        cards.grid = cards.tt.CoreCoord(max(10//cards.n, 2), 1)
        try:
            head = Head(cards, self.weights, 'head')
        finally:
            cards.grid = self.grid
        self.assertEqual(head.each, {1: 14, 2: 14, 4: 18}[cards.n])
        for rows in range(8, 16), range(20, 28), range(32):
            x, want = put(cards, [self.x[rows]]*cards.n), self.want[rows]
            order = np.argsort(-want, 1, kind='stable')
            for got in cards.read(head.pick(x)):
                np.testing.assert_array_equal(got[0, 0], order[:, :1])
            for k in 3, 16:
                for token, value in zip(*(cards.read(t) for t in head.top(x, k))):
                    np.testing.assert_array_equal(token[0, 0], order[:, :k])
                    np.testing.assert_array_equal(value[0, 0], np.take_along_axis(want, order[:, :k], 1))

    def test_first(self):
        """A matrix of which only the first words are there."""
        cards, x = self.cards, put(self.cards, [self.x[:8]]*self.cards.n)
        for first in 2048, 3000:                            # whole tiles of words, and not
            head, order = Head(cards, self.weights, 'head', first=first), np.argsort(-self.want[:8, :first], 1, kind='stable')
            self.assertEqual((head.words, head.vocabulary), (-(-first//32//cards.n)*32, first))
            for got in cards.read(head.pick(x)):
                np.testing.assert_array_equal(got[0, 0], order[:, :1])
            for got in cards.read(head.top(x, 3)[0]):
                np.testing.assert_array_equal(got[0, 0], order[:, :3])

    def test_ranges(self):
        """The words behind a gap keep their numbers, even on the far card and at the very end. Of ties still the first."""
        cards, x = self.cards, put(self.cards, [self.x]*self.cards.n)
        first, start = 1056, 3200
        head = Head(cards, self.weights, 'head', first=first, more=(start, WORDS))
        ids = np.r_[:first, start:WORDS]
        want = ids[np.argsort(-self.want[:, ids], 1, kind='stable')[:, :3]]
        for got in cards.read(head.pick(x)):
            np.testing.assert_array_equal(got[0, 0], want[:, :1])
        for token, value in zip(*(cards.read(t) for t in head.top(x, 3))):
            np.testing.assert_array_equal(token[0, 0], want)
            np.testing.assert_array_equal(value[0, 0], np.take_along_axis(self.want, want, 1))

    def test_two_steps(self):
        """With a copy of the matrix in fewer bits pick() finds the same words as without."""
        cards, rng = self.cards, np.random.default_rng(9)
        self.addCleanup(setattr, cards, 'grid', cards.grid)
        cards.grid = cards.tt.CoreCoord(self.grid.x, 2)
        head, two = (Head(cards, self.weights, 'plain') for _ in range(2))
        two.copy, two.reach = Head(cards, self.weights, 'copy'), 20.
        fine, coarse = (self.weights.values(name) for name in ('plain', 'copy'))
        for rows in 8, 32:
            x = rng.standard_normal((rows, INPUTS), 'f')
            x[1] = fine[:, 50]                              # the first of two that are equal, and much better than all others
            x[2] = fine[:, 3000]+fine[:, 41]                # two that are nearly as good
            x[3], x = 0, bf16(x)                            # a row that is not there
            y, z, each = x @ fine, x @ coarse, head.words
            # Where the copy leaves the best word out nobody can find it. With these random numbers that is nearly nowhere.
            on_card = y.argmax(1)//each
            there = np.array([(z[r, c*each:(c+1)*each] > z[r, y[r].argmax()]).sum() < two.many and z[r, c*each:(c+1)*each].max()-z[r, y[r].argmax()] < two.reach
                              for r, c in enumerate(on_card)])
            self.assertGreaterEqual(there.sum(), rows-1)
            line = put(cards, [x]*cards.n)
            for want, got in zip(cards.read(head.pick(line)), cards.read(two.pick(line))):
                other = z.argmax(1)[:, None] != want[0, 0]
                print(f'{rows} rows: the copy likes another word better in {other.sum()}, looked at again: {(got[0, 0] != want[0, 0])[there].sum()} differ', flush=True)
                np.testing.assert_array_equal(got[0, 0][there], want[0, 0][there])

    def test_tied_copy(self):
        """All 16 candidates tie in four bits, but word 7 wins in eight."""
        cards = self.cards
        table = np.zeros((INPUTS, 32*cards.n), 'f')
        table[0, :16], table[0, 7] = 1, 1.0625
        with tempfile.TemporaryDirectory() as folder:
            writer = Writer(Path(folder)/'set', {})
            writer.add('plain', table, 'bfp8')
            writer.add('copy', table, 'bfp4')
            writer.close()
            weights = Weights(Path(folder)/'set')
            head = Head(cards, weights, 'plain')
            head.copy = Head(cards, weights, 'copy')
        x = np.zeros((8, INPUTS), 'f')
        x[:, 0] = 1                 # even where the step has no rows: these must not be rescored
        rows = Rows(cards, 8)
        rows.send([Run(0, 0, [1])])
        for got in cards.read(head.pick(put(cards, [x]*cards.n), rows)):
            np.testing.assert_array_equal(got.ravel(), [7, 0, 0, 0, 0, 0, 0, 0])

    def test_turned(self):
        """A copy in four bits and two, for turned inputs: it finds the words that count, also those of a draft with half of the inputs, whose lists begin with 0 on every card, and with a part
        of the rows in L1."""
        cards, rng = self.cards, np.random.default_rng(12)
        scale = np.where(np.arange(INPUTS) < 40, 1., .02).astype('f')                          # few directions matter, and the matrix does not say which: they are turned
        some = np.linalg.qr(rng.standard_normal((INPUTS, INPUTS)))[0].astype('f')
        plain = rng.standard_normal((INPUTS, WORDS), 'f')
        x = (rng.standard_normal((32, INPUTS), 'f')*scale) @ some.T
        with patch.object(turned, 'UPPER', 64), tempfile.TemporaryDirectory() as folder:
            writer = Writer(Path(folder)/'set', {})
            writer.add('head', plain, 'bfp8')
            writer.add('draft.head', plain, 'bfp4')
            writer.close()
            turned.add(Path(folder)/'set', turned.second((rng.standard_normal((4096, INPUTS), 'f')*scale) @ some.T))
            weights = Weights(Path(folder)/'set')
            self.assertEqual([weights.format(name) for name in turned.NAMES], ['bfp8', 'bfp4', 'bfp2'])
            cards.grid = cards.tt.CoreCoord(max(8//cards.n, 2), 1)          # so a core has nine columns and more
            try:
                head, two = (Head(cards, weights, 'head') for _ in range(2))
                two.use(Turned(cards, weights))
                words, more = 1056, (3200, 4352)
                draft, half = (Head(cards, weights, 'draft.head', words, more) for _ in range(2))
                half.copy = Turned(cards, weights, words, more, rows=4)
            finally:
                cards.grid = self.grid
        for rows in 8, 32:
            line = put(cards, [bf16(x[:rows])]*cards.n)
            for a, b in (head, two), (draft, half):
                for want, got in zip(cards.read(a.pick(line)), cards.read(b.pick(line))):
                    np.testing.assert_array_equal(got, want)
        line, copy = put(cards, [bf16(x[:8])]*cards.n), half.copy
        want = cards.read(draft.pick(line))
        self.assertEqual(copy.piece[0], 1)
        for kept in 4, 3, 2, 1:                                 # of both matrices, or of the first one
            with copy.keep(kept):
                copy.refill()
                for a, b in zip(want, cards.read(half.pick(line))):
                    np.testing.assert_array_equal(b, a)

    def test_shared(self):
        """A head and its copy with the words of a draft on the cores that have them in the head of the draft. The rows of these come from the table of the draft, and those of the other words from one of
        their own. Rows for which hundreds of words are nearly as good as the first one get the right one, too, and the logits come back in the order of the words."""
        cards, rng, words, more = self.cards, np.random.default_rng(14), 1024, (3200, 4352)
        scale = np.where(np.arange(INPUTS) < 40, 1., .02).astype('f')
        some = np.linalg.qr(rng.standard_normal((INPUTS, INPUTS)))[0].astype('f')
        x = (rng.standard_normal((32, INPUTS), 'f')*scale) @ some.T
        x[[2, 5, 11, 30]] *= np.array([.12, .03, .06, .1], 'f')[:, None]        # all words are nearly as good
        x = bf16(x)
        with patch.object(turned, 'UPPER', 64), tempfile.TemporaryDirectory() as folder:
            writer, every = Writer(Path(folder)/'set', {}), rng.standard_normal((INPUTS, more[1]), 'f')
            writer.add('head', every, 'bfp8')
            writer.add('draft.head', every, 'bfp4')
            writer.close()
            turned.add(Path(folder)/'set', turned.second((rng.standard_normal((4096, INPUTS), 'f')*scale) @ some.T))
            weights = Weights(Path(folder)/'set')
            exact = x @ weights.values('head')
            self.assertGreater((exact > exact.max(1, keepdims=True)-3).sum(1).max(), 1000)
            for wide in {1: (8, 7), 2: (4, 3), 4: (2,)}[cards.n]:                               # with all columns full, and without
                cards.grid = cards.tt.CoreCoord(wide, 1)
                try:
                    order = Order.of(cards, more[1], words, more)
                    plain, head = Head(cards, weights, 'head'), Head(cards, weights, 'head', order=order)
                    few, again = (Head(cards, weights, 'draft.head', words, more, order=o) for o in (None, order.draft))
                    again.use(draft := Turned(cards, weights, words, more, rows=4, order=order.draft))
                    head.use(copy := Turned(cards, weights, order=order, draft=draft))
                finally:
                    cards.grid = self.grid
                self.assertEqual((order.constants['theirs'], draft.piece[0]), (draft.each, 1))  # with fewer than eight columns two rows are one page, and there is no table
                np.testing.assert_array_equal(np.sort(order.places[order.places >= 0]), np.arange(more[1]//32))
                lines = {rows: put(cards, [x[:rows]]*cards.n) for rows in (8, 32)}
                want = {rows: cards.read(plain.pick(line)) for rows, line in lines.items()}
                asked = {rows: cards.read(few.pick(line)) for rows, line in lines.items()}
                for rows, line in lines.items():
                    for a, b in zip(asked[rows], cards.read(again.pick(line))):
                        np.testing.assert_array_equal(b, a)
                for rows, line in lines.items():
                    np.testing.assert_array_equal(want[rows][0].reshape(-1), exact[:rows].argmax(1))
                    for a, b in zip(want[rows], cards.read(head.pick(line))):
                        np.testing.assert_array_equal(b, a)
                few = Rows(cards, 8)
                few.send([Run(0, 0, [1, 2, 3])])
                for a, b in zip(want[8], cards.read(head.pick(lines[8], few))):
                    np.testing.assert_array_equal(b[0, 0], np.pad(a[0, 0, :3], ((0, 5), (0, 0))))
                for theirs, ours in (4, 0), (0, 3), (4, 8), (3, 2), (2, 5), (1, 1):
                    with draft.keep(theirs) if theirs else nullcontext(), copy.keep(ours) if ours else nullcontext():
                        for one in (draft, copy):
                            if one.near:
                                one.refill()
                        for h, best in (head, want), (again, asked):
                            for a, b in zip(best[8], cards.read(h.pick(lines[8]))):
                                np.testing.assert_array_equal(b, a)
                head.copy = None                            # without one the head itself says which words are near
                for a, b in zip(want[8], cards.read(head.pick(lines[8]))):
                    np.testing.assert_array_equal(b, a)
                both = [digits(cards, h.scores(lines[8])) for h in (plain, head)]
                for card, a, b in zip(here(cards), *both):
                    out = np.full((8, more[1]), np.nan, 'f')
                    for r in range(8):
                        order.arrange(b[r], card, out[r])
                    every = np.full((8, more[1]), np.nan, 'f')
                    every[:, card*plain.words:(card+1)*plain.words] = a[:, :plain.words]
                    there = ~np.isnan(out) & ~np.isnan(every)
                    np.testing.assert_array_equal(out[there], every[there])
                    self.assertTrue(cards.n > 1 or there.all())

    def test_partial(self):
        """One card's quarter of the Flash draft head. Part of every column comes from L1, the rest from GDDR."""
        cards, rng, kept = self.cards, np.random.default_rng(17), 112
        if cards.n != 1:
            self.skipTest('one card')
        with tempfile.TemporaryDirectory() as folder:
            writer = Writer(Path(folder)/'set', {})
            large(writer, rng, 'head', 5632, 32768)
            writer.close()
            head = Head(cards, Weights(Path(folder)/'set'), 'head')
        x = rng.standard_normal((8, 5632), 'f')
        x[0], x[1, kept*32:], x[2, :kept*32] = 0, 0, 0      # ties, only L1, only GDDR
        line = put(cards, [x])
        want = head.pick(line), *head.top(line, 16)
        with head.keep(kept):
            head.refill()
            got = head.pick(line), *head.top(line, 16)
            for before, after in zip(want, got):
                np.testing.assert_array_equal(cards.read(before)[0].view('<u4'), cards.read(after)[0].view('<u4'))

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'too large')
    def test_size(self):
        """The head of Glimmer: is there room for it on a card, and how long does it take?"""
        cards, rng = self.cards, np.random.default_rng(8)
        with tempfile.TemporaryDirectory() as folder:
            writer = Writer(Path(folder)/'set', {})
            columns, w = large(writer, rng, 'head', 6656, 202048)
            writer.close()
            head = Head(cards, Weights(Path(folder)/'set'), 'head')
        for rows in 8, 32:
            x = np.zeros((rows, 6656), 'f')
            x[:, columns] = bf16(rng.standard_normal((rows, 160), 'f'))
            want, x = x[:, columns] @ w, put(cards, [x]*cards.n)
            best, off = -np.sort(-want, 1)[:, :16], .005*want.std()         # so much the logits may be wrong
            for name, f in dict(step=lambda: head.step(x), pick=lambda: head.pick(x), top=lambda: head.top(x, 16)).items():
                with recorded(cards, f) as (out, again):
                    again()
                    print(f'{cards.n} cards, {rows} rows, {name}: {again(5):.0f} us')
                    if name == 'step':
                        continue
                    tokens, values = (out, None) if name == 'pick' else out
                    for got in cards.read(tokens):
                        logits = np.take_along_axis(want, got.reshape(rows, -1).astype(int), 1)
                        self.assertLess(np.abs(logits-best[:, :logits.shape[1]]).max(), off)
                    for got in cards.read(values) if name == 'top' else ():
                        self.assertLess(np.abs(got.reshape(rows, 16)-best).max(), off)


if __name__ == '__main__':
    unittest.main()
