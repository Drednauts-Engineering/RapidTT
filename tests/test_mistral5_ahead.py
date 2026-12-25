"""Mistral 5 with weights that the memory brings before their turn (nn/ahead.py), against the same steps when the cores read all of them: the same bits, and
the time of both.

    python3 -B -m tools.measure --passes time --cards 2 --minutes 5 --test tests.test_mistral5_ahead.Nano.test_both                 # or 4
    python3 -B -m tools.measure --passes time --cards 4 --minutes 6 --test tests.test_mistral5_ahead.Flash.test_steps               # and test_steps_alone"""
import os
import time
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nn import tiers
from rapidtt.nn.engine import Program
from rapidtt.nn.weights import TILE_BYTES
from tests import test_mistral5_speed as speed
from tests.nn_twins import twins
from tools import measure

RING = 140 << 10                    # beside the chunks, and the encoder of images (tests/test_nn_whole.py)
KINDS = ('1 row', 1, 1), ('8 sequences', 8, 1), ('8 sequences with 4 rows each', 8, 4)


def as_in_the_server(make, places=3320):
    """tiers.homes(), make, for an engine without chunks that shall have as few places for experts on a card as Flash has beside its chunks and the encoder of
    images (tests/test_nn_whole.py)."""
    def homes(cards, weights, layers, used=None, reserve=0, chunks=False, **options):
        name, shape = layers[0]
        mine = 2*shape.io//32*shape.inner//32*TILE_BYTES[weights.format(name+'.up')]//cards.hosts           # bytes that a card has of an expert
        free = cards.tt.get_memory_view(cards.mesh, cards.tt.BufferType.DRAM).largest_contiguous_bytes_free_per_bank*tiers.BANKS
        return make(cards, weights, layers, used, reserve=max(reserve, free-places*mine), chunks=True, **options)
    return homes


class Both:
    def ready(self, start):
        """start(): makes the engine."""
        with twins() as read:
            start()
        self.read = read(self.engine)
        if not self.mesh.ahead:
            self.skipTest('one card, or the simulator, which has no cores in the memory')
        ring, memory = self.mesh.ahead, self.mesh.tt.get_memory_view(self.mesh.mesh, self.mesh.tt.BufferType.L1)
        print(f'a ring of {ring.size} bytes on {ring.cores} cores for {len(ring.matrices)} matrices, {ring.rings[0].more} blocks of zeros. '
              f'{memory.largest_contiguous_bytes_free_per_bank} bytes of L1 are free in one piece', flush=True)

    def same_bits(self, ids, widths=(32, 1, 8, 5, 1, 32, 1, 1, 32, 8, 8, 1)):
        """The logits of two sequences with the same text, one in each kind of steps, in all widths, and between them drafts, which read their weights, and
        chunks of a third sequence."""
        e, (a, b, c, *_), at = self.engine, self.sequences, 0
        for i, n in enumerate(widths):
            rows, at = ids[at:at+n], at+n
            if e.chunk_rows and i % 4 == 1:
                c.tokens.clear()
                self.fill(c, ids, 60+i)
            got = np.array(e.run([a], [rows], True, full=True))
            if e.draft_block and i % 3 == 2:
                self.propose({a: int(got[-1].argmax())})
            with patch.dict(e.programs, self.read):
                want = np.array(e.run([b], [rows], True, full=True))
            np.testing.assert_array_equal(got, want, f'step {i}, {n} rows')
        print(f'{self.mesh.n} cards: the same bits in {len(widths)} steps, {at} rows', flush=True)


class Small(Both, speed.Speed):
    def check(self, name):
        toy = speed.Toy(name)
        self.ready(lambda: self.make(name, toy.model, toy.weights, 64 << 20, 1 << 16, 256, block=toy.model.draft.depth, brought=RING))
        self.same_bits((toy.answers['ids'].tolist()*4)[:200])

    def test_nano(self):
        self.check('nano')

    def test_flash(self):
        self.check('flash')


class Nano(Both, speed.Nano):
    locals().update({name: None for name in dir(speed.Nano) if name.startswith('test_')})

    def test_both(self):
        """And the chunks of an engine that has the ring."""
        found = []
        self.ready(lambda: found.extend(self.start((1 << 17)+(36 << 10), block=3, brought=RING, chunks=self.ROWS)))
        answers, begin, short = found
        self.read_long(answers)
        texts, long = self.corpus(speed.FRESH)[1], sum(self.corpus(range(32))[1], [])
        for rows in self.ROWS:
            self.chunk_times(long, rows, self.PLACES if rows == self.ROWS[-1] else self.PLACES[:2])

        def again():
            for s in self.sequences:
                s.tokens.clear()
        again()
        self.compare(self.feed(short), answers, begin)
        again()
        self.same_bits(texts[0])
        again()
        for name, some, rows in KINDS:
            for kind, programs in ('read', self.read), ('brought', {}):
                with patch.dict(self.engine.programs, programs):
                    measure.step(self.mesh, f'{self.name}, {name}, {kind}', self.along(texts[:some], rows=rows))

    def test_sizes(self):
        """How large the ring should be: steps of all kinds with rings of several sizes, one after the other."""
        self.start(block=3, brought=RING)
        e, texts = self.engine, self.corpus(speed.FRESH)[1]
        for kb in 200, 320, 448:
            if kb << 10 != RING:                        # what was recorded before is not used any more
                e.net.ahead.close()
                e.net.bring(kb << 10)
                fresh = {key: Program(self.mesh, e.programs[key].run) for key in ((n, 'ids') for n in e.widths)}
                for work in Program.compile, Program.record:
                    for (n, _), p in fresh.items():
                        e._send_words(n, n)
                        work(p)
                e.programs.update(fresh)
            for name, some, rows in KINDS:
                measure.step(self.mesh, f'{self.name}, {name}, a ring of {e.net.ahead.size >> 10} KB', self.along(texts[:some], rows=rows))


class Flash(Both, speed.Flash):
    """Most of its experts live in the RAM of the hosts, and come while a step computes."""
    locals().update({name: None for name in dir(speed.Flash) if name.startswith('test_')})

    def steps(self):
        """What a step takes for eight people and for one, while the cores read all weights and with the ring. It takes more than three minutes to load the
        experts, of the six minutes that the test has: so there are no programs for chunks and for drafts, but as many places for experts as in the server."""
        self.enterContext(patch.object(tiers, 'homes', as_in_the_server(tiers.homes)))
        self.ready(lambda: self.start(brought=RING))
        (names, fresh), kinds = self.corpus(speed.FRESH), {'read': self.read, 'brought': {}}

        def with_kind(kind, what):
            with patch.dict(self.engine.programs, kinds[kind]):
                return what()

        def read_all():
            begun = time.monotonic()
            step = self.along(fresh, 256)
            self.engine.drain()
            print(f'8 sequences with 4 rows each, read: {1e3*(time.monotonic()-begun)/64:.2f} ms a step, the first 64 steps', flush=True)
            self.with_copies('8 sequences, read', step)
            self.with_copies('8 sequences, read, 64 steps later', step, lambda step: [step() for _ in range(192)])
            return step
        step = with_kind('read', read_all)              # first of all: then the experts are where they are in every engine at the beginning
        for alone in None, 1, 2:                        # all of them, and then one
            if self.time_for(12):
                if alone:
                    step = with_kind('read', lambda: self.along([fresh[alone]], 256))
                title = f'1 sequence, {names[alone]}' if alone else '8 sequences'
                for kind in 2*('brought', 'read'):      # they go on with the same texts
                    with_kind(kind, lambda: self.with_copies(f'{title}, {kind}, in turns', step, lambda step: [step() for _ in range(48)]))

    def test_steps(self):
        self.steps()

    def test_steps_alone(self):
        """The same while the fast card of each host brings all experts that are missing, and the other one only those that are exchanged."""
        self.enterContext(patch.object(tiers.Homes, 'slow', lambda *_: False))
        self.steps()

    def test_both(self):
        self.ready(lambda: self.start((1 << 17)+(20 << 10), block=3, brought=RING, chunks=self.ROWS))
        names, fresh = self.corpus(speed.FRESH)
        self.same_bits(fresh[0])
        for name, some in (f'1 sequence, {names[1]}', fresh[1:2]), ('8 sequences', fresh):
            for kind, programs in 2*(('read', self.read), ('brought', {})):
                with patch.dict(self.engine.programs, programs):
                    self.with_copies(f'{name}, {kind}', self.along(some, 256))
        self.chunk_speed(sum(self.corpus(range(32))[1], []), 8192, 16384)
        for kind, programs in ('read', self.read), ('brought', {}):
            if self.time_for(20):
                with patch.dict(self.engine.programs, programs):
                    measure.step(self.mesh, f'{self.name}, 1 row, {kind}', self.along(fresh[1:2], 256))


if __name__ == '__main__':
    unittest.main()
