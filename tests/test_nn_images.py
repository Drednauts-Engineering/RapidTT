"""Images in the prompts of a model on nn/, without cards: which embeddings its chunks get, and where the rows are for a RoPE that sees them."""
import random
import unittest
from types import SimpleNamespace as NS

import numpy as np

from rapidtt.engine import Sequence, complete
from rapidtt.images import FIRST, Grid
from rapidtt.link import Alone
from rapidtt.nets.mistral5 import Mistral5
from rapidtt.nn.engine import Chunks, Net, StepEngine
from rapidtt.nn.rows import Rows
from rapidtt.nn.turns import Turns
from rapidtt.spec.state import State
from tests.nn_fake import Fake
from tests.nn_toy import as_line

HIDDEN = 8


def official(prompt, cells):
    """get_rope_index() of Transformers for Qwen4. cells: base of an image -> rows and columns of its tokens."""
    at, i, out = 0, 0, []
    while i < len(prompt):
        if prompt[i] < FIRST:
            n = next((k for k, t in enumerate(prompt[i:]) if t >= FIRST), len(prompt)-i)
            out.append(np.tile(at+np.arange(n), (3, 1)))
            at += n
        else:
            down, right = cells[prompt[i]]
            n = down*right
            out.append(at+np.stack(np.meshgrid([0], range(down), range(right), indexing='ij')).reshape(3, -1))
            at += max(down, right)
        i += n
    return np.concatenate(out, 1)


def text(rng, n):
    return [rng.randrange(100, 30000) for _ in range(n)]


class TurnsTest(unittest.TestCase):
    def test_as_the_release(self):
        """Whatever pieces a sequence comes in, and after rows were taken back."""
        rng = random.Random(1)
        for _ in range(60):
            turns, prompt, base, cells = Turns(), text(rng, rng.randint(1, 50)), FIRST, {}
            for _ in range(rng.randint(0, 4)):
                cells[base] = down, right = rng.randint(1, 9), rng.randint(1, 9)
                turns.add(base, NS(cells=(down, right)))
                prompt += [*range(base, base+down*right), *text(rng, rng.randint(0, 30))]       # one can follow the other at once
                base += down*right
            want, at = official(prompt, cells), 0
            for _ in range(30):
                n = min(rng.randint(1, 60), len(prompt)-at)
                np.testing.assert_array_equal(turns.rows(3, at, n, prompt[:at+n]), want[:, at:at+n])
                at += n
                if at == len(prompt) or rng.random() < .3:
                    at = rng.randrange(at)
            n = len(prompt)
            self.assertEqual(turns.rows(3, n, 1, prompt).tolist(), [[want[:, -1].max()+1]]*3, 'a draft behind the text')
            turns.forget(3)
            self.assertEqual(turns.rows(3, 0, 1, [5]).tolist(), [[0]]*3)


class Seen(Net):
    """Notes what its programs find in the tables: a chunk at its beginning and at its end."""
    widths, chunks, turns = (1, 4, 16), (64, 256), True
    vocab, context = FIRST, 1 << 20

    @classmethod
    def planes(cls):
        return State({})

    def __init__(self, cards, weights, state):
        self.cards, self.tt, self.log = cards, cards.tt, []

    def step(self, rows):
        self.tt.write(lambda table: self.log.append(('step', *(table[0, rows.at[f]:][:table[0, 0]].tolist() for f in ('token', 'position', 'turn')))),
                      rows.table)

    def logits(self, x):
        return self.tt.op(lambda: np.zeros((1, 1, 1, self.vocab), 'f'), 'bfloat16')

    def scores(self, x):
        return as_line(self.tt, self.logits(x))

    def prefill(self, rows):
        def note(part):
            def run(table, token, turn, given):
                n, _, slot, start = table[0, :4].tolist()
                self.log.append((part, slot, start, token[0, :n].copy(), turn[0, :, :n].copy(), given[0].copy()))
            self.tt.write(run, rows.table, rows.token, rows.turn, rows.given)
        note('begin')
        yield
        note('end')


class Parted(Seen):
    """As Mistral 5: the rows of a chunk of more than `part` go to tables of the net, some to each."""
    part, block, parts, feed = 64, 0, Mistral5.parts, Mistral5.feed
    homes = None                    # all experts on the cards: feed() has no steps of the memory to keep going

    def __init__(self, cards, weights, state):
        super().__init__(cards, weights, state)
        self.rooms = {(self.part, i): (None, None, None) for i in range(4)}
        self.spreads = self.tables = {256: [Rows(cards, self.part, given=HIDDEN) for _ in range(4)]}

    def prefill(self, rows):
        for part in self.parts(rows):
            t = part.rows
            self.tt.write(lambda table, token, given: self.log.append((table[0, 3], token[0, :table[0, 0]].copy(), given[0].copy())), t.table, t.token, t.given)
        yield


class Encoder:
    hidden, tokens, beside = HIDDEN, 1024, 0

    def __init__(self, cards, weights):
        pass

    @staticmethod
    def bytes(cards, weights):
        return 0

    def rows(self, grid, pixels):
        yield 40
        return (np.arange(grid.tokens*HIDDEN).reshape(-1, HIDDEN)+1000*int(pixels[0, 0, 0])).astype('<u2')

    def close(self):
        pass


class Engine(unittest.TestCase):
    net = Seen

    def setUp(self):
        self.rng, self.pictures, self.cells = random.Random(2), {}, {}
        self.engine = StepEngine(Fake(), Alone(), self.net, None, slots=3, pool_tokens=8*4096, encoder=Encoder)
        self.addCleanup(self.engine.close)
        self.feeder, self.log = Chunks(self.engine), self.engine.net.log
        self.log.clear()

    def picture(self, down, right):
        """The IDs of a new image."""
        base = FIRST+sum(map(len, self.pictures.values()))
        grid = Grid(2*down, 2*right)
        grid = NS(rows=grid.rows, columns=grid.columns, tokens=down*right, cells=(down, right))
        number = len(self.pictures)+1
        self.engine.add_image(base, grid, np.full((1, 1, 3), number))
        self.pictures[base] = 1000*number+np.arange(down*right*HIDDEN).reshape(-1, HIDDEN)
        self.cells[base] = down, right
        return list(range(base, base+down*right))

    def encode(self, prompt):
        complete(self.engine.encode_image(prompt))

    def wanted(self, prompt, position):
        """The bits of the embedding at a position, or the token there."""
        t = prompt[position]
        if t < FIRST:
            return t
        base = max(b for b in self.pictures if b <= t)
        return self.pictures[base][t-base].tolist()

    def check(self, entry, prompt, first, n):
        _, _, start, token, turn, given = entry
        self.assertEqual((start, len(token)), (first, n))
        bits = given.view('<u4') >> 16
        got = [int(t) if t < FIRST else bits[t-FIRST].tolist() for t in token.tolist()]
        self.assertEqual(got, [self.wanted(prompt, p) for p in range(first, first+n)])
        np.testing.assert_array_equal(turn, official(prompt, self.cells)[:, first:first+n])

    def test_a_prompt(self):
        """The rows of images are behind the vocabulary, and stay there until the chunk is over, whatever others do meanwhile."""
        e, rng = self.engine, self.rng
        self.assertEqual({n: rows.given and rows.given.shape for n, rows in e.rows.items()}, {1: None, 4: None, 16: None, 64: (1, 65, HIDDEN), 256: (1, 257, HIDDEN)})
        a, b, c = self.picture(5, 30), self.picture(3, 3), self.picture(20, 11)
        prompt = [*text(rng, 40), *a, *b, *text(rng, 77), *c, *text(rng, 90)]
        self.encode(prompt)
        s, other = Sequence(), Sequence()
        e.reserve([s, other])
        for q in (s, other):
            e.paged_kv.allocate_for_slot(e.slots[q], 2048)
        plan = [(at, min(256, len(prompt)-1-at)) for at in range(0, len(prompt)-1, 256)]
        self.assertGreater(len(plan), 2)
        for first, n in plan:
            self.log.clear()
            for _ in self.feeder.run_chunk(prompt, first, n, slot=e.slots[s]):
                e.run([other], [text(rng, 3)], False)
                with self.assertRaises(ValueError):
                    next(self.feeder.run_chunk(prompt, 0, 64, slot=e.slots[other]))
            chunks = [entry for entry in self.log if entry[0] != 'step']
            self.assertEqual([entry[0] for entry in chunks], ['begin', 'end'])
            for entry in chunks:
                self.check(entry, prompt, first, n)
            s.tokens.extend(prompt[first:first+n])
        # Behind the images a step has one number for each row. It counts on behind the largest one before it.
        self.log.clear()
        e.run([s], [prompt[-1:]], False)
        e.run([s], [text(rng, 4)], False)
        del s.tokens[-3:]
        e.run([other, s], [text(rng, 1), text(rng, 2)], False)
        last, turns = int(official(prompt, self.cells)[0, -1]), [entry[3] for entry in self.log]
        self.assertEqual(turns, [[last], list(range(last+1, last+5)), [len(other.tokens)-1, last+2, last+3]])

    def test_the_row_behind_a_chunk(self):
        """A draft model of a release may want to know which token follows each row."""
        e, sent = self.engine, []
        prompt = [*text(self.rng, 60), *self.picture(4, 5), *text(self.rng, 9)]
        self.encode(prompt)
        s = Sequence()
        e.reserve([s])
        e.paged_kv.allocate_for_slot(e.slots[s], 128)
        e.net.feed = lambda rows, runs: sent.extend(runs)
        for first, n in ((0, 64), (64, 20)):
            list(self.feeder.run_chunk(prompt, first, n, slot=e.slots[s]))
            run = sent.pop()
            self.assertEqual(run.text, prompt)
            for p, t in enumerate([*run.tokens[1:], run.after], first+1):
                self.assertEqual(t if t < FIRST else run.given[t-FIRST].tolist(), self.wanted(prompt, p))

    def test_a_text_after_pictures(self):
        """Slots and chunks keep nothing of an image for others, and an image can go while its text goes on."""
        e, rng = self.engine, self.rng
        a = self.picture(6, 6)
        first, second = [*text(rng, 10), *a, *text(rng, 30)], text(rng, 70)
        self.encode(first)
        for i, prompt in enumerate((first, second, first)):
            s = Sequence()
            e.reserve([s], preferred={s: 1})
            self.assertEqual(e.slots[s], 1)
            e.paged_kv.allocate_for_slot(1, 128)
            self.log.clear()
            list(self.feeder.run_chunk(prompt, 0, len(prompt)-1, slot=1))
            self.check(self.log[0], prompt, 0, len(prompt)-1)
            s.tokens.extend(prompt[:-1])
            if i == 2:
                e.drop_image(a[0])
            self.log.clear()
            e.run([s], [prompt[-1:]], False)
            self.assertEqual(self.log[0][3], official(prompt, self.cells)[0, -1:].tolist())
            e.paged_kv.free_slot(1)
            e.retire([s])

    def test_a_chunk_in_parts(self):
        """Every part of a chunk gets the rows of its own images, and nobody has room for those of all of them."""
        self.net = Parted
        self.setUp()
        e, rng = self.engine, self.rng
        self.assertEqual({n: rows.given and rows.given.shape for n, rows in e.rows.items()}, {1: None, 4: None, 16: None, 64: (1, 65, HIDDEN), 256: None})
        # One image ends in the third part and another begins there, the second part has only rows of the first one, and the last part has none.
        prompt = [*text(rng, 40), *self.picture(10, 10), *text(rng, 5), *self.picture(3, 9), *text(rng, 60)]
        self.encode(prompt)
        s = Sequence()
        e.reserve([s])
        e.paged_kv.allocate_for_slot(e.slots[s], 512)
        for n in 226, 60:
            self.log.clear()
            list(self.feeder.run_chunk(prompt, 0, n, slot=e.slots[s]))
            self.assertEqual([start for start, _, _ in self.log], [0, 64, 128, 192] if n > 64 else [0])
            got = [int(t) if t < FIRST else (given.view('<u4') >> 16)[t-FIRST].tolist() for _, tokens, given in self.log for t in tokens]
            self.assertEqual(got, [self.wanted(prompt, p) for p in range(n)])

    def test_steps_have_no_images(self):
        e = self.engine
        s = Sequence()
        e.reserve([s])
        e.paged_kv.allocate_for_slot(e.slots[s], 64)
        with self.assertRaisesRegex(ValueError, 'image'):
            e.run([s], [self.picture(1, 1)], False)


if __name__ == '__main__':
    unittest.main()
