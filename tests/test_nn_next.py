"""What a draft block needs of the rows before (nn/next.py): tools/sim 1 -m unittest tests.test_nn_next"""
from types import SimpleNamespace
import unittest

import numpy as np

from rapidtt.nn.rows import NONE, Rows, Run, line
from tests.on_cards import cards
from tests.test_nn_embed import line_of


class Next(unittest.TestCase):
    def setUp(self):
        self.cards = cards()
        self.addCleanup(self.cards.close)

    def test_follow(self):
        from rapidtt.nn.next import follow
        tt = self.cards.tt
        for most in 8, 16, 32:
            rows = Rows(self.cards, most, more=1, turns=most == 32)
            rows.send([Run(3, 0, [7, 8], turn=[[0, 1]]), Run(1, 90, [5, 6, 7], turn=[[60, 61, 62]])], np.arange(most, dtype='<u4')+50)
            tokens = np.arange(100, 100+most, dtype='<u4')
            for by, other in (-1, None), (2, tokens):
                room = None if other is None else self.cards.put(other.reshape(1, 1, most, 1), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT)
                got = self.cards.read(follow(rows, by, room).table)[0][:, :len(rows.words)]     # behind them the number of the letter (mail.py)
                want = rows.words.copy()
                position = want[rows.at['position']:][:most]
                position[:] = [NONE if p == NONE or int(p)+by < 0 else int(p)+by for p in position]
                want[3] = NONE if by < 0 else by
                if 'turn' in rows.at:
                    turn = want[rows.at['turn']:][:most]
                    turn[:] = [NONE if int(t)+by < 0 else int(t)+by for t in turn]
                if other is not None:
                    want[rows.at['token']:][:most] = other
                np.testing.assert_array_equal(got, np.broadcast_to(want, got.shape), f'{most} {by}')

    def put(self, a):
        tt, (rows, width) = self.cards.tt, a.shape
        x = tt.Tensor(np.ascontiguousarray(a, 'f').reshape(1, 1, rows, width), tt.bfloat16, layout=tt.TILE_LAYOUT, tile=tt.Tile((rows, 32)))
        return x.to(self.cards.mesh, line(self.cards, width, rows))

    def test_before(self):
        from rapidtt.nn.next import Before
        rng = np.random.default_rng(0)
        for width in 512, 5632:                         # one tile of a row on a core, and two
            before = Before(self.cards, width, SimpleNamespace(slots=4, keep=lambda name, tensor: tensor), 'draft.hidden')
            kept, steps = {}, {most: Rows(self.cards, most) for most in (1, 8, 16, 32)}

            def row():
                return rng.integers(-99, 99, width).astype('f')

            def check(most, runs, alone=False):
                rows, x, want = steps[most], np.zeros((8 if most <= 8 else 32, width), 'f'), []
                rows.send([Run(slot, start, [0]*n) for slot, start, n in runs])
                for slot, start, n in runs:
                    for p in range(start, start+n):
                        want.append(kept[slot, p-1] if p else np.zeros(width, 'f'))
                        if not alone:
                            x[len(want)-1] = kept[slot, p] = row()
                got = line_of(self.cards, before.last(rows) if alone else before.step(self.put(x), rows))
                np.testing.assert_array_equal(got[:len(want)], want, f'{width} {most} {runs}')
                self.assertFalse(got[len(want):].any())
            check(8, [(2, 0, 3), (0, 0, 5)])
            check(1, [(0, 5, 1)])
            check(8, [(2, 2, 4), (0, 6, 2)])            # slot 2 took a row back
            check(8, [(0, 8, 1), (2, 5, 1)], alone=True)
            check(32, [(0, 7, 20), (3, 0, 9)])
            chunk = Rows(self.cards, 64)                # behind a chunk it goes on behind any row of its last tile, or in front of that
            for start, fill, places in (128, 64, (32, 47, 63, 64)), (160, 43, (32, 33, 43)), (192, 9, (0, 9, 1)):
                chunk.send([Run(1, start, [0]*fill)])
                x = rng.integers(-99, 99, (64, width)).astype('f')
                before.chunk(self.cards.put(x[None, None], self.cards.tt.bfloat16), chunk)
                for p in range(fill):
                    kept[1, start+p] = x[p]
                for p in places:
                    check(8, [(1, start+p, 1)], alone=True)
                check(8, [(1, start+places[-1], 2)])

    def test_embeddings_of_a_chunk(self):
        from rapidtt.nn.embed import Embed
        rng, tt = np.random.default_rng(0), self.cards.tt
        table = rng.integers(-99, 99, (1000, 512)).astype('f')
        weights = SimpleNamespace(format=lambda name: 'bf16')
        cards = SimpleNamespace(load=lambda weights, name, split: self.cards.put(table[None, None], tt.bfloat16), tt=tt, mesh=self.cards.mesh,
                                grid=self.cards.grid, put=self.cards.put, fill=self.cards.fill, n=1, number=self.cards.number)
        embed = Embed(cards, weights)
        for rows in 64, 160:
            room, tokens = embed.tokens(rows), rng.integers(0, 1000, rows-5)
            embed.send(room, tokens)
            got = self.cards.read(embed.chunk(room))[0][0, 0]
            np.testing.assert_array_equal(got, table[[*tokens, *[0]*5]])
            # Tokens behind the table are rows of another one: those of images.
            given = rng.integers(-99, 99, (rows+1, 512)).astype('f')
            image = slice(rows//2-7, rows//2+9)
            tokens[image] = 1000+np.arange(16)
            tokens[0] = 1000+rows
            embed.send(room, tokens)
            got = self.cards.read(embed.chunk(room, self.cards.put(given[None], tt.bfloat16, layout=tt.ROW_MAJOR_LAYOUT)))[0][0, 0]
            np.testing.assert_array_equal(got, np.concatenate([table, given])[[*tokens, *[0]*5]])


if __name__ == '__main__':
    unittest.main()
