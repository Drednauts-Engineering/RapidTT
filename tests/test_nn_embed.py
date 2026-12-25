"""The embeddings of steps and chunks (nn/embed.py): tools/sim 1|2|4 -m unittest tests.test_nn_embed.Step

Real cards also read them in the RAM of the host: bin/rapidtt python -m tests.on_cards tests.test_nn_embed.Step --cards 2

How long they take: bin/rapidtt python -m tools.measure --test tests.test_nn_embed.Speed"""
from itertools import product
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nn.weights import Writer
from tests.on_cards import cards
from tools import measure


def line_of(cards, x, card=0):
    """The numbers of a line in BF16 on a card."""
    tt = cards.tt
    shard = x.cpu().to(tt.ROW_MAJOR_LAYOUT).host_buffer().get_shard(tt.MeshCoordinate(*divmod(card, cards.shape[1])))
    a = (np.asarray(shard.__array__()).view('<u2').astype('<u4') << 16).view('<f4')
    return a.reshape(x.shape[-2], x.shape[-1])


def embed_of(test, mesh, table, **options):
    from rapidtt.nn.embed import Embed
    from rapidtt.nn.weights import Weights
    folder = Path(test.enterContext(tempfile.TemporaryDirectory()))/'set'
    w = Writer(folder, {})
    w.add('embed', table, 'bf16')
    w.close()
    return Embed(mesh, Weights(folder), **options)


class Step(unittest.TestCase):
    def test_rows(self):
        from rapidtt.nn.rows import Rows, Run
        mesh, rng = cards(), np.random.default_rng(0)
        self.addCleanup(mesh.close)
        self.enterContext(patch('rapidtt.nn.embed.SEGMENT', 1 << 21))   # of the RAM: the table takes several
        for width in 512, 5632:                         # one tile of a row on a core, and two
            table = rng.integers(-99, 99, (1000, width)).astype('f')
            for divided, ram in product((False, True)[:mesh.n], (False, True)[:1+hasattr(mesh.mail, 'pin')]):
                embed = embed_of(self, mesh, table, divided=divided, ram=ram)
                for most in 1, 8, 16, 32:
                    rows, tokens = Rows(mesh, most), rng.integers(0, 1000, most)
                    rows.send([Run(0, 5, tokens.tolist())])
                    x = embed.step(rows)
                    for card in range(mesh.first, mesh.first+mesh.per_host):
                        np.testing.assert_array_equal(line_of(mesh, x, card)[:most], table[tokens], f'{width} {most} {divided} {ram} {card}')
                # A chunk, with rows of the host behind the end of the table
                given, tokens = rng.integers(-99, 99, (3, width)).astype('f'), rng.integers(0, 1000, 128)
                tokens[62:65] = 1000, 1001, 1002
                room, rows = embed.tokens(128), np.zeros((1, 129, width), 'f')
                embed.send(room, tokens)
                rows[0, :3] = given
                rows, right = mesh.put(rows, mesh.tt.bfloat16, layout=mesh.tt.ROW_MAJOR_LAYOUT), np.concatenate([table, given])[tokens]
                for a in mesh.read(embed.chunk(room, rows)):
                    np.testing.assert_array_equal(a[0, 0], right, f'{width} chunk {divided} {ram}')
                for card, a in enumerate(mesh.read(embed.chunk(room, rows, own=True)) if not divided else (), mesh.first):
                    np.testing.assert_array_equal(a[0, 0], np.split(right, mesh.n)[card], f'{width} own rows of card {card} {ram}')


class Speed(unittest.TestCase):
    def test_times(self):
        """A chunk needs its rows two times: from the table, and as tiles."""
        from rapidtt.nn.rows import Rows, Run
        mesh, rng = cards(trace_bytes=16 << 20), np.random.default_rng(0)
        self.addCleanup(mesh.close)
        for width, ram in (2048, False), (6656, False), (6656, True):
            embed, what = embed_of(self, mesh, rng.standard_normal((1 << 14, width), 'f'), ram=ram), f'embeddings of {width}{" in the RAM"*ram}'
            for most in 1, 8, 16, 32:
                rows = Rows(mesh, most)
                rows.send([Run(0, 5, rng.integers(0, 1 << 14, most).tolist())])
                measure.program(mesh, f'{what}, a step of {most}', lambda: embed.step(rows), reads=2*width*most)
            for most in 2048, 512:
                room = embed.tokens(most)
                embed.send(room, rng.integers(0, 1 << 14, most))
                measure.program(mesh, f'{what}, a chunk of {most}', lambda: embed.chunk(room), times=48, warm=4,
                                reads=2*width*most, writes=2*width*most)


if __name__ == '__main__':
    unittest.main()
