"""The attention of a layer has the same words however many ranks and cards share its heads (see tests/v41_small.py)."""
from contextlib import closing
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.spec import LAYOUT, MODEL
from rapidtt.v41 import hyper_order, parallel
from rapidtt.v41.executor import SHORT, controls
from rapidtt.v41.kv_plan import LONG_CONTEXT, plan
from rapidtt.v41.weight_stream import tile_m
from tests import v41_small
from tests.kv_formats import bf16

PAST = 20100                                            # positions that the planes have rows for


def starts(rows, source):
    """First positions, for graphs below SHORT and for the others: where the ring of the windows begins again and where the first
    rows need a selection; around SHORT and with more records than there are candidates."""
    first = (MODEL.index.keep+1)*plan(source, rows).ratio-1
    return {True: (160-rows//2, first-rows//2), False: (SHORT-rows//2, 20001)}


class Attention(v41_small.Programs):
    """The attention of some layers, as Group.begin_layer() has it."""
    def __init__(self, engines, layers, rows):
        self.layers = layers
        super().__init__(engines, rows)

    def append(self, group):
        g, heads = group.g, parallel._local_heads
        for layer in self.layers:
            def look(c, *args):
                heads(c, *args)
                for piece, part in enumerate(LAYOUT.parts_of(c.rank, c.card)):
                    self.keep_heads(c, layer, piece, part)
            for c in parallel.cards(group):
                c.layer = layer
            prefix, owner = f'blk.{layer}.', g.rank == LAYOUT.layer_rank(layer)
            if owner:
                hyper_order.launch(group, prefix)
            with patch.object(parallel, '_local_heads', look):
                parallel.qdsao(group, prefix)
            if owner:
                if not group.hc_on_owner or hasattr(group, 'pending_hc'):
                    hyper_order.join(group)
                self.keep(g, (layer, 'gates'), group.gates)
                self.keep(g, (layer, 'y'), group.y)
                self.keep(g, (layer, 'O_a'), g.locals['tp.full'])

    def keep_heads(self, c, layer, piece, part):
        """The results of Q_b and of the heads of a part, before the next layer needs their place in L1. piece: its number on the card."""
        queries, results = 16*c.batch, 8*tile_m(c.batch)        # pages
        words = self.kept[layer, 'heads', part] = c.empty(queries+results, 512)
        c.op(str(v41_small.ROOT/'tests/sim/heads_l1'), [words, parallel._slab(c)], [queries, piece], work=queries+results, scratch=2048,
             defines={'RAPIDTT_PARTS': parallel.PARTS})

    def step(self, start, rng):
        """Rows from position `start` on, with random inputs."""
        x, h = [rng.standard_normal((self.rows, n), 'f') for n in (MODEL.hidden, MODEL.streams_dim)]
        x = bf16(x)
        for group in self.groups:
            v41_small.write(group.g.ctrl, controls(range(start, start+self.rows), [0]*self.rows, LONG_CONTEXT))
            v41_small.write(group.x, x)
            v41_small.write(group.activation, (x.view('I') >> 16).astype('<u2'))
            v41_small.write(group.h, h)
        self.run()

    def results(self):
        m = tile_m(self.rows)
        for (layer, what, *part), words in self.kept.items():
            if what == 'heads':
                yield (layer, what, *part), v41_small.digest(v41_small.read(words))
            elif what == 'O_a':                         # tiles
                yield (layer, what), v41_small.read(words, '<u2').reshape(-1, 2, m, 16).transpose(2, 0, 1, 3).reshape(m, -1)[:self.rows]
            else:
                yield (layer, what), v41_small.read(words)


def written(engine, spots, rows):
    """The rows that steps at these positions can have written, of every plane on every card."""
    for g, plane, tensor in v41_small.planes(engine):
        if plane.rows:                                  # a ring: all of it
            yield plane.name, 0, v41_small.rows(g, tensor, 0, plane.rows)
            continue
        for start in spots:
            per = plane.ratio*plane.panel[0]//plane.panel[1]        # positions for a row
            first = max(0, start//per-plane.panel[1])
            yield plane.name, start, v41_small.rows(g, tensor, first, rows//per+3*plane.panel[1])


@v41_small.all_cards
class AttentionTests(unittest.TestCase):
    """The first half of the layers belongs to rank 0, the second to rank 1 if there is one. Six rows and eight share the cores in two ways
    (kernels/v41_attention_heads.hpp)."""
    def check(self, name, rows, layers):
        answers = v41_small.Answers(self, name)
        rng = np.random.default_rng(rows)
        with v41_small.ranks(layers) as engines:
            for engine in engines:
                for role in 'attn_q_a.weight', 'attn_q_b.weight', 'attn_output_a.weight', 'attn_output_b.weight':
                    engine.storage.dev.load(*(f'blk.{layer}.{role}' for layer in layers))
            v41_small.begin(engines, PAST)
            for short, spots in starts(rows, layers[-2]).items():
                for engine in engines:
                    engine.small_index = short
                with closing(Attention(engines, layers, rows)) as attention:
                    for start in spots:
                        attention.step(start, rng)
                        for what, value in attention.results():
                            answers.check((start, *what), value)
                for engine in engines:
                    for plane, start, value in written(engine, spots, rows):
                        answers.check((short, plane, start), v41_small.digest(value))
        answers.close()

    def test_first_half(self):
        """No records; a record for two positions: the layer that writes and selects them, and one that has its selection."""
        self.check('attention-first', 6, (0, 2, 3))

    def test_second_half(self):
        """A record for every position: the same, and a layer that selects again among the candidates."""
        self.check('attention-second', 8, (20, 21, 24))

    def test_few_rows(self):
        """One row, whose products are no tiles, and four, the fewest that one program takes."""
        for rows in 1, 4:
            self.check(f'attention-{rows}', rows, (2, 3))
