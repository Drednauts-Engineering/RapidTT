"""The n-gram projections and the vocabulary head have the same words however many cards share the columns (see tests/v41_small.py)."""
from contextlib import closing
import unittest

import numpy as np

from rapidtt.spec import LAYOUT, MODEL
from rapidtt.v41 import vocab_head, weight_prefetch, parallel
from tests import v41_small
from tests.kv_formats import bf16

FIRST, SECOND = MODEL.ngram_layers


class Products(v41_small.Programs):
    """The two n-gram projections as Group.begin_layer() has them, and the head as Group.head() has it."""
    def __init__(self, engines, rows):
        self.inputs = []
        super().__init__(engines, rows)

    def ahead(self, group, name):
        """The owner's hub has the first weights there already, as after the wait for the last experts and that for the n-gram rows."""
        g = group.g
        _, desc = weight_prefetch.whole(g, name, told=False)
        g.append(g.tt.generic_op, [group.x, group.y], desc)

    def append(self, group):
        g = group.g
        first, second, x = inputs = [g.bf16(self.rows, k) for k in (MODEL.ngram.width, MODEL.ngram.width, MODEL.hidden)]
        self.inputs.append(inputs)
        owner = g.rank == LAYOUT.ngram_rank
        kv = g.empty(self.rows, MODEL.ngram_kv_dim) if owner else None
        if owner:
            self.ahead(group, f'blk.{FIRST}.engram_kv.weight')
        name, rows = f'blk.{FIRST}.engram_kv.weight', first if owner else None
        if LAYOUT.shards > 1:
            parallel.linear_rows(group, name, rows, kv, LAYOUT.ngram_rank, lambda c, _: None)
        else:
            parallel.linear(group, name, rows, kv, LAYOUT.ngram_rank)
        parallel.precompute(group, FIRST, second if owner else None)
        for layer in range(FIRST+1, SECOND+1):
            later = parallel.precompute(group, layer)
        if owner:
            self.kept.update(first=kv, second=later)
        owner = g.rank == LAYOUT.head_rank
        if owner:
            self.ahead(group, vocab_head.NAME)
        ids, collect = vocab_head.head(group, x if owner else None, None, LAYOUT.head_rank)
        collect()
        if owner:
            self.kept['ids'], self.logits = ids, group.logit_pieces

    def step(self, rng):
        rows = [(bf16(rng.standard_normal((self.rows, t.shape[1]), 'f')).view('I') >> 16).astype('<u2') for t in self.inputs[0]]
        for inputs in self.inputs:
            for tensor, x in zip(inputs, rows):
                v41_small.write(tensor, x)
        self.run()


@v41_small.all_cards
class MatrixTests(unittest.TestCase):
    def test_six_rows(self):
        answers, rng = v41_small.Answers(self, 'matrices'), np.random.default_rng(1217)
        with v41_small.ranks((FIRST, SECOND)) as engines:
            for engine in engines:
                for name in f'blk.{FIRST}.engram_kv.weight', f'blk.{SECOND}.engram_kv.weight', vocab_head.NAME:
                    engine.storage.dev.load(name)
            with closing(Products(engines, 6)) as products:
                for i in range(2):
                    products.step(rng)
                    for name, tensor in products.kept.items():
                        answers.check((i, name), v41_small.read(tensor))
                    answers.check((i, 'logits'), products.logits.read())
        answers.close()
