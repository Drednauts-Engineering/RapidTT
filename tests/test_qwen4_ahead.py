"""Qwen4 with weights that the memory brings before their turn (nn/ahead.py), against the same steps when the cores read all of them: the same bits,
and the time of both. One engine has the recordings of both, so nothing else is different.

    python3 -B -m tools.measure --passes time --cards 1 --minutes 3 --test tests.test_qwen4_ahead           # or 2, or all
"""
import os
import unittest
from unittest.mock import patch

import numpy as np

from tests import test_qwen4_cards as qwen4
from tests.nn_twins import twins
from tools import measure


@unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'the simulator has no cores in the memory')
class Brought(qwen4.Released):
    test_answers = test_drafts = test_steps = None

    @classmethod
    def setUpClass(cls):
        with twins() as read:
            super().setUpClass()
        cls.read = read(cls.engine)
        ring, memory = cls.mesh.ahead, cls.mesh.tt.get_memory_view(cls.mesh.mesh, cls.mesh.tt.BufferType.L1)
        print(', '.join(f'{r.size} bytes on {r.cores} cores for {len(r.blocks)} matrices of {r.blocks[0][1]} blocks' for r in ring.rings),
              f'in {len(ring.order)} pieces. {memory.largest_contiguous_bytes_free_per_bank} bytes of L1 are free in one piece', flush=True)

    def answers(self, text, rows):
        from tests.reference.qwen4_answers import Answers
        return np.resize(Answers(qwen4.FILES/'answers').ids(text), rows).tolist()

    def test_same_bits(self):
        """The logits of two sequences with the same text, one in each kind of steps, in all widths, and drafts between them, which read their weights."""
        e, widths = self.engine, (32, 1, 8, 5, 1, 32, 1, 1, 32, 8, 8, 1)
        ids, a, b, at = self.answers(3, sum(widths)), self.sequence(sum(widths)+8), self.sequence(sum(widths)+8), 0
        for i, n in enumerate(widths):
            rows, at = ids[at:at+n], at+n
            got = np.array(e.run([a], [rows], True, full=True))
            if e.draft_block and i % 3 == 2:
                e.draft_multi([(e.slots[a], at, int(got[-1].argmax()))], e.draft_block)
            with patch.dict(e.programs, self.read):
                want = np.array(e.run([b], [rows], True, full=True))
            np.testing.assert_array_equal(got, want, f'step {i}, {n} rows')
        print(f'{self.mesh.n} cards: the same bits in {len(widths)} steps, {at} rows', flush=True)

    def test_times(self):
        e = self.engine
        users = [(self.sequence(2048), self.answers(text, 2048)) for text in qwen4.TEXTS]

        def go_on(some, rows, predict=True):
            e.run([s for s, _ in some], [text[len(s.tokens):len(s.tokens)+rows] for s, text in some], predict)
        for user in users:
            for _ in range(8):
                go_on([user], 32, False)
        for some, rows in (users[:1], 1), (users, 1), (users, 4):
            for kind, programs in ('read', self.read), ('brought', {}):
                with patch.dict(e.programs, programs):
                    measure.step(self.mesh, f'Qwen4, {self.mesh.n} cards, {len(some)} x {rows} rows, {kind}', lambda: go_on(some, rows))


if __name__ == '__main__':
    unittest.main()
