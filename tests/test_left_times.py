"""The stages of a step, each measured once: what the page of tools.measure.overview is made of, for the models of rapidtt/nn.
The names of the steps are those of the records that are already there.

    bin/rapidtt python -m tools.measure --passes time,lines --cards 2 --test tests.test_left_times.Nano.test_left tests.test_left_times.Said.test_speed

with mistral-5-nano in standard in config/active.json.
"""
import unittest

import numpy as np

from tools import measure           # before the model is made
from rapidtt.engine import Sequence
from tests import test_glimmer_release as glimmer, test_mistral5_speed as mistral, test_nn_said as said, test_qwen4_cards as qwen4
from tests.nn_glimmer import OFFICIAL


@unittest.skipIf(measure.PASS != 'time', 'tokens a second are measured once, without anything that looks inside')
class Said(said.Speed):
    """Tokens a second of the fixed texts (test_nn_said): for this, config/active.json names the model and its precision."""


class Qwen4(qwen4.Released):
    def test_left(self):
        from tests.reference.qwen4_answers import Answers
        e, answers = self.engine, Answers(qwen4.FILES/'answers')
        users = [(self.sequence(4096), np.resize(answers.ids(text), 4096).tolist()) for text in qwen4.TEXTS]

        def go_on(some, rows, predict=True):
            e.run([s for s, _ in some], [text[len(s.tokens):len(s.tokens)+rows] for s, text in some], predict)
        for user in users:
            for _ in range(8):
                go_on([user], 32, False)
        for some, rows in (users[:1], 1), (users[1:2], 5), (users, 1):
            for _ in range(65):
                go_on(some, rows)
            measure.step(self.mesh, f'Qwen4, {self.mesh.n} cards, {len(some)} x {rows} rows', lambda: go_on(some, rows))


class Mistral(mistral.Release):
    """A person with a row, eight with one each, and a person whose step has three drafts behind its token."""
    FLOW, DRAFTED = {}, True

    def test_left(self):
        self.start(**self.FLOW)
        fresh = self.corpus(mistral.FRESH)[1]
        for name, some, known, rows, times, warm in ('1 row', 1, 64, 1, 120, 24), ('8 sequences', 8, 256, 1, 48, 12), ('4 rows', 1, 32, 4, 32, 8):
            if rows == 1 or self.DRAFTED:
                measure.step(self.mesh, f'{self.name}, {name}', self.along(fresh[:some], known, rows), times=times, warm=warm)


class Nano(Mistral, mistral.Nano):
    def test_drafts(self):
        """The draft blocks alone."""
        self.start(block=3)
        fresh = self.corpus(mistral.FRESH)[1]
        for n in 1, 8:
            self.along(fresh[:n])
            following = {s: t[len(s.tokens)] for s, t in zip(self.sequences[:n], fresh)}
            measure.step(self.mesh, f'{self.name}, drafts for {n} x 1 row', lambda: self.propose(following))


class Flash(Mistral, mistral.Flash):
    """As in a server: chunks take places from the experts of the steps."""
    FLOW, DRAFTED = mistral.Flash.FLOW, False


class Glimmer(glimmer.Times):
    def test_left(self):
        e = self.engine('standard', OFFICIAL)
        self.steps(e, 'standard', forms=((1, 1, False), (8, 1, False), (1, 8, True), (1, 16, True)))
        sequences = [Sequence() for _ in range(8)]
        e.reserve(sequences)
        for s in sequences:
            e.paged_kv.allocate_for_slot(e.slots[s], 3032)
        slots = [e.slots[s] for s in sequences]
        for k, depth in ((k, depth) for k in (1, 8) for depth in e.depths[k]):
            e._send_drafts(k, depth, [(slot, 100, 5) for slot in slots[:k]])
            measure.step(self.cards, f'standard, {depth} drafts for {k}', e.programs[k, 'draft', depth].replay, times=16)
        for s in sequences:
            e.paged_kv.free_slot(e.slots[s])
        e.retire(sequences)
