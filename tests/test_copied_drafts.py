"""Who writes a text again that he has read gets his drafts from there (BatchDriver._copied, lookup.Copies), and nobody asks the draft model meanwhile. No cards: the engine is a
story that it goes on with, as long as nobody tells it another one."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt import batch_driver
from rapidtt.batch_driver import COPIED, BatchDriver
from rapidtt.lookup import Copies
from rapidtt.v41 import kv_plan
from rapidtt.v41.reference_model import Sequence
from tests.fake_engine import Fake

WORDS = np.random.default_rng(1225).integers(100, 90000, 4000).tolist()
FILE, BEFORE, BEHIND = WORDS[:200], WORDS[200:230], WORDS[230:250]


class Story(Fake):
    """The draft model knows the next two tokens. steps: the rows of each step and who had proposed them."""
    def __init__(self, story, recorded=True):
        super().__init__(draft_block=5, tree=False)
        self.story, self.recorded, self.steps, self.asked, self.ahead = story, recorded, [], 0, None

    def is_recorded(self, rows, group, short=False):
        return self.recorded

    def discard_drafts(self):
        self.ahead = None

    def draft_ahead(self, pos, history, slot=None):
        self.ahead = pos, history[-1]

    def draft_tree(self, pos, token, limit, slot=0):
        if self.ahead not in (None, (pos, token)):
            raise AssertionError(f'drafted ahead for {self.ahead}, not for {pos, token}')
        self.asked, self.ahead = self.asked+1, None
        return [*self.story[pos+1:pos+3], 11, 12, 13, 14, 15][:limit], None

    def draft_proposal(self, pos, token, limit, slot=0):
        return self.draft_tree(pos, token, limit, slot)[0]

    def run(self, sequences, chunks, predict, full=False, *, group=0, tree=None, short=None):
        if self.ahead is not None:
            raise AssertionError('somebody has drafted for nothing')
        (seq,), (chunk,) = sequences, chunks
        self.last_ids = []
        for token in chunk:
            seq.tokens.append(token)
            n = len(seq.tokens)
            self.last_ids.append(self.story[n] if n < len(self.story) and seq.tokens == self.story[:n] else 7)
        self.steps.append(len(chunk))
        return self.last_ids


class CopiedDrafts(unittest.TestCase):
    def setUp(self):
        kv_plan.configure(8, 131072)
        self.addCleanup(kv_plan.configure, 1)

    def write(self, prompt, answer, *, mode='greedy', count=None, recorded=True, others=()):
        """The engine goes on behind the prompt until the whole answer is there. Returns it."""
        model = Story([*prompt, *answer, *WORDS[3000:]], recorded)
        driver = BatchDriver(model, NS(rank=1, source=None), max_batch=8)
        told, seq = [], Sequence()
        driver.emit = lambda kind, **fields: told.append((kind, fields))
        driver.exchange = lambda rid, keep, outs, stop=False: (stop, keep, outs)
        model.slots[seq] = 0
        seq.tokens.extend(prompt[:-1])
        request = batch_driver.Request('a', prompt, count or len(answer), mode, NS(ignore_eos=True), set(), seq, 0)
        if mode == 'sample':
            def speculate(logits, draft, direct_draw=False):
                keep = next((i for i, (a, b) in enumerate(zip(draft, logits)) if a != b), len(draft))+1
                return list(logits[:keep]), None
            request.sampler = NS(speculate=speculate)
        request.others = [t for text in others for t in (*text, Copies.BETWEEN)]           # as admit() does it
        driver.reqs['a'] = request
        with patch.object(BatchDriver, '_retire', lambda *_: None):
            while not request.live.done:
                driver.tick()
        self.assertEqual(request.live.generated, answer[:count])
        self.assertEqual([t for kind, f in told if kind == 'tok' for t in f['ids']], answer[:count])
        return model

    def test_a_file_again(self):
        """With a changed word in it. The first eight tokens of the copy, and those behind the word, come from the draft model."""
        prompt, answer = [*WORDS[500:600], *FILE, *WORDS[600:620]], [*BEFORE, *FILE[:120], 9, *FILE[121:], *BEHIND]
        for mode in 'greedy', 'sample':
            with self.subTest(mode):
                model = self.write(prompt, answer, mode=mode)
                copied, alone = model.steps.count(1+COPIED), len(BEFORE)+len(BEHIND)+2*9
                self.assertGreaterEqual(copied, (len(answer)-alone)//(1+COPIED))        # eight tokens a step
                self.assertLess(model.asked, alone//3+5)                                # and three with the draft model
                self.assertLessEqual(len(model.steps), copied+model.asked+5)

    def test_nothing_to_copy(self):
        """A text of its own: the same steps as ever."""
        model = self.write(WORDS[500:900], WORDS[1000:1100])
        self.assertEqual(set(model.steps[:-5]), {6})                                    # the last ones have less than a block to write
        self.assertEqual(model.asked, model.steps.count(6))

    def test_other_texts(self):
        """What the tool has shown breaks off at every line, for there is a number. The same without the numbers does not."""
        lines = [FILE[i:i+10] for i in range(0, 200, 10)]
        prompt = [*WORDS[500:540], *(t for i, line in enumerate(lines) for t in (300+i, 301, *line)), 5]
        with patch.object(batch_driver, 'INDEXED', 100):                                # the others come into the index in pieces, too
            alone, both = (self.write(prompt, FILE, others=others).steps for others in ((), [WORDS[900:950], FILE]))
        self.assertGreater(both.count(1+COPIED), 18)
        self.assertLess(len(both), .6*len(alone))

    def test_not_recorded(self):
        """A server that has no step of eight rows does not record one for this."""
        model = self.write([*FILE, 5], FILE[:100], recorded=False)
        self.assertNotIn(8, model.steps)

    def test_the_end(self):
        """No row behind the last token that somebody wants."""
        for count in range(1, 30):
            with self.subTest(count):
                model = self.write([*WORDS[500:540], *FILE, 5], [5, *FILE[:100]], count=count)
                self.assertLessEqual(max(model.steps), max(count, 6))

    def test_a_long_text(self):
        """It comes into the index in pieces, a step after the other, and the drafts come from there as soon as all of it is known."""
        prompt = [*WORDS, *WORDS[::-1], *WORDS[1:], *FILE, 5]
        with patch.object(batch_driver, 'INDEXED', 3000):
            model = self.write(prompt, [*BEFORE, *FILE])
        pieces = -(-len(prompt)//3000)
        self.assertNotIn(8, model.steps[:pieces-1])
        self.assertGreater(model.steps.count(8), 15)


if __name__ == '__main__':
    unittest.main()
