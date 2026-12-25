"""The stages of a step of DeepSeek V4.1, each measured once: a person with a row, one whose steps have drafts, and
eight people with a row each.

    tests.test_v41_left_times.Left.test_left runs on the four cards of two hosts, with standard in config/active.json.
"""
import json
import time

from rapidtt.spec import ACTIVE, LAYOUT, PRECISION
from tests import v41_measure, texts
from tests.test_v41_step_times import TEXT, StepFlow, StepTimes
from tests.v41_engine import needs_weights


@needs_weights('1x1', '1x2', '2x1', '2x2')
class Left(StepTimes):
    OPTIONS = StepFlow.OPTIONS

    def test_left(self):
        from rapidtt.run import generate
        known = TEXT['prompt']+TEXT['answer']
        others = [texts.ids(kind, ACTIVE['model'])[at:at+256].tolist() for at in (4000, 20000) for kind in texts.REAL]

        def one():
            seq, _ = self.begin(len(known))
            for i in range(0, 56, 8):
                self.model.run([seq], [known[i:i+8]], True)
            for i in range(56, 96):
                self.model.run([seq], [known[i:i+1]], True)
            self.end(seq)

        def drafted():
            return sum(1 for _ in generate(self.model, [TEXT['prompt']], 200, ids_only=True))

        def eight():
            """Fifty steps of a row of each person, further in the texts every time."""
            for _ in range(50):
                self.model.run(people, [ids[len(seq.tokens):][:1] for seq, ids in zip(people, others)], True)
        for _ in range(2):                          # the first time records what is new
            start = time.monotonic()
            said = drafted()
        self.say('SAID', json.dumps(dict(layout=LAYOUT.name, level=PRECISION.name, drafted_tokens_s=round(said/(time.monotonic()-start), 1),
                                         of=said)))
        for name, run in ('known', one), ('drafted', drafted):
            with self.subTest(name):                    # what is wrong with the tables of one keeps nobody from the next
                v41_measure.measure(self.model, self.notes, name, run)
        people = [self.begin(len(ids))[0] for ids in others]        # all the places: nobody else writes from here on
        for seq, ids in zip(people, others):        # read before anything is measured: a step has no more than eight rows
            for i in range(0, 24, 8):
                self.model.run([seq], [ids[i:i+8]], True)
        with self.subTest('8 sequences'):
            v41_measure.measure(self.model, self.notes, '8 sequences', eight)
        self.end(*people)
