"""Steps with rows of several sequences, on cards with the weights of the release: a row gives the same logits in every slot, and whatever
the other rows of its step are. And the server gives the answers of the single decoder, whatever slot it takes.

    bin/rapidtt python -m tests.on_cards tests.test_v41_kv_slots_engine.Slots --cards 2              # compact in config/active.json

Slots of a fixed size and those with pages of a pool are different programs: Slots and Paged, one at a time."""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from tests.v41_engine import EngineCase, needs_weights, text

ROWS = 200
SLOTS = 8
ANSWERS = Path(__file__).with_name('small_answers.json')    # requests and what the machine of four cards gave: not in git


@needs_weights('1x1', '1x2')
class Slots(EngineCase):
    OPTIONS = '--batch=8 --slot-context=131072'

    def report(self, name, want, got, slots):
        """got [slot, row, token] against want [row, token]."""
        bad = [(s, np.flatnonzero((want != x).any(1))) for s, x in zip(slots, got)]
        bad = {s: (len(rows), rows[:8].tolist()) for s, rows in bad if len(rows)}
        self.say(f'SLOTS {name}: {len(got)-len(bad)} of {len(got)} the same', bad)
        return bad

    def planes(self, name, slots):
        for plane, what in self.differences(slots[0], slots[1:], ROWS).items():
            self.say(f'SLOTS {name}: {plane}: not as in slot {slots[0]}:', what)

    def together(self, ids):
        """The same text in all slots at once, one row of each in every step."""
        sequences, slots = zip(*(self.begin(len(ids)) for _ in range(SLOTS)))
        rows = [self.logits(sequences, [[t]]*SLOTS) for t in ids]
        return sequences, slots, np.stack(rows, 1)

    def alone(self, ids, width):
        """The text in one slot, so many rows in a step."""
        seq, slot = self.begin(len(ids))
        return seq, slot, np.concatenate([self.logits([seq], [ids[i:i+width]]) for i in range(0, len(ids), width)])

    def test_1_slots(self):
        first, ids = text(ROWS, 7), text(ROWS, 8)
        bad = {}
        # What an earlier text leaves in the slots must not matter, so there is one.
        sequences, slots, _ = self.together(first)
        self.end(*sequences)
        sequences, slots, rows = self.together(ids)
        want = np.stack([np.median(rows[:, i].astype('u8'), 0).astype('<u4') for i in range(ROWS)])      # what most slots say
        bad['one row of each'] = self.report('one row of each', want, rows, slots)
        self.planes('one row of each', slots)
        for width in 6, 8:
            self.end(*sequences)
            sequences, slots, alone = zip(*(self.alone(ids, width) for _ in range(SLOTS)))
            bad[width] = self.report(f'{width} rows of one', want, alone, slots)
            self.planes(f'{width} rows of one', slots)
        self.end(*sequences)
        self.assertFalse({k: v for k, v in bad.items() if v})

    @unittest.skipUnless(ANSWERS.exists(), 'needs the answers of another machine')
    def test_2_answers(self):
        """run.generate() with the draft, in the first slot and in the sixth."""
        from rapidtt.run import generate
        requests, bad = json.loads(ANSWERS.read_text()), {}
        others = [self.begin(1)[0] for _ in range(5)]
        for name in 'slot 5', 'slot 0':
            for k, r in enumerate(requests):
                first = None
                rows = generate(self.model, [r['prompt']], len(r['ids']), lookahead=5)
                for i, (_, ids, logits, _) in enumerate(rows):
                    same = ids[0] == r['ids'][i], hashlib.sha256(logits.tobytes()).hexdigest()[:16] == r['sha256'][i]
                    if not all(same):
                        first = i, *same
                        break
                rows.close()
                self.say(f'SLOTS answer {k} in {name}:', 'the same' if first is None else f'row {first[0]}: token {first[1]}, logits {first[2]}')
                if first:
                    bad[name, k] = first
            if others:
                self.end(*others)
                others = []
        self.assertFalse(bad)

    def test_3_widths(self):
        """A text leaves the same in steps of any width: the server reads prompts in steps of 16 rows, the decoder in steps of eight."""
        plans = [8]*8, [16]*4, [16, 16, 16, 15, 1], [16, 16, 16, 2, 6, 8], [16, 16, 10, 6, 6, 6, 4], [5]*12+[4], [7, 3, 10, 16, 15, 5, 8]
        bad = {}
        for seed in range(12):
            ids, sequences, slots, found = text(72, 20+seed), [], [], []
            for plan in plans:
                seq, slot = self.begin(72)
                at = 0
                for n in plan:
                    self.model.run([seq], [ids[at:at+n]], False)
                    at += n
                found.append(self.logits([seq], [ids[at:]]))
                sequences.append(seq)
                slots.append(slot)
            for i, got in enumerate(found[1:], 1):
                rows = np.flatnonzero((got != found[0]).any(1))
                if len(rows):
                    bad[seed, i] = len(rows)
                    self.say(f'SLOTS text {seed} in steps of {plans[i]}: {len(rows)} of 8 rows differ')
            if any((seed, i) in bad for i in range(len(plans))):
                for plane, what in self.differences(slots[0], slots[1:], 72).items():
                    self.say(f'SLOTS text {seed}: {plane}: not as in slot {slots[0]}:', what)
            self.end(*sequences)
        self.assertFalse(bad)


class Paged(Slots):
    OPTIONS = '--batch=8 --kv-pool=1m --kv-slots=8'


if __name__ == '__main__':
    unittest.main()
