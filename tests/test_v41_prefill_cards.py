"""The chunked prefill against the steps of the decoder, on cards with the weights of the release: they leave nearly the same state. The
chunks compute with wide tiles, which round in other places, so the bits differ. For those there is another machine: every layout gives
the same logits behind a prompt, and their hashes are in the lines with PREFILL.

    bin/rapidtt python -m tests.on_cards tests.test_v41_prefill_cards                                # config/active.json: compact, "layout": "1x1"

It prints how long the chunks take, layer by layer (chunk_run.layer_ms is made of that)."""
import hashlib
import json
import time
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.spec import ACTIVE, HUB, LAYOUT
from tests import texts
from tests.v41_engine import EngineCase, needs_weights

BEHIND = 64         # rows behind the text. Steps read them in both cases, and their scores are compared


def beginning(kind, rows):
    """Of a long text, with the rows behind it."""
    return texts.ids(kind, ACTIVE['model'])[:rows+BEHIND].tolist()


def scores(bits):
    """The logarithms of the probabilities, [row, token]."""
    x = bits.view('f').astype('d')
    return x-np.logaddexp.reduce(x, 1, keepdims=True)


@needs_weights('1x1', '1x2', '2x1')
class Prefill(EngineCase):
    OPTIONS = '--kv-pool=1m --kv-slots=4 --batch=4 --chunked-prefill'

    def behind(self, seq, ids):
        rows = [self.logits([seq], [ids[i:i+8]]) for i in range(len(ids)-BEHIND, len(ids), 8)]
        return None if rows[0] is None else np.concatenate(rows)

    def by_steps(self, ids):
        seq, slot = self.begin(len(ids))
        self.addCleanup(self.end, seq)
        start, rows = time.monotonic(), len(ids)-BEHIND
        for i in range(0, rows, 8):
            self.model.run([seq], [ids[i:min(i+8, rows)]], False)
        took = time.monotonic()-start
        return slot, self.behind(seq, ids), took

    def by_chunks(self, ids):
        from rapidtt.engine import complete
        seq, slot = self.begin(len(ids))
        self.addCleanup(self.end, seq)
        prompt, times = ids[:len(ids)-BEHIND+1], []
        chunks = self.chunked.plan_chunks(len(prompt), 0, least=1)
        self.model.chunk_quiet = False
        self.chunked.start(prompt, chunks)
        for i, (first, fill) in enumerate(chunks):
            self.model.sync_page_table()
            start = time.monotonic()
            complete(self.chunked.run_chunk(prompt, first, fill, slot=slot, following=chunks[i+1:]))
            times.append(round(time.monotonic()-start, 3))
            seq.tokens.extend(prompt[:-1][first:first+(fill or self.chunked.rows)])          # the chunk may have the last row, too
        self.chunked.finish()
        return slot, self.behind(seq, ids), times

    def compare(self, kind, rows):
        ids = beginning(kind, rows)
        a, want, steps = self.by_steps(ids)
        b, got, chunks = self.by_chunks(ids)
        apart = {name: float(what[b][2]) for name, what in self.differences(a, [b], len(ids)).items() if '.window.' in name}
        said = dict(layout=LAYOUT.name, rank=self.model.link.rank, text=kind, rows=rows, steps_s=round(steps, 2), chunks_s=chunks,
                    windows=max(apart.values(), default=0))
        self.say('PREFILL how far the windows are apart:', apart)
        if got is not None:                             # the other rank has no scores
            x, y = map(scores, (want, got))
            loss, same = (np.exp(x)*(x-y)).sum(1), x.argmax(1) == y.argmax(1)
            said.update(kl=loss.mean(), worst_kl=loss.max(), same_token=same.mean(),
                        logits=[hashlib.sha256(bits.tobytes()).hexdigest()[:16] for bits in (want, got)])
        self.say('PREFILL', json.dumps(said))
        if got is not None:
            self.assertGreater(same.mean(), .9)
            # On one card it was .0051 behind 300 rows of Japanese and .0015 behind 4,796 of English, with the same first token in 63 and 64 of 64.
            self.assertLess(loss.mean(), .01)
        self.assertFalse([name for name in apart if '.window.0 ' in name])      # it depends on nothing that is rounded

    def test_1_part_of_a_chunk(self):
        self.compare('japanese', 300)

    def test_2_a_chunk_and_a_part(self):
        self.compare('english', 4096+700)

    def test_3_every_way_to_the_experts(self):
        """If two passes over a chunk have no room for the experts of a layer, it gets them for a quarter of the rows at a time
        (chunk_experts_few.py). Their results are the same bits, and so is all that a chunk leaves."""
        from rapidtt.v41.chunk_experts_few import N, Experts
        ids, run = beginning('code', 4096+700), Experts.run
        a, want, twice = self.by_chunks(ids)
        with patch.object(Experts, 'run', lambda self, e, n: run(self, e, n) if n < N else (None, [], [], [])):
            b, got, quarters = self.by_chunks(ids)
        self.say('PREFILL', json.dumps(dict(layout=LAYOUT.name, text='code', rows=4096+700, chunks_s=twice, in_quarters_s=quarters)))
        self.assertEqual(self.differences(a, [b], len(ids)), {})
        np.testing.assert_array_equal(got, want)

    def last_row(self, kind, rows):
        """The logits behind a prompt from the chunk that has its last row, too (chunk_last_row.py), and from a step that computes this row in all layers."""
        from rapidtt.engine import complete
        ids = texts.ids(kind, ACTIVE['model'])[:rows].tolist()
        seq, slot = self.begin(rows)
        self.addCleanup(self.end, seq)
        chunks = self.chunked.plan_chunks(rows, 0)
        self.assertEqual(sum(fill or self.chunked.rows for _, fill in chunks), rows)
        self.chunked.start(ids, chunks)
        for i, (first, fill) in enumerate(chunks):
            self.model.sync_page_table()
            complete(self.chunked.run_chunk(ids, first, fill, slot=slot, following=chunks[i+1:]))
        self.chunked.finish()
        seq.tokens.extend(ids[:-1])
        found, took = [], []
        for short in True, False:
            if not short:
                self.model.last_row.forget()
            self.assertEqual(self.model.last_row.takes([seq], [rows-1], [ids[-4:]], True), short)
            start = time.monotonic()
            found.append(self.logits([seq], [ids[-1:]]))
            took.append(round(1e3*(time.monotonic()-start), 1))
            del seq.tokens[-1:]
        said = dict(layout=LAYOUT.name, rank=self.model.link.rank, text=kind, rows=rows, ms=took)
        if found[0] is None:                            # the other rank has the scores
            return self.say('PREFILL', json.dumps(said))
        short, whole = (scores(bits)[0] for bits in found)
        loss = float((np.exp(whole)*(whole-short)).sum())
        self.say('PREFILL', json.dumps(dict(said, last_row_kl=loss, same_first=bool(short.argmax() == whole.argmax()),
                                            logits=[hashlib.sha256(bits.tobytes()).hexdigest()[:16] for bits in found])))
        self.assertLess(loss, .05)

    def test_4_the_last_row(self):
        """In the first quarter of a chunk, in the second and in the third: of two cards each has some of them."""
        for kind, rows in ('english', 700), ('code', 4096+1300), ('japanese', 2600):
            with self.subTest(kind, rows=rows):
                self.last_row(kind, rows)

    def test_5_the_last_row_behind_65536(self):
        """Its block has places in the slab instead of the numbers of its records (chunk_records.pick)."""
        self.last_row('code', 16*4096+512)
        meta, _ = self.chunked.chunk.records[HUB]
        self.assertEqual(meta.cpu().to_numpy()[0, 0], 2)


if __name__ == '__main__':
    unittest.main()
