"""A line of the table of DeepSeek V4.1 on fewer cards, for the layout of the cards and the precision in config/active.json:
whether the answers are those of all other layouts, to the last bit, and how fast it answers and reads. With the weights of the release. The experts come from
the RAM of the hosts, so nobody else may work there:

    bin/rapidtt python -m tests.on_cards tests.test_v41_layout_table --cards 2                       # config/active.json: standard, "layout": "1x2"

"layout": "1x1" (without --cards) is one card of a host, "2x1" one card of each of two hosts. The numbers are in the lines with TABLE, on two hosts in the log
of the one that has the last layer. To see where the time goes: tests/test_v41_step_times.py."""
import hashlib
import json
from pathlib import Path
import sys
import threading
import time
import unittest

import numpy as np

from rapidtt.placement import host_free, host_taken
from rapidtt.spec import ACTIVE, LAYOUT
from tests import texts
from tests.test_v41_prefill_cards import scores
from tests.v41_engine import EngineCase, needs_weights

KNOWN = json.loads((Path(__file__).parent/'fixtures/layout_answers.json').read_text())      # what 2x2 made of six requests
LEVEL, PEOPLE = ACTIVE['precision'], 8


class HostRam(threading.Thread):
    """The most of the RAM of the host that this process has had for itself, and the least that was free there, GiB. Sampled: the kernel only keeps the most
    together with the pages of files."""
    def __init__(self):
        super().__init__()
        self.most, self.before, self.pause, self.enough = 0., host_free(), .1, threading.Event()
        self.least = self.before
        self.start()

    def run(self):
        while not self.enough.wait(self.pause):
            self.most, self.least = max(self.most, host_taken()['own']), min(self.least, host_free())

    def end(self):
        """A thread that runs when the process ends keeps this module, and so the cards."""
        self.enough.set()
        self.join()

    def said(self):
        return dict(now=host_taken(), most=self.most, least_free=round(self.least/2**30, 1), free_before=round(self.before/2**30, 1))


@needs_weights('1x1', '1x2', '2x1', '2x2')
class Table(EngineCase):
    OPTIONS = f'--kv-pool=1m --kv-slots={PEOPLE} --batch={PEOPLE} --chunked-prefill'

    @classmethod
    def setUpClass(cls):
        cls.ram = HostRam()                     # sees all of the start
        cls.addClassCleanup(cls.ram.end)
        super().setUpClass()
        print('TABLE', json.dumps(dict(layout=LAYOUT.name, level=LEVEL, what='ready', host_ram_gib=cls.ram.said())), file=sys.stderr, flush=True)
        cls.ram.pause = 2                       # and does not disturb the steps

    def table(self, what, **said):
        self.say('TABLE', json.dumps(dict(layout=LAYOUT.name, level=LEVEL, what=what, **said)))

    def test_1_answers(self):
        """The six requests, one after the other, and once more: the first time the engine records its programs. A block is a step that verifies what the
        draft has proposed."""
        from rapidtt.run import generate
        wrong, know = {}, KNOWN.get(LEVEL)
        for again in False, True:
            blocks, rows = {}, 0
            for number, request in enumerate(KNOWN['requests']):
                want, metrics = know and know[number], {}
                for i, (_, (token,), logits, _) in enumerate(generate(self.model, [request['ids']], request['tokens'], metrics=metrics, reuse_prefill=True)):
                    if logits is None:
                        continue                        # the host without the last layer
                    rows += 1
                    said = token, hashlib.sha256(logits.tobytes()).hexdigest()[:8]
                    if want and said != ((want['ids'][i:i+1] or [None])[0], want['logits'][8*i:8*i+8]):
                        wrong.setdefault(number, i)
                    if i:
                        blocks[number, metrics['block_start']] = metrics['block_seconds'], metrics['block_emitted'], metrics['proposed']
        if rows:
            six = [1e3*s for s, _, proposed in blocks.values() if proposed == 5]
            self.table('answers', rows=rows, known=know and sum(len(w['ids']) for w in know), first_difference=wrong, blocks=len(six),
                       ms_a_block=round(float(np.median(six)), 2),
                       tokens_a_second=round(sum(n for _, n, _ in blocks.values())/sum(s for s, *_ in blocks.values()), 1))
        self.assertEqual(wrong, {})

    def test_2_people(self):
        """Eight people, each with a text of his own, get a token at a time."""
        ids, begin, steps = texts.ids('english', ACTIVE['model']), 64, 48
        own = [ids[1000*i:1000*i+begin+steps].tolist() for i in range(PEOPLE)]
        everybody = [self.begin(begin+steps)[0] for _ in own]
        self.addCleanup(self.end, *everybody)
        for seq, some in zip(everybody, own):
            for i in range(0, begin, 8):
                self.model.run([seq], [some[i:i+8]], False)
        took = []
        for i in range(begin, begin+steps):
            start = time.monotonic()
            self.model.run(everybody, [some[i:i+1] for some in own], True)
            took.append(1e3*(time.monotonic()-start))
        ms = float(np.median(took[8:]))
        self.table('people', people=PEOPLE, ms_a_step=round(ms, 2), tokens_a_second=round(1e3*PEOPLE/ms, 1))

    def chunks(self, ids):
        """These in chunks, whose last one has the last row, too, if no block is only for it (chunk_last_row.py). Returns the sequence, which has not got this row
        yet, and the seconds of each chunk."""
        from rapidtt.engine import complete
        seq, slot = self.begin(len(ids))
        chunks, took = self.chunked.plan_chunks(len(ids), 0, least=1), []
        self.model.chunk_quiet = True
        self.chunked.start(ids, chunks)
        for i, (first, fill) in enumerate(chunks):
            self.model.sync_page_table()
            start = time.monotonic()
            complete(self.chunked.run_chunk(ids, first, fill, slot=slot, following=chunks[i+1:]))
            took.append(time.monotonic()-start)
            seq.tokens.extend(ids[:-1][first:first+(fill or self.chunked.rows)])
        self.chunked.finish()
        return seq, took

    def test_3_last_rows(self):
        """The scores of the last row of a prompt from its last chunk. They are not quite those of a step that computes this row in all layers, but near."""
        said, last = {}, self.model.last_row                # four cards have only the step
        for kind, rows in ('english', 700), ('japanese', 2600), ('code', 4096+1300):
            ids, found, took = texts.ids(kind, ACTIVE['model'])[:rows].tolist(), [], []
            seq, _ = self.chunks(ids)
            for short in (True, False) if last else (False,):
                if last and not short:
                    last.forget()
                self.assertEqual(bool(last and last.takes([seq], [rows-1], [ids[-4:]], True)), short)
                start = time.monotonic()
                found.append(self.logits([seq], [ids[-1:]]))
                took.append(round(1e3*(time.monotonic()-start), 1))
                del seq.tokens[-1:]
            self.end(seq)
            if found[0] is None:
                continue
            short, whole = (scores(found[i])[0] for i in (0, -1))
            apart = float((np.exp(whole)*(whole-short)).sum())
            said[f'{kind} {rows}'] = dict(logits=hashlib.sha256(found[0].tobytes()).hexdigest()[:16], ms=took, kl_to_a_step=apart)
            self.assertLess(apart, .05)
        if said:
            self.table('last rows', **said)

    def test_3_behind_chunks(self):
        """The scores of 64 rows behind a part of a chunk, and behind a chunk and a part."""
        said = {}
        for kind, rows in ('japanese', 300), ('english', 4096+700):
            ids = texts.ids(kind, ACTIVE['model'])[:rows+64].tolist()
            seq, _ = self.chunks(ids[:rows+1])
            behind = [self.logits([seq], [ids[i:i+8]]) for i in range(rows, rows+64, 8)]
            self.end(seq)
            if behind[0] is not None:
                said[f'{kind} {rows}'] = hashlib.sha256(np.concatenate(behind).tobytes()).hexdigest()[:16]
        if said:
            self.table('behind chunks', logits=said)

    def test_4_reading(self):
        """The chunks at the beginning of a text that nobody has read before, and behind 16,384 tokens."""
        size = self.chunked.rows
        # Records the programs. Random words choose so many experts that a layer may have to compute them again, a quarter of the rows at a time: on two hosts
        # both have to know (chunk_experts_few.py).
        self.end(self.chunks(texts.ids('words', ACTIVE['model'])[:(5 if LAYOUT.ranks > 1 else 1)*size+1].tolist())[0])
        for kind in texts.REAL:
            seq, took = self.chunks(texts.ids(kind, ACTIVE['model'])[:5*size+1].tolist())
            self.end(seq)
            self.table('reading', text=kind, **{f'ms_behind_{first}': round(1e3*took[first//size]) for first in (0, 16384)},
                       **{f'tokens_a_second_behind_{first}': round(size/took[first//size]) for first in (0, 16384)})

    def test_5_far(self):
        """The chunk behind 131,072 tokens of the text that takes longest. One or two cards need two minutes to get there."""
        size = self.chunked.rows
        seq, took = self.chunks(texts.ids('japanese', ACTIVE['model'])[:33*size+1].tolist())
        self.end(seq)
        self.table('reading', text='japanese', ms_behind_131072=round(1e3*took[32]), tokens_a_second_behind_131072=round(size/took[32]),
                   seconds_for_135168=round(sum(took), 1))

    def test_6_room(self):
        """What nobody has used of the memory of the cards, now that all of the engine has run (idle_mib in rapidtt/spec/room.py), and what the process has of
        the RAM of the host."""
        tt, cards = self.model.device.tt, self.model.device.cards
        views = [tt.get_memory_view(card, tt.BufferType.DRAM) for card in cards]
        self.table('room', free_mib=[round(v.num_banks*v.total_bytes_free_per_bank/2**20) for v in views],
                   in_one_piece_mib=[round(v.num_banks*v.largest_contiguous_bytes_free_per_bank/2**20) for v in views], host_ram_gib=self.ram.said())


if __name__ == '__main__':
    unittest.main()
