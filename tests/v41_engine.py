"""The engine of DeepSeek V4.1 with the weights of the release, for tests on cards (tests/on_cards.py). They compare what two ways through the
engine leave of the same tokens: the logits, and the planes of the state (spec/state.py).

On two hosts each rank runs the same tests, and a step takes both. So a test for them makes the same calls of the engine in the same order on
both, also after one of them alone has found something wrong."""
import os
import re
import sys
import unittest

import numpy as np

from rapidtt.spec import LAYOUT, MODEL
from tests import on_cards


def needs_weights(*layouts):
    """For a test that runs on so many hosts and cards of each."""
    return unittest.skipUnless(os.getenv('RAPIDTT_WEIGHTS') and LAYOUT.name in layouts, f'needs the weights, and the cards of {" or ".join(layouts)}')


def text(n, seed=5):
    """Token IDs with the repetitions of a text: the experts and the records that they choose are not all different ones."""
    rng = np.random.default_rng(seed)
    words = rng.integers(1000, 120000, 1500)
    return [MODEL.bos, *(int(t) for t in words[np.minimum(rng.zipf(1.3, n-1)-1, len(words)-1)])]


class EngineCase(unittest.TestCase):
    OPTIONS = ''                # of serve_worker, besides those that every engine here has

    @classmethod
    def setUpClass(cls):
        from rapidtt import run, serve_worker
        rank = ['--rank', str(on_cards.JOB['rank'])] if LAYOUT.ranks > 1 else []
        ours, _, rest = serve_worker._options([*cls.OPTIONS.split(), *'--dspark --warmup=off --graph --session --verify-logits'.split(), *rank])
        args = run.options(rest, chunked=ours.chunked_prefill)
        serve_worker.fix_slots(ours)
        from rapidtt.v41.batch_plans import BatchPlanCache
        engine = run.engine(args, plans=BatchPlanCache)
        if rank:
            # The engine looks for the other rank on the standard streams. on_cards.py has put them aside.
            for fd, stream in enumerate(on_cards.JOB['channel']):
                os.dup2(stream.fileno(), fd)
        cls.model = engine.__enter__()
        cls.addClassCleanup(engine.__exit__, None, None, None)
        prefill = serve_worker.prefill(cls.model, ours)
        cls.chunked = prefill.__enter__()
        cls.addClassCleanup(prefill.__exit__, None, None, None)

    def say(self, *what):
        print(*what, file=sys.stderr, flush=True)

    def begin(self, rows):
        """A sequence with room for so many rows, and its slot."""
        from rapidtt.engine import Sequence
        seq = Sequence()
        self.model.reserve([seq])
        slot = self.model.slots[seq]
        if self.model.paged_kv:
            self.model.paged_kv.allocate_for_slot(slot, rows)
        return seq, slot

    def end(self, *sequences):
        for seq in sequences:
            if self.model.paged_kv:
                self.model.paged_kv.free_slot(self.model.slots[seq])
        self.model.retire(sequences)

    def logits(self, sequences, chunks, **options):
        """The bits of the logits of a step [row, token]. None on the host without the last layer."""
        rows = self.model.run(sequences, chunks, True, True, **options)
        return None if rows is None else np.array(rows).view('<u4').copy()

    def differences(self, a, others, rows):
        """The planes of the state in which other slots differ from slot a after so many rows: {name: {slot: (rows, the first ones, how
        much: the norm of the difference, if they are numbers)}}."""
        from rapidtt.v41 import kv_plan
        from rapidtt.spec import STATE
        storage, pool, found = self.model.storage, self.model.paged_kv, {}
        used = -(-rows//kv_plan.PAGE_TOKENS)
        for card, pages in enumerate(storage.pages):
            for name in sorted(pages, key=lambda n: [int(x) if x.isdigit() else x for x in re.split(r'(\d+)', n)]):
                if name not in STATE:
                    continue
                plane, data = STATE[name], pages[name].cpu().to_numpy()
                if plane.carry:
                    continue                            # what another sequence left is still there
                live = plane.rows_of(rows//plane.ratio) # the rows behind them are of another sequence, if the ring is not full

                def of(slot):
                    if plane.kind == 'pages' and pool:
                        n = kv_plan.PAGE_ROWS[name]
                        return np.concatenate([data[int(p)*n:(int(p)+1)*n] for p in pool.page_table_host[slot, :used]])[:live]
                    n = data.shape[0]//storage.slots
                    return data[slot*n:(slot+1)*n][:live]
                want = of(a)
                bad = {b: np.flatnonzero((want != of(b)).any(1)) for b in others}
                far = lambda b: (np.linalg.norm(np.nan_to_num(want.view('f')-of(b).view('f')))/np.linalg.norm(want.view('f'))    # noqa: E731
                                 if name.split('.')[1] in ('window', 'keys') else float('nan'))
                bad = {b: (len(x), x[:6].tolist(), f'{far(b):.2g}') for b, x in bad.items() if len(x)}
                if bad:
                    found[f'{name} on card {card}'] = bad
        return found
