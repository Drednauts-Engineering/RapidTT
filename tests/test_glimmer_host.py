"""Why the cards wait for the host in a round of Muse Glimmer 1.5: the drafts, and the step that verifies them.

    bin/rapidtt python -m tests.on_cards tests.test_glimmer_host.Host.test_loop                      # muse-glimmer-1.5 in config/active.json

test_loop is the bare loop of the engine, as in test_glimmer_release.Times, on one card or more, and test_usual the same without letters and answers
(nn/mail.py). test_server is the scheduler of the server (nn/driver.py) with real prompts, on one card, and test_pieces each piece alone, again and
again, while the card has nothing to do.

A card waits twice in a round, from the end of one program to the start of the next one. Its own clock says how long (tools/measure). The host has
    a   until the drafts are sent
    b   from when their answer is there until the host has chosen them: Flash.walk()
    c   until the step is sent
    d   from when its answer is there until the next round begins
and everything else is `wait`: for an answer, and what the host does while the card works."""
from contextlib import ExitStack, contextmanager
import cProfile
import json
import os
import pstats
import sys
import threading
import time
from unittest.mock import patch

import numpy as np

from tools import measure           # before the model is made
from tools.measure.programs import Listener
from rapidtt.engine import Sequence
from rapidtt.host_sampler import SamplingParams
from rapidtt.nn import cards, driver, engine, flash, mail, rows
from rapidtt.nn.rows import everywhere
from tests import test_nn_glimmer
from tests.nn_glimmer import OFFICIAL
from tests.test_glimmer_release import HOME, Release

PARTS = 'a', 'b', 'c', 'd', 'wait'
KINDS = {'the answer': ('Program.read', 'Cards.read_all'), 'table': ('Rows', 'Cards'), 'execute_trace': ('Program.replay >',),
         'choice of the drafts': ('Flash.walk',), 'the scheduler': ('Driver',), 'the rest of Python': ('',)}        # what the names begin with


def us(ns):
    return round(float(np.median(ns))/1e3, 1)


class Marks:
    """Every moment of the host belongs to the part of the round and to the innermost function that is watched. rounds: of each the ns of
    (part, function), how many programs it has sent, and the moments when it sent one or had its first result. Only the thread that makes the
    marks is watched."""
    def __init__(self, c):
        self.stack, self.part, self.then, self.back, self.rounds, self.here = ['the loop'], 'd', 'd', [], [], None
        self.last, self.thread = time.perf_counter_ns(), threading.get_ident()
        e, d = engine.StepEngine, driver.Driver
        self.watch(e, '_draft', begin=self.begin)
        self.watch(engine.Program, 'replay', end=self.replayed)
        self.watch(flash.Flash, 'walk', end=lambda: self.to('c' if self.part == 'b' else self.part))
        for owner, names in {e: 'draft_multi draft_multi_ahead run note _say _hear _run _send sync_page_table logits', rows.Rows: 'post write',
                             cards.Cards: 'fill _on_host', engine.Program: 'read',
                             d: 'decide tick _radix_ready _step _drafting _worth _ensure_pages _draw _register_radix_blocks _emit_tok _retire'}.items():
            for name in names.split():
                self.watch(owner, name)
        for name in 'copy_host_to_device_tensor', 'host_tensor_from_bytes', 'from_host_shards':
            self.watch(c.tt, name)
        self.watch(c.tt, 'execute_trace', begin=lambda: self.here[2].append(self.last))
        for answer in mail.Answer, mail.Copy:
            self.watch(answer, 'wait', end=self.landed)
        self.here = {}, [], []

    def to(self, part):
        now, key = time.perf_counter_ns(), (self.part, self.stack[-1])
        self.here[0][key], self.last, self.part = self.here[0].get(key, 0)+now-self.last, now, part

    def begin(self):
        self.to('a')
        self.rounds.append(self.here)
        self.here = {}, [], []

    def replayed(self):
        self.then = 'b' if self.part == 'a' else 'd'
        self.here[1].append(self.then)
        self.to('wait')

    def landed(self):
        if self.part == 'wait':
            self.to(self.then)
            self.here[2].append(self.last)

    def watch(self, owner, name, begin=None, end=None):
        f, short = getattr(owner, name), owner.__name__.rsplit('.', 1)[-1]
        within = short in ('ttnn', 'rows')                  # who has called it

        def watched(*args, **options):
            if threading.get_ident() != self.thread:
                return f(*args, **options)
            self.to(self.part)
            self.stack.append(f'{self.stack[-1].split(" > ")[0]} > {name}' if within else f'{short}.{name}')
            if begin:
                begin()
            try:
                return f(*args, **options)
            finally:
                self.to(self.part)
                if end:
                    end()
                self.stack.pop()
        self.back.append((owner, name, vars(owner).get(name, f)))
        setattr(owner, name, watched)

    def close(self):
        for owner, name, f in reversed(self.back):
            setattr(owner, name, f)
        self.rounds = [*self.rounds[1:], self.here]

    def between(self):
        """ns from the first result to the next execute_trace(): in the round, and from its end to the next one."""
        at = np.array([moments for _, _, moments in self.rounds if len(moments) == 4])          # sent, there, sent, there
        return at[:, 2]-at[:, 1], at[1:, 0]-at[:-1, 3]

    def report(self, title):
        """The median of every number, and in the first line that of the sums. Not of the first rounds."""
        some = [here for here, sent, _ in self.rounds[min(5, len(self.rounds)//2):] if sent == ['b', 'd']]
        if not some:
            return print(f'{title}: no round')
        of = {name: [us([here.get((part, name), 0) for here in some]) for part in PARTS] for name in sorted({name for here in some for _, name in here})}
        sums, whole = [us([sum(ns for (p, _), ns in here.items() if p == part) for here in some]) for part in PARTS], us([sum(here.values()) for here in some])
        kinds = {kind: [0]*4 for kind in KINDS}
        for name, took in of.items():
            kind = next(kind for kind, begins in KINDS.items() if name.startswith(begins))
            kinds[kind] = [round(a+b, 1) for a, b in zip(kinds[kind], took)]
        print(f'\n### {title}: {len(some)} rounds of {whole:,.0f} us, the host {sum(sums[:4]):,.0f}\n\n| us | {" | ".join(PARTS)} |\n|---|'+'---:|'*len(PARTS))
        for name, took in [('**all**', sums), *((f'**{k}**', v) for k, v in kinds.items()), *sorted(of.items(), key=lambda x: -sum(x[1][:4]))]:
            if sum(took) >= .5:
                print(f'| {name} | '+' | '.join(f'{x:.1f}' if x >= .05 else '' for x in took)+' |')
        print('HOST', json.dumps(dict(title=title, rounds=len(some), whole=whole, parts=dict(zip(PARTS, sums)), kinds=kinds, of=of)), flush=True)




class Rounds:
    """What is measured. rounds: of the bare loop. tokens: of a user, alone and among eight. alone: so many users, one after the other. times: of
    every piece."""
    rounds, tokens, alone, times = 40, (96, 160), 4, 200

    @contextmanager
    def marks(self, title):
        marks = Marks(self.cards)
        try:
            yield marks
        finally:
            marks.close()
        marks.report(title)

    def loop(self, e, before=3000):
        measure.CALLS.listen(False)
        sequences = [Sequence() for _ in range(8)]
        e.reserve(sequences)
        for s in sequences:
            e.paged_kv.allocate_for_slot(e.slots[s], before+32)
            s.tokens.extend([1000]*before)
        for n, depth in (1, 15), (8, 3):
            some = sequences[:n]
            entries = [(e.slots[s], before, 1000) for s in some]

            def step():
                drafts = e.draft_multi(entries, depth)
                e.run(some, [[1000, *d] for d in drafts], True)
                for s in some:
                    del s.tokens[before:]

            self.waits(f'{n} x {depth+1} rows', step)
        for s in sequences:
            e.paged_kv.free_slot(e.slots[s])
        e.retire(sequences)

    def waits(self, title, step):
        """How long the first card of this host waits, first alone and then with the marks, which take time, too."""
        if 'RAPIDTT_SIMULATED' in os.environ:
            with self.marks(title):
                for _ in range(self.rounds):
                    step()
            return
        found = {}
        for watched in False, True:
            for _ in range(4):
                step()
            with Listener(self.cards) as heard, ExitStack() as stack:
                marks = stack.enter_context(self.marks(title)) if watched else None
                start = time.perf_counter()
                for _ in range(self.rounds):
                    step()
                took = 1e6*(time.perf_counter()-start)
            programs, kernels = heard.rows()
            programs = programs[0].reshape(self.rounds, -1, 3)
            first = [i for i, number in enumerate(programs[0, :, 0]) if any('nn_page_all' in k for k in kernels[number])][1]       # of the step
            clocks = programs[:, first, 1]-programs[:, first-1, 2], programs[1:, 0, 1]-programs[:-1, -1, 2]
            rate = (programs[-1, 0, 1]-programs[0, 0, 1])/(took*(1-1/self.rounds))
            found['with marks' if watched else 'alone'] = [us(1e3*c/rate) for c in clocks]
            if watched:                             # what is left is the way from the end of a program to the host, and from execute_trace() to the start
                found['on the way'] = [us(1e3*c[-len(ns):]/rate-ns[-len(c):]) for c, ns in zip(clocks, marks.between())]
            else:
                found |= dict(round=round(took/self.rounds), mhz=round(rate))
        print('WAITS', json.dumps(dict(title=title, cards=self.cards.n, **found)), flush=True)

    def pieces(self, e):
        """What the host has to do for the card, one by one, while the card has nothing to do: as it is, and in other forms."""
        c, tt, table, out = self.cards, self.cards.tt, e.rows[32], {}

        def timed(name, run, wait=lambda: tt.synchronize_device(c.mesh)):
            took = []
            for _ in range(self.times):
                wait()
                start = time.perf_counter_ns()
                run()
                took.append(time.perf_counter_ns()-start)
            out[name] = us(took)
        words = table.words.copy()
        one = [engine.Run(0, 3000, [1000]*16, None)]
        eight = [engine.Run(i, 3000, [1000]*4, None) for i in range(8)]
        timed(f'table, {len(words)} words in a letter', lambda: table.letter.write(words))
        timed(f'table, {len(words)} words to {c.grid.x*c.grid.y} cores', lambda: everywhere(c, words, table.table))
        for name, runs in (('1 x 16', one), ('8 x 4', eight)):
            timed(f'words of the table, {name}', lambda: table.write(runs, np.ones((32, e.net.more), 'f')))
        for size in 1024, 4096, 16384, 65536:
            page, a = c.put(np.zeros((1, size//4), '<u4'), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT), np.zeros((1, size//4), '<u4')
            timed(f'one page of {size} bytes to GDDR', lambda: c.fill(page, a))
            landing = c.landing(page)
            timed(f'one page of {size} bytes from GDDR', lambda: c.fetch([page], [landing]))
        small = engine.Program(c, lambda: (tt.slice(table.table, [0, 0], [1, 16], memory_config=tt.DRAM_MEMORY_CONFIG),))
        small.compile()
        small.record()
        timed('replay of one small program', small.replay)
        timed('replay of one small program and its result', lambda: (small.replay(), small.read()))
        small.close()
        print('PIECES', json.dumps(out, indent=1), flush=True)

    def serve(self, e, prompts):
        """The scheduler of the server, without the frontend: what it says goes to /dev/null."""
        measure.CALLS.listen(False)
        link, quiet = e.link, open(os.devnull, 'w')
        self.addCleanup(quiet.close)
        link.rank = driver.HEAD
        d = driver.Driver(e, link, max_batch=8, dspark_multi=True, control=driver.BatchControl(None), out=quiet)

        def ask(names, tokens, params):
            d.admit([(dict(op='generate', id=name, max_tokens=tokens, mode='sample' if params['temperature'] else 'greedy', cache=False,
                           sampling=SamplingParams(**params).to_wire()), prompts[name], ()) for name in names])
            d.batch_loop()
        names, sampled = list(prompts), [('sampled', dict(temperature=1., seed=1))]*(e.vocab == driver.VOCAB)
        for kind, params in ('greedy', dict(temperature=0)), *sampled:
            with self.marks(f'server, 1 user, {kind}'):
                for name in names[:self.alone]:
                    ask([name], self.tokens[0], params)
            with self.marks(f'server, 8 users, {kind}'):
                ask(names, self.tokens[1], params)
        for title, some in ('1 user', names[:1]), ('8 users', names):
            p, before = cProfile.Profile(), d.steps
            p.enable()
            ask(some, self.tokens[1], dict(temperature=0))
            p.disable()
            print(f'\n### cProfile: server, {title}, {d.steps-before} steps', flush=True)
            pstats.Stats(p, stream=sys.stdout).strip_dirs().sort_stats('tottime').print_stats(40)


class Host(Rounds, Release):
    def test_loop(self):
        self.loop(self.engine('standard', OFFICIAL))

    def test_usual(self):
        """The same in the ways of TT-NN."""
        with patch.object(mail, 'Mail', mail.Usual):
            e = self.engine('standard', OFFICIAL)
        self.loop(e)

    def test_server(self):
        self.serve(self.engine('standard', OFFICIAL), json.loads((HOME/'answers/prompts.json').read_text()))

    def test_pieces(self):
        self.pieces(self.engine('standard', OFFICIAL))


class Toy(Rounds, test_nn_glimmer.Small):
    """That it runs, also in the simulator, where the times mean nothing."""
    draft, rounds, tokens, alone, times = 2, 2, (2, 2), 1, 2

    def test_small(self):
        rng = np.random.default_rng(0)
        self.loop(self.engine)
        self.serve(self.engine, {f'p{i}': rng.integers(5, self.model.vocab-5, 20+i).tolist() for i in range(8)})
        self.pieces(self.engine)
