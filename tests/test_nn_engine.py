"""The engine of the models on nn/cards.py, without cards: nn_fake.py stands for them, nn_toy.py for the model."""
import os
import random
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.engine import Engine, Sequence
from rapidtt.host_sampler import HostSampler, SamplingParams
from rapidtt.link import HELLO, IDS, Alone
from rapidtt.nn.driver import Driver
from rapidtt.nn.engine import SPARE, Chunks, StepEngine, packed
from rapidtt.nn.link import PAGE, SIZES, MeshLink
from rapidtt.nn.rows import Rows, Run
from rapidtt.v41.toy_hash import easy_next
from tests import srv_batch_ranks
from tests.nn_fake import Fake, Wires
from tests.nn_toy import EOS, Poor, Toy, after, following, keys
from tests.on_cards import count


def expected(tokens, position):
    """The token that follows position, computed from the text alone."""
    k = keys(tokens[:position+1], np.arange(position+1))
    return following(after(k, position), tokens[position], Toy.vocab)[0]


def engine(slots=4, pool=8*4096, net=Toy, measured=False, encoder=None, **mesh):
    """measured: its programs take the time that they take. Otherwise 3 ms for a part, and 1 ms more for every 128 rows."""
    cards = Fake(**mesh)
    e = StepEngine(cards, MeshLink(cards, None, None) if cards.wires else Alone(), net, None, slots=slots, pool_tokens=pool, encoder=encoder)
    e.copies.__class__ = Poor
    if not measured:
        take(e, lambda n, kind, *depth: 3+n/128)
    return e


def take(e, ms):
    """Every part of a program takes ms(*its key), and a step as long as its program."""
    for key, p in e.programs.items():
        p.ms = [ms(*key)]*len(p.parts)
    e.step_ms = {kind: [ms(e.step_key(n, True)[0], kind) for n in range(e.micro+1)] for kind in e.step_ms}


def both(run, **mesh):
    """run(engine, rank) for the two ranks of one mesh, each in its thread. Gives what they return or raise."""
    wires, got = Wires(), [None, None]

    def start(rank):
        try:
            got[rank] = run(engine(hosts=2, rank=rank, wires=wires, **mesh), rank)
        except Exception as exc:        # noqa: BLE001 - the test looks at it
            got[rank] = exc
    threads = [threading.Thread(target=start, args=(rank,)) for rank in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    return got


def text(rng, n):
    return [rng.randrange(100, 30000) for _ in range(n)]


class Steps(unittest.TestCase):
    def test_interface(self):
        e = engine()
        for name in Engine.__annotations__:
            self.assertTrue(hasattr(e, name), name)
        self.assertEqual((e.micro, e.max_rows, e.draft_block, e.slot_count, e.slot_positions), (16, 16, 7, 4, 8*4096))
        self.assertEqual((e.recorded, e.input_rows, e.warm, e.paged_kv.used_count), (0, 0, True, 0))
        self.assertEqual(e.step_key(3, True), (4, 'ids'))
        e.close()

    def test_rows_of_many_sequences(self):
        """Sequences grow in steps of any composition, take rows back, and leave their slot to others."""
        for mesh in dict(), dict(per_host=2), dict(hosts=2, per_host=2, rank=1):
            with self.subTest(mesh):
                rng, e = random.Random(1), engine(**mesh)
                live = []
                for step in range(60):
                    if len(live) < e.slot_count and rng.random() < .4:
                        s = Sequence()
                        e.reserve([s])
                        live.append(s)
                    if not live:
                        continue
                    some = rng.sample(live, rng.randint(1, len(live)))
                    chunks = [text(rng, rng.randint(1, e.micro//len(some))) for _ in some]
                    for s, chunk in zip(some, chunks):
                        e.paged_kv.allocate_for_slot(e.slots[s], len(s.tokens)+len(chunk))
                    kind = rng.choice(('write', 'ids', 'logits'))
                    out = e.run(some, chunks, kind != 'write', full=kind == 'logits')
                    want = [expected(s.tokens, len(s.tokens)-len(c)+i) for s, c in zip(some, chunks) for i in range(len(c))]
                    self.assertEqual(e.last_ids, [] if kind == 'write' else want)
                    if kind == 'logits':
                        self.assertEqual((out.shape, out.argmax(-1).tolist()), ((len(want), e.vocab), want))
                    for s in some:
                        del s.tokens[len(s.tokens)-rng.randint(0, min(8, len(s.tokens)-1)):]
                    if rng.random() < .2:
                        s = live.pop(rng.randrange(len(live)))
                        e.paged_kv.free_slot(e.slots[s])
                        e.retire([s])
                self.assertEqual(e.recorded, 0)

    def test_chunks(self):
        """A prompt that is fed in chunks and steps gives the same tokens. Steps of others run in between."""
        rng, e = random.Random(2), engine()
        other, long = Sequence(), Sequence()
        e.reserve([other, long])
        e.paged_kv.allocate_for_slot(e.slots[other], 200)
        prompt = text(rng, 5003)
        feeder = Chunks(e)
        e.paged_kv.allocate_for_slot(e.slots[long], len(prompt))
        for n in 1024, 1024, 1024, 1024, 700, 32, 64, 64:
            first = len(long.tokens)
            for ms in feeder.run_chunk(prompt, first, n, slot=e.slots[long]):
                self.assertGreater(ms, 0)
                e.run([other], [text(rng, 1)], True)
                self.assertEqual(e.last_ids, [expected(other.tokens, len(other.tokens)-1)])
            long.tokens.extend(prompt[first:first+n])
            long.tokens = long.tokens[:-(len(long.tokens) % 32) or None]        # a chunk starts at a multiple of 32
        rest = prompt[len(long.tokens):]
        for i in range(0, len(rest), e.micro):
            e.run([long], [rest[i:i+e.micro]], True)
        self.assertEqual((len(long.tokens), e.last_ids[-1]), (5003, expected(prompt, 5002)))
        with self.assertRaises(ValueError):
            next(feeder.run_chunk(prompt, 7, 64, slot=e.slots[long]))

    def test_a_tail_wants_nothing_from_the_net(self):
        """What a Net sends for some rows is for the program that computes them. A tail would not take the parcel, and the next step of this width would wait
        for ever until somebody does: so four cards stood still at the second question about a long text."""
        e, s, prompt, asked = engine(), Sequence(), text(random.Random(4), 64), []
        e.reserve([s])
        e.paged_kv.allocate_for_slot(e.slots[s], 100)
        with patch.multiple(e.net, feed=lambda rows, runs: asked.append(('feed', rows.most)), follow=lambda rows, runs: asked.append(('follow', rows.most))):
            for _ in Chunks(e).run_chunk(prompt, 0, 64, slot=e.slots[s]):
                pass
            s.tokens.extend(prompt)
            e.tail(s)
            e.end()
            self.assertEqual(e.last_ids, [expected(prompt, 63)])
            self.assertEqual(asked, [('feed', 64), ('follow', 64)])
            e.run([s], [e.last_ids], True)
            self.assertEqual(asked[2:], [('feed', e.widths[0]), ('follow', e.widths[0])])
        self.assertEqual(e.last_ids, [expected(s.tokens, 64)])

    def test_which_chunk(self):
        """A step of 16 rows takes 3.1 ms here, a chunk of up to 64 takes 7, and one of up to 1024 takes 22."""
        e = engine()
        for n in e.chunk_rows:
            e.programs[n, 'tail', 'ids'].ms = [1.]
        feeder = Chunks(e)
        self.assertEqual(feeder.MIN_TOKENS, 33)         # three steps, or a chunk and its tail
        # Three short chunks and a tail take 22 ms. With 18 rows more, in two steps, it would be 27.
        self.assertEqual([feeder.best(n) for n in (33, 64, 72, 192, 210, 1024, 5000)], [33, 64, 64, 64, 210, 1024, 1024])
        e.programs[64, 'chunk'].ms = [8.3]              # two full steps and one of 4 rows take less than this and its tail, but not with 5 rows
        self.assertEqual(Chunks(e).MIN_TOKENS, 37)
        e.programs[64, 'chunk'].ms = [7]
        e.net.tails = False                             # the last token has a step of its own, with up to 15 others
        feeder = Chunks(e)
        self.assertEqual(feeder.MIN_TOKENS, 3*16)
        # Behind 200 rows that go in chunks of 64 the last 8 need no step of their own.
        self.assertEqual([feeder.best(n) for n in (50, 64, 200, 210, 1024, 5000)], [50, 64, 64, 210, 1024, 1024])
        # Two short chunks and three steps, or one long chunk?
        e.programs[64, 'chunk'].ms, e.programs[1024, 'chunk'].ms = [10], [27]
        self.assertEqual([Chunks(e).best(n) for n in (64, 128, 176, 192)], [64, 64, 176, 192])
        # They are slower than steps, but the rows of an image have no other way.
        e.programs[64, 'chunk'].ms, e.programs[1024, 'chunk'].ms = [100], [1000]
        feeder = Chunks(e)
        self.assertGreater(feeder.MIN_TOKENS, e.net.context)
        self.assertEqual([feeder.best(n) for n in (9, 64, 100, 3000)], [9, 64, 100, 1024])

    def test_the_host_stays_behind_the_cards(self):
        """It goes on shortly before they are through with the last chunk that it has sent."""
        e, done = engine(), []
        feeder, s, prompt = Chunks(e), Sequence(), text(random.Random(3), 1100)
        letter = SimpleNamespace(number=7, due=0, taken=SimpleNamespace(wait=lambda number: done.append(('begun', number))))
        e.reserve([s])
        e.paged_kv.allocate_for_slot(e.slots[s], len(prompt))
        program = e.programs[1024, 'chunk']
        program.ms = [70., 90.]
        for _ in feeder.run_chunk(prompt, 0, 1024, slot=e.slots[s]):
            pass
        with patch.object(program, 'post', [letter]), patch('time.sleep', done.append):
            feeder.rest()
        self.assertEqual(done, [('begun', 7), .1])

    def test_chunks_that_begin_earlier(self):
        """A Net can want its chunks to begin at multiples of more than 32. Rows that are there already are computed again then."""
        rng, e, begun = random.Random(4), engine(), []
        e.net.grain, write = 256, Rows.write
        s, prompt = Sequence(), text(rng, 2500)
        self.assertEqual([Chunks(e).best(n, 96) for n in (50, 900, 2000)], [50, 900, 928])
        with patch.object(Rows, 'write', lambda rows, runs, more: (rows.chunk and begun.append(runs[0][:2]+runs[0][-1:]), write(rows, runs, more))[1]):
            e.prefill([s], [prompt[:96]])
            begun.clear()
            e.prefill([s], [prompt[96:-1]])
        self.assertEqual((begun, s.tokens), ([(0, 0, 96), (0, 1024, 0), (0, 2048, 0)], prompt[:-1]))        # slot, start, again
        e.run([s], [prompt[-1:]], True)
        self.assertEqual((e.last_ids, e.input_rows), ([expected(prompt, 2499)], 2500))

    def test_a_part_that_takes_longer(self):
        """Who waits for a chunk behind a long text is told what its parts take there."""
        rng, e = random.Random(5), engine()
        s, prompt = Sequence(), text(rng, 2200)
        e.net.longer = lambda part, rows, first: part*rows*first/1024
        e.prefill([s], [prompt[:1024]])
        self.assertEqual(list(Chunks(e).run_chunk(prompt, 1024, 1024, slot=e.slots[s])), [11., 11.+1024])

    def test_prefill(self):
        rng, e = random.Random(3), engine()
        s, prompt = Sequence(), text(rng, 1337)
        for part in (prompt[:37], prompt[37:1330], prompt[1330:-1]):
            e.prefill([s], [part])
        self.assertEqual(s.tokens, prompt[:-1])
        e.run([s], [prompt[-1:]], True)
        self.assertEqual(e.last_ids, [expected(prompt, 1336)])

    def test_drafts(self):
        e = engine()
        sequences = [Sequence() for _ in range(3)]
        for s, t in zip(sequences, (200, 300, 400)):
            e.prefill([s], [[t, t+1]])
        entries = [(e.slots[s], 2, 500+i) for i, s in enumerate(sequences)]
        want = [[easy_next(500+k), easy_next(easy_next(500+k)), easy_next(easy_next(easy_next(500+k)))] for k in range(3)]
        self.assertEqual(e.depths, {1: (3, 7), 2: (7,), 4: (3,)}, 'fewer, if a smaller step has room for them')
        with patch.object(e.net, 'feed', wraps=e.net.feed) as feed:
            self.assertEqual(e.draft_multi(entries, 3), want)
        self.assertEqual([run.text for run in feed.call_args.args[1]], [None]*3, 'by this a Net knows that these are rows of a draft')
        self.assertIsNone(e.draft_multi(entries, 4), 'three sequences do not fit with so many')
        self.assertEqual(e.draft_proposal(2, 501, 3, slot=1), want[1])
        e.draft_ahead(2, [1, 502], slot=2)
        self.assertTrue(e.drafting_ahead())
        with patch.object(e, '_draft', side_effect=AssertionError('it is already under way')):
            self.assertEqual(e.draft_proposal(2, 502, 7, slot=2)[:3], want[2])
        self.assertFalse(e.drafting_ahead())
        e.draft_multi_ahead(entries, 3)
        e.discard_drafts()
        self.assertFalse(e.drafting_ahead())

    def test_pool(self):
        """The KV gets all pages that there is room for, or as many as somebody asks for."""
        page = 8*4096                   # bytes
        with patch.object(Fake, 'free', SPARE+16*page+99):          # two in each bank
            for asked, pages in (None, 16), (3*4096, 3):
                e = engine(slots=3, pool=asked)
                self.assertEqual((e.paged_kv.total_pages, e.slot_positions, e.storage.page_bytes()), (pages, pages*4096, page))
                self.assertEqual([len(e.storage.planes[name].parts[0]) for name in ('toy.global', 'toy.window')], [pages, 3])
            with self.assertRaisesRegex(MemoryError, '405,504 positions.*GB per card.*maximum is 65,536'):
                engine(slots=3, pool=99*4096)
            with self.assertRaisesRegex(MemoryError, 'each of 17 sequences at least one KV page'):
                engine(slots=17, pool=None)
        # Both holes are used, and the programs have what is left of the larger one.
        self.assertEqual(packed([300, 900], [200, 200, 90]), [10, 700])
        self.assertIsNone(packed([300, 900], [800, 400]))

    def test_extra(self):
        """A Net can use memory for what makes it faster, as long as the KV keeps its least, and then leave out one of its chunks."""
        page, rooms = 8*4096, []

        class More(Toy):
            def extra(self, room):
                rooms.append(room//page)
                if room >= 5*page:
                    self.chunks = 1024,
        with patch.object(Fake, 'free', SPARE+70*page):
            # Both card counts prefer a full context over a second copy.
            for options, room, chunks in ((dict(), 0, [64, 1024]), (dict(pool=4*4096), 66, [1024]), (dict(per_host=2), 0, [64, 1024])):
                e = engine(net=More, **{'pool': None, **options})
                self.assertEqual((rooms.pop(), e.chunk_rows, sorted(n for n, kind, *_ in e.programs if kind == 'chunk')), (room, chunks, chunks))

    def test_fewer_drafts(self):
        """If a model makes them one after the other, there are programs for fewer of them, and the smallest one that has enough runs."""
        class Rounds(Toy):
            block, rounds = 5, True
        e, s = engine(net=Rounds), Sequence()
        e.prefill([s], [[7, 8]])
        self.assertEqual(e.depths, {1: (1, 2, 4, 5), 2: (1, 2, 4, 5), 4: (1, 2, 3)})
        self.assertEqual([e.drafts(*asked) for asked in ((1, 1), (2, 3), (3, 2), (4, 4), (5, 1))],
                         [(1, 'draft', 1), (2, 'draft', 4), (4, 'draft', 2), None, None])
        for depth in range(1, 6):
            with patch.object(e.net, 'draft', side_effect=AssertionError('it is recorded')):
                got, = e.draft_multi([(e.slots[s], 2, 500)], depth)
            self.assertEqual((len(got), got[0]), (depth, easy_next(500)))

    def test_refusals(self):
        e, s = engine(slots=1), Sequence()
        e.reserve([s])
        with self.assertRaises(ValueError):
            e.reserve([Sequence()])
        with self.assertRaises(ValueError):
            e.run([s], [[1]*17], True)
        with patch.object(e.net, 'feed', side_effect=RuntimeError), self.assertRaises(RuntimeError):
            e.run([s], [[1]], True)
        with self.assertRaisesRegex(RuntimeError, 'failed'):
            e.run([s], [[1]], True)



class TwoRanks(unittest.TestCase):
    """The ranks of one mesh have only the wires between their cards to tell each other something."""
    REQUESTS = (dict(temperature=1.3, top_p=.9, top_k=50, seed=1),
                dict(temperature=.1, seed=2, repetition_penalty=1.4, presence_penalty=2, frequency_penalty=2, logit_bias={500: 14.}),
                dict(temperature=1, min_p=1e-6, seed=3, min_tokens=30, logit_bias={EOS: 12., 500: 9.}, logprobs=True, top_logprobs=3),
                dict(temperature=0))

    def sample(self, e, rank, spoil=lambda step, rank, samplers: None):
        """Forty steps for some of four requests each: one row, or a drafted block. What every rank has drawn."""
        rng, live = random.Random(4), []
        for request in self.REQUESTS:
            prompt = text(rng, rng.randint(2, 200))
            s = Sequence()
            e.prefill([s], [prompt[:-1]])
            live.append((s, prompt[-1:], HostSampler(SamplingParams(**request), prompt), []))
        for step in range(40):
            spoil(step, rank, [sampler for *_, sampler, _ in live])
            some = rng.sample(live, rng.randint(1, 4))
            depth = rng.choice((0, 3))
            drafts = e.draft_multi([(e.slots[s], len(s.tokens), last[0]) for s, last, *_ in some], depth) if depth else [[]]*len(some)
            starts = [len(s.tokens) for s, *_ in some]
            for (s, *_), start in zip(some, starts):
                e.paged_kv.allocate_for_slot(e.slots[s], start+1+depth)
            logits = e.run([s for s, *_ in some], [last+d for (_, last, *_), d in zip(some, drafts)], True, full=True)
            for i, ((s, last, sampler, drawn), draft, start) in enumerate(zip(some, drafts, starts)):
                tokens, scores = sampler.speculate(logits[i*(1+depth):(i+1)*(1+depth)], draft)
                drawn.append((tokens, scores))
                del s.tokens[start+len(tokens):]
                last[:] = tokens[-1:]
                e.note(id(None), tokens)
        return [drawn for *_, drawn in live]

    def test_they_draw_the_same(self):
        """Each rank has samplers of its own. Seeds, penalties, the least number of tokens: all that they remember is the same."""
        a, b = both(self.sample, per_host=2)
        self.assertEqual(a, b)
        self.assertTrue(all(len(drawn) > 10 for drawn in a), a)
        self.assertTrue(any(len(tokens) > 1 for drawn in a for tokens, _ in drawn), 'no draft was accepted')
        alone = self.sample(engine(), 0)
        self.assertEqual(a, alone)

    def test_samplers_that_differ(self):
        """One token of one rank is another one, or it has forgotten what it has drawn: the next step stops both."""
        def another_seed(step, rank, samplers):
            if step == 5 and rank:
                samplers[0].rng.random()

        def forgets(step, rank, samplers):
            if step == 5 and rank:
                samplers[1].counts.clear()
                samplers[1]._edits = None
        for spoil in another_seed, forgets:
            with self.subTest(spoil.__name__):
                got = both(lambda e, rank: self.sample(e, rank, spoil))
                self.assertEqual([str(x) for x in got], ['the ranks have not done the same']*2)

    def test_rows_that_differ(self):
        def run(e, rank, first=(7, 8), token=5, note=0):
            s = Sequence()
            e.prefill([s], [first])
            e.note(note)
            e.run([s], [[token]], True)
        for what in dict(token=1), dict(first=1), dict(note=1):
            def differ(e, rank):
                run(e, rank, **{name: (7, 8+rank) if name == 'first' else 5+rank for name in what})
            with self.subTest(what):
                got = both(differ)
                self.assertEqual([str(x) for x in got], ['the ranks have not done the same']*2)
        # Programs of another shape do not even get so far.
        got = both(lambda e, rank: run(e, rank, first=list(range(200, 300 if rank else 216))))
        self.assertTrue(all(isinstance(x, (RuntimeError, TimeoutError)) for x in got), got)

    def test_places_that_differ(self):
        """One host has 64 bytes more free: a tensor is somewhere else there, and what TT-NN sends between the hosts would go to the wrong place."""
        holes = Fake.holes
        with patch.object(Fake, 'holes', lambda cards: [*holes(cards), *[64]*cards.rank]):
            got = both(lambda e, rank: e)
        self.assertEqual([str(x)[:55] for x in got], ['the two hosts have their tensors at different places of']*2)

    def test_times_are_the_same(self):
        """How long a part of a chunk takes decides who comes next: the clocks of the two hosts must not."""
        def run(e, rank):
            return {key: p.ms for key, p in e.programs.items()}, e.step_ms
        (a, steps), b = both(run, measured=True)
        self.assertEqual((a, steps), b)
        self.assertEqual({kind: len(ms) for kind, ms in steps.items()}, {None: 17, 'ids': 17, 'logits': 17})
        self.assertEqual({len(ms) for (_, kind, *_), ms in a.items() if kind == 'chunk'}, {2})
        self.assertTrue(all(t > 0 for ms in a.values() for t in ms))

    def test_news(self):
        """Only one rank knows of a request. With the next step the other one knows that there is something."""
        def run(e, rank):
            s, told, news = Sequence(), [], []
            e.news = lambda: rank and bool(news)
            e.prefill([s], [[7, 8]])
            for step in range(6):
                if step == 3:
                    news.append('a request')
                if step == 5:
                    news.clear()
                e.run([s], [[9]], step % 2 == 0)
                told.append(e.told)
            return told
        self.assertEqual(both(run), [[False, False, False, True, True, False]]*2)

    def test_frames(self):
        """What is not in a step goes over the same wires: of any size, in both directions, and always one for one."""
        def run(e, rank):
            link, got, random_bytes = e.link, [], random.Random(6).randbytes
            for i, size in enumerate((64, 0, PAGE-20, PAGE, 300000, SIZES[-1]*PAGE*2+4)):
                data = random_bytes(size)
                if i % 2 == rank:
                    link.send(IDS, i, 7, data[:10], data[10:])
                else:
                    got.append(link.recv(IDS, i, 7, size) == data)
            link.agree(50, bytes(32), 'different')
            got.append(link.both(58, 1, b'rank'+bytes([rank])))
            return got, link.sent+link.received
        a, b = both(run)
        said = b'rank\0', b'rank\1'
        self.assertEqual((a, b), (([True]*3+[said], b[1]), ([True]*3+[said], a[1])))

    def test_frames_that_do_not_fit(self):
        def run(e, rank, what):
            if what == 'digest':
                e.link.agree(50, bytes([rank]*32), 'different')
            elif rank:
                e.link.send(IDS, 40, 1, bytes(4))
            else:
                e.link.recv(IDS, 41, 1, 4)
        self.assertEqual([str(x) for x in both(lambda e, rank: run(e, rank, 'digest'))], ['different']*2)
        wrong, fine = both(lambda e, rank: run(e, rank, 'layer'))
        self.assertIsInstance(wrong, ValueError)
        self.assertIsNone(fine)

    def test_a_chunk_says_nothing(self):
        def run(e, rank):
            s, prompt = Sequence(), text(random.Random(1), 1500)
            e.reserve([s])
            e.paged_kv.allocate_for_slot(e.slots[s], len(prompt))
            told = []
            for first, n in (0, 1024), (1024, 475):
                for _ in Chunks(e).run_chunk(prompt, first, n, slot=e.slots[s]):
                    pass
                s.tokens.extend(prompt[first:first+n])
                told.append(e.told)
            e.run([s], [prompt[-1:]], True)
            return told, e.told, e.last_ids, [expected(prompt, len(prompt)-1)]
        for told, last, ids, want in both(run):
            self.assertEqual((told, last, ids), ([True, True], False, want))


class Driven(unittest.TestCase):
    """BatchDriver on both ranks of a mesh of two hosts: every request gets what its text alone gives."""
    def test_requests(self):
        engines = both(lambda e, rank: e, slots=4, pool=8*4096)

        def create(link, **_):
            e = engines[link.rank]
            e.pages = {}
            return e
        with (patch.object(srv_batch_ranks.ToyMultiExecutor, 'create', create), patch.object(srv_batch_ranks, 'ToyPrefill', Chunks),
              patch.object(srv_batch_ranks, 'BatchDriver', Driver), patch.object(srv_batch_ranks, 'ToyCopies', lambda e: e.copies)):
            ranks = srv_batch_ranks.BatchRanks(max_batch=4, slots=4, pool_tokens=8*4096)
        rng, sent = random.Random(5), {}
        ranks.wait_barrier(1)
        ranks.barrier_send({'op': 'batch'})
        for i, n in enumerate((5, 700, 1, 33, 2100, 64, 300, 12)):
            sent[f'r{i}'] = text(rng, n)
            header = dict(op='generate', id=f'r{i}', max_tokens=30 if i else 200, mode='greedy', sampling={'temperature': 0})
            ranks.fifo_send(header, sent[f'r{i}'])
        done = ranks.wait_done(sent)
        for rid, prompt in sent.items():
            tokens, want = ranks.tokens(rid), list(prompt)
            for _ in tokens:
                want.append(expected(want, len(want)-1))
            self.assertEqual((rid, tokens), (rid, want[len(prompt):]))
            self.assertIn(done[rid]['finish'], ('length', 'eos'))
        self.assertTrue(any(e['ev'] == 'prefill' for e in ranks.events()), 'no prompt went in chunks')
        self.assertTrue(sum(d['accepted'] for d in done.values()), 'no draft was accepted')
        ranks.shutdown(2)


@unittest.skipUnless(os.environ.get('RAPIDTT_TTNN'), 'cards')
class OnCards(unittest.TestCase):
    """The same engine on real cards, with a Net of a few operations of TT-NN."""
    def on(self, per_host):
        from rapidtt.nn.cards import Cards
        from tests.nn_small import Small
        cards = Cards(per_host=per_host, trace_bytes=32 << 20)
        self.addCleanup(cards.close)
        start = time.monotonic()
        e = StepEngine(cards, Alone(), Small, None, slots=4, pool_tokens=1 << 16)
        print(f'{per_host} cards: {len(e.programs)} programs in {time.monotonic()-start:.1f} s')
        self.assertGreater(sum(e.holes()), 20e9)
        rng, left = random.Random(1), np.zeros(256)
        e.kv_changed()
        for n, width in ((64, 64), (200, 256), (256, 256)):
            tokens = [rng.randrange(4096) for _ in range(n)]
            feeder, s = Chunks(e), Sequence()
            e.reserve([s])
            e.paged_kv.allocate_for_slot(e.slots[s], n)
            for ms in feeder.run_chunk(tokens, 0, n, slot=e.slots[s]):
                self.assertGreater(ms, 0)
            left = Small.expect_left(tokens, width)
            e.paged_kv.free_slot(e.slots[s])
            e.retire([s])
        sequences = [Sequence() for _ in range(4)]
        e.reserve(sequences)
        for full in (False, True)*4:
            some = rng.sample(sequences, rng.randint(1, 4))
            chunks = [[rng.randrange(4096) for _ in range(rng.randint(1, 8))] for _ in some]
            got = e.run(some, chunks, True, full=full)
            want = np.stack([Small.expect(t, e.slots[s], left) for s, c in zip(some, chunks) for t in c])
            self.assertEqual(e.last_ids, want.argmax(-1).tolist())
            if full:
                np.testing.assert_allclose(got, want, atol=.5)
        entries = [(i, 5, rng.randrange(4096)) for i in range(3)]
        self.assertEqual(e.draft_multi(entries, 3), [Small.expect_draft(t) for _, _, t in entries])
        s, times = sequences[0], 1 if os.environ.get('RAPIDTT_SIMULATED') else 50       # there is no time in the simulator
        for full, name in ((False, 'tokens'), (True, 'logits')):
            for n in (1, 8, 32):
                start = time.monotonic()
                for _ in range(times):
                    e.run([s], [[1]*n], True, full=full)
                print(f'{per_host} cards: a step of {n} rows with its {name} {1e3*(time.monotonic()-start)/times:.3f} ms')
        for what, table in (('table', e.rows[32]), ('pages', None)):
            start = time.monotonic()
            for i in range(times):
                if table:
                    table.send([Run(0, 0, [i]*32)])
                else:
                    e.paged_kv.dirty = True
                    e.sync_page_table()
            middle = time.monotonic()
            cards.tt.synchronize_device(cards.mesh)
            print(f'{per_host} cards: sending the {what} {1e6*(middle-start)/times:.0f} us, '
                  f'until it is there {1e6*(time.monotonic()-start)/times:.0f} us')
        self.assertEqual(e.drain(), per_host)
        e.close()

    def test_one(self):
        self.on(1)

    @unittest.skipIf(os.environ.get('RAPIDTT_SIMULATED') == '4', 'the fabric takes all cards of a simulator')
    @unittest.skipIf(count() == 1, 'two cards')
    def test_two(self):
        self.on(2)

    @unittest.skipUnless(os.environ.get('RAPIDTT_SIMULATED') == '4', 'one process has four cards only in the simulator')
    def test_four(self):
        self.on(4)


if __name__ == '__main__':
    unittest.main()
