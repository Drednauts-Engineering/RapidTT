"""The scheduler of the models on nn/ (nn/driver.py) on the two ranks of one mesh, without cards: what every request gets does not depend
on the others, the ranks stay together without frames, and one that goes astray stops both."""
import gc
import itertools
import json
import os
import random
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.batch_driver import BatchControl
from rapidtt.engine import Engine, Sequence, complete
from rapidtt.host_sampler import SamplingParams
from rapidtt.images import FIRST, Grid
from rapidtt.lookup import Copies
from rapidtt.nn import engine as nn_engine, launch
from rapidtt.nn.driver import QUIET, TURN, Driver
from rapidtt.nn.engine import Chunks, StepEngine
from rapidtt.worker_proto import encode_request, request_record
from tests import srv_batch_ranks
from tests import nn_toy
from tests.nn_toy import Encoder, Lender, Linear, Spoilt, Stiff, Toy
from rapidtt.v41.toy_hash import mix, u
from tests.srv_harness import wait_until
from tests.test_nn_engine import EOS, both, engine, expected, take, text


def ranks(max_batch=4, slots=4, pages=8, step_delay=0., options={}, **mesh):
    """Two ranks, each with a driver, on one mesh. They have the FIFO and the streams of production. options: of the drivers."""
    launch.cores.cache_clear()      # it knows the cards of the last test, which have some 100 MB, in cycles: all tests together took 20 GB
    gc.collect()
    engines = both(lambda e, rank: e, slots=slots, pool=pages*4096, **mesh)
    for e in engines:
        if isinstance(e, Exception):
            raise e
        if step_delay:
            replay = e._send
            e._send = lambda *a, replay=replay, **kw: (time.sleep(step_delay), replay(*a, **kw))

    def create(link, **_):
        e = engines[link.rank]
        e.pages = {}
        return e
    with (patch.object(srv_batch_ranks.ToyMultiExecutor, 'create', create), patch.object(srv_batch_ranks, 'ToyPrefill', lambda e: Chunks(e) if e.chunk_rows else None),
          patch.object(srv_batch_ranks, 'ToyCopies', lambda e: e.copies),
          patch.object(srv_batch_ranks, 'BatchDriver', lambda *a, **kw: Driver(*a, dspark_multi=True, **options, **kw))):
        return srv_batch_ranks.BatchRanks(max_batch=max_batch, slots=slots, pool_tokens=pages*4096)


def request(rid, n, cache=False, **params):
    mode = 'sample' if params else 'greedy'
    return dict(op='generate', id=rid, max_tokens=n, mode=mode, cache=cache,
                sampling=SamplingParams(**(params or dict(temperature=0))).to_wire())


def continued(prompt, n):
    """The n tokens that follow a text."""
    whole = list(prompt)
    for _ in range(n):
        whole.append(expected(whole, len(whole)-1))
    return whole[len(prompt):]


def some(seed, count):
    rng, out = random.Random(seed), []
    for i in range(count):
        params = rng.choice(({}, dict(temperature=0, seed=i), dict(temperature=.9, seed=i), dict(temperature=1.2, top_p=.9, seed=i),
                             dict(temperature=.7, seed=i, frequency_penalty=.5, repetition_penalty=1.2, logprobs=True, top_logprobs=2),
                             dict(temperature=1, seed=i, min_tokens=9, logit_bias={EOS: 9., 700: 8.}, ignore_eos=i % 2 == 0)))
        out.append((request(f'r{i}', rng.randint(1, 60), **params), text(rng, rng.choice((1, 2, 20, 33, 80, 300, 1500, 4200)))))
    return out


class Ranks(unittest.TestCase):
    def alone(self, requests):
        """Every request by itself: greedy ones from their text, the others from a driver that has nothing else to do."""
        r, out = ranks(), {}
        for i, (header, prompt) in enumerate(requests, 1):
            r.wait_barrier(i)
            r.barrier_send(header, prompt)
            r.wait_done([header['id']])
            tokens = out[header['id']] = r.tokens(header['id'])
            if header['mode'] == 'greedy':
                self.assertEqual(tokens, continued(prompt, len(tokens)))
        r.shutdown(len(requests)+1)
        return out

    def test_together_as_alone(self):
        requests = some(1, 14)
        want = self.alone(requests)
        r = ranks(step_delay=.001)
        r.wait_barrier(1)
        r.barrier_send({'op': 'batch'})
        for i, (header, prompt) in enumerate(requests):
            r.fifo_send(header, prompt)
            if i > 5:
                time.sleep(.02)             # these come while the others are at it
        done = r.wait_done(want)
        self.assertEqual({rid: r.tokens(rid) for rid in want}, want)
        self.assertGreater(sum(d['accepted'] for d in done.values()), 10 if Toy.block else -1)
        for header, _ in requests:
            if header['sampling'].get('logprobs'):
                self.assertEqual(len(r.logprobs(header['id'])), done[header['id']]['n'])
        a, b = (x.driver for x in r.r)
        r.wait_barrier(2)
        self.assertEqual((a.steps, a.decisions), (b.steps, b.decisions))
        self.assertLess(a.decisions, a.steps/2, 'the ranks have asked each other at too many steps')
        self.assertEqual([len(x.model.slots) for x in r.r], [0, 0])
        r.shutdown(2)

    def test_no_seed(self):
        """Each rank draws for itself, so without a seed they need the same one."""
        r = ranks()
        r.wait_barrier(1)
        prompt = text(random.Random(2), 30)
        for i in range(3):
            r.barrier_send(request(f'x{i}', 40, temperature=1.5, ignore_eos=True), prompt)
            self.assertEqual(r.wait_done([f'x{i}'])[f'x{i}']['n'], 40)
            r.wait_barrier(2+i)
        self.assertEqual(len({tuple(r.tokens(f'x{i}')) for i in range(3)}), 3)
        r.shutdown(4)

    def test_tokens_do_not_wait(self):
        """Those of a step are written down before the next one is over, also if nobody comes or leaves."""
        steps, late, finish = [], [], Driver._finish

        def finished(driver, step):
            steps.append(step)
            late.extend(driver._told)
            finish(driver, step)
        with patch.object(Driver, '_finish', finished):
            r = ranks()
            r.wait_barrier(1)
            r.barrier_send(request('x', 40), text(random.Random(2), 30))
            self.assertEqual(len(r.tokens('x')) if r.wait_done(['x']) else 0, 40)
            r.shutdown(2)
        self.assertGreater(len(steps), 10)
        self.assertEqual(late, [])

    def test_parcel_wait(self):
        """A receipt carries clocks, not us. For each step count the longer wait of the cards here, not the sum."""
        end = StepEngine.end

        def receive(e):
            program = e.begun[0]
            with patch.object(program, 'post', [None, NS(clocks=([5400], [13500]))]):
                end(e)
        r = ranks()
        r.wait_barrier(1)
        with patch.object(StepEngine, 'end', receive):
            r.barrier_send(request('x', 40), text(random.Random(2), 30))
            done = r.wait_done(['x'])['x']
        r.shutdown(2)
        self.assertEqual(done['parcel_wait_us'], 10.)

    def test_a_chunk_says_what_comes_next(self):
        """No step reads the last token of a prompt whose last chunk has room for it. Greedy or drawn, alone or beside others, it is the same one."""
        prompts = {n: text(random.Random(n), n) for n in (64, 600, 1024, 1100, 3000)}
        steps, begin = [], StepEngine.begin

        def counted(e, sequences, chunks, *rest):
            steps.append(sum(map(len, chunks)))
            begin(e, sequences, chunks, *rest)
        found = []
        for tails in True, False:
            with patch.object(Toy, 'tails', tails):
                r = ranks()
                r.wait_barrier(1)
                with patch.object(StepEngine, 'begin', counted):
                    for i, (n, prompt) in enumerate(prompts.items()):
                        steps.clear()
                        r.barrier_send(request(f'g{n}', 1), prompt)
                        r.wait_done([f'g{n}'])
                        self.assertEqual(r.tokens(f'g{n}'), continued(prompt, 1))
                        self.assertEqual(sum(steps) > 0, not tails or n == 1100, (n, steps))       # 76 rows behind a chunk of 1,024: a chunk of 64, and 12
                        r.wait_barrier(2+i)
                    r.barrier_send({'op': 'batch'})
                    for i, prompt in enumerate(prompts.values()):
                        r.fifo_send(request(f's{i}', 5, temperature=1., seed=i, ignore_eos=True), prompt)
                        r.fifo_send(request(f'cold{i}', 5, temperature=0), prompt)         # through the sampler, but there is nothing to draw
                    r.wait_done([f'{kind}{i}' for i in range(len(prompts)) for kind in ('s', 'cold')])
                    for i, prompt in enumerate(prompts.values()):
                        self.assertEqual(tokens := r.tokens(f'cold{i}'), continued(prompt, len(tokens)))
                found.append([r.tokens(f's{i}') for i in range(len(prompts))])
                r.shutdown(2+len(prompts))
        self.assertEqual(*found)

    def test_a_question_beside_a_long_text(self):
        """A model without chunks reads all prompts in steps. The question gets rows of the next step, and the text goes on."""
        with patch.object(Toy, 'chunks', ()):
            r = ranks()
        prompts = {'long': text(random.Random(5), 1500), 'short': text(random.Random(6), 20)}
        r.wait_barrier(1)
        r.barrier_send({'op': 'batch'})
        r.fifo_send(request('long', 3), prompts['long'])
        self.assertTrue(wait_until(lambda: r.r[0].driver.steps > 5, 30))
        begun = r.r[0].driver.steps
        r.fifo_send(request('short', 1), prompts['short'])
        r.wait_done(['short'])
        self.assertLess(r.r[0].driver.steps-begun, 40, 'it has waited for the long text')
        self.assertEqual(r.tokens('long'), [])
        r.wait_done(['long'])
        for rid, prompt in prompts.items():
            self.assertEqual(r.tokens(rid), continued(prompt, len(r.tokens(rid))))
        r.wait_barrier(2)
        r.shutdown(2)

    def test_stop_and_newcomers(self):
        """Only one rank hears of them. Both end the request at the same step, and take the next one in at the same step."""
        r = ranks(max_batch=2, step_delay=.002)
        r.wait_barrier(1)
        r.barrier_send(request('long', 20000, temperature=1, seed=1, ignore_eos=True), text(random.Random(3), 50))
        self.assertTrue(wait_until(lambda: len(r.tokens('long')) > 20))
        late = [(request(f'l{i}', 12), text(random.Random(4+i), 40)) for i in range(3)]
        for header, prompt in late:                     # one place is free
            r.fifo_send(header, prompt)
        r.wait_done(['l0'])
        r.stop('long')
        done = r.wait_done(['long', 'l1', 'l2'])
        self.assertEqual(done['long']['finish'], 'cancelled')
        for header, prompt in late:
            tokens = r.tokens(header['id'])
            self.assertEqual(tokens, continued(prompt, len(tokens)))
        r.wait_barrier(2)
        self.assertEqual(*(x.driver.steps for x in r.r))
        r.shutdown(2)

    def test_who_comes_when_the_requests_have_been_taken(self):
        """decide() takes the requests out of the FIFO, and then looks into it once more, for stops. One that comes in between must not wait for the next one."""
        r = ranks(step_delay=.002)
        r.wait_barrier(1)
        control, prompt, late = r.r[1].control, text(random.Random(3), 50), [request('late', 5)]
        look = control.should_stop

        def should_stop(rid):
            if late:
                r.fifo_send(late.pop(), prompt)
            return look(rid)
        with patch.object(control, 'should_stop', should_stop):
            r.barrier_send(request('first', 20000, temperature=1, seed=1, ignore_eos=True), prompt)
            self.assertTrue(wait_until(lambda: r.done('late'), 20), 'nobody has seen the second one')
        self.assertEqual(r.tokens('late'), continued(prompt, 5))
        self.assertIsNone(r.done('first'))
        r.stop('first')
        r.wait_done(['first'])
        r.shutdown(2)

    def test_what_is_news(self):
        """Something in the FIFO, a request or a stop that has been taken out of it, also of somebody who is suspended. Not what waits for the READY barrier."""
        ends = os.pipe()
        control = BatchControl()
        control.fd = ends[0]
        os.set_blocking(control.fd, False)
        self.addCleanup(os.close, ends[1])
        self.addCleanup(control.close)
        d = Driver.__new__(Driver)
        d.control, d.reqs, d.swapped, d.backlog, d.max_batch, d.teardown = control, {}, [dict(rid='away')], [], 8, NS(stop_requested=False)
        header, prompt = request('late', 5), text(random.Random(3), 50)
        self.assertFalse(d._has_news())
        os.write(ends[1], request_record(encode_request(header, prompt)))
        self.assertTrue(d._has_news())
        control.should_stop('away')
        self.assertFalse(control.news())
        self.assertTrue(d._has_news())
        control.requests.clear()
        for line, news in (request_record(encode_request(dict(op='ping', id='p'))), False), (b'stop away\n', True):
            os.write(ends[1], line)
            control.should_stop('away')
            self.assertEqual(d._has_news(), news, line)

    def test_too_few_pages(self):
        """Somebody has to give up his pages, and reads his text again later."""
        requests = [(request(f'p{i}', 250, **params), text(random.Random(i), 3900)) for i, params in
                    enumerate(({}, dict(temperature=.8, seed=1, ignore_eos=True), dict(temperature=.9, seed=2, ignore_eos=True)))]
        want = self.alone(requests)
        r = ranks(max_batch=3, slots=3, pages=3)
        r.wait_barrier(1)
        r.barrier_send({'op': 'batch'})
        for header, prompt in requests:
            r.fifo_send(header, prompt)
        r.wait_done(want)
        self.assertEqual({rid: r.tokens(rid) for rid in want}, want)
        self.assertGreater(r.r[1].driver.preemptions, 0)
        self.assertEqual(*(x.driver.preemptions for x in r.r))
        r.shutdown(2)

    def test_a_rank_that_draws_something_else(self):
        """It never goes unnoticed, not even when its token is the last one of a request."""
        for n in 40, 1:
            with self.subTest(tokens=n):
                r, last = ranks(), False
                r.wait_barrier(1)
                driver = r.r[0].driver
                driver._request = lambda *a, driver=driver: self.other_seed(driver, *a)
                r.barrier_send(request('a', n, temperature=2., seed=5, ignore_eos=True), text(random.Random(1), 70))
                end = time.monotonic()+30
                while not all(x.error for x in r.r) and time.monotonic() < end:
                    if not last and r.at_barrier(2):    # nothing is left to compare it with, but the next request
                        r.barrier_send(request('b', 5), [1, 2, 3])
                        last = True
                    time.sleep(.01)
                self.assertEqual(last, n == 1)
                errors = [str(x.error) for x in r.r]
                self.assertEqual(errors, ['the ranks have not done the same']*2, json.dumps(r.events())[-2000:])
                self.assertLessEqual(len(r.tokens('a')), 40)

    @staticmethod
    def other_seed(driver, rid, prompt, count, mode, params, *rest):
        if rid == 'a':
            params.seed += 1
        return Driver._request(driver, rid, prompt, count, mode, params, *rest)


class Bare(Ranks):
    """The same without drafts: the next step begins before all else, even before the tokens of the last one are out. And the last token of a prompt
    has a step of its own."""
    test_no_seed = test_a_question_beside_a_long_text = test_a_chunk_says_what_comes_next = None

    def setUp(self):
        for name, value in ('block', 0), ('tails', False):
            self.enterContext(patch.object(Toy, name, value))
        tick, self.early = Driver.tick, 0

        def counted(driver):
            self.early += driver.begun is not None
            tick(driver)
        self.enterContext(patch.object(Driver, 'tick', counted))

    def test_together_as_alone(self):
        super().test_together_as_alone()
        self.assertGreater(self.early, 20)


class FromRam(Ranks):
    """A model whose experts live in the RAM of the hosts. What its rows cost the ranks learn from their clocks, which differ, and choose the same rows."""
    test_no_seed = test_a_question_beside_a_long_text = test_a_chunk_says_what_comes_next = test_a_rank_that_draws_something_else = None

    def setUp(self):
        self.enterContext(patch.object(Toy, 'homes', NS(copied=int), create=True))
        learn, self.seen = Driver._learn, []

        def learned(driver, step):
            learn(driver, step)
            self.seen.append((driver.rank, driver.dear, driver.model.clock))
        self.enterContext(patch.object(Driver, '_learn', learned))

    def test_eight(self):
        """Both ranks try both widths and learn from exactly the same times and tokens. No change to the answers."""
        class Rounds(Toy):
            block, rounds = 1, True
        r = ranks(max_batch=8, slots=8, pages=16, net=Rounds, step_delay=.002)
        r.wait_barrier(1)
        r.barrier_send({'op': 'batch'})
        prompts = {str(i): text(random.Random(i), 9) for i in (0, 1, 3, 4, 5, 6, 7, 9)}   # no early EOS
        for rid, prompt in prompts.items():
            r.fifo_send(request(rid, 44), prompt)
        r.wait_done(prompts)
        r.wait_barrier(2)
        a, b = [x.driver.comparisons[8, False].times for x in r.r]
        r.shutdown(2)
        self.assertEqual(a, b)
        self.assertTrue(all(len(steps) >= 4 for steps in a), a)
        for rid, prompt in prompts.items():
            self.assertEqual(r.tokens(rid), continued(prompt, 44))

    def test_together_as_alone(self):
        super().test_together_as_alone()
        a, b = ([x[1:] for x in self.seen if x[0] == rank] for rank in (0, 1))
        self.assertEqual([dear for dear, _ in a], [dear for dear, _ in b])
        self.assertGreater(len({dear for dear, _ in a}), 20)
        self.assertNotEqual([clock for _, clock in a], [clock for _, clock in b])


class Lent(Ranks):
    """Pages of the KV that nobody uses are lent, and have come back when somebody writes there: also when they are few, and one has to give up his."""
    test_no_seed = test_a_question_beside_a_long_text = test_a_chunk_says_what_comes_next = test_a_rank_that_draws_something_else = None
    test_stop_and_newcomers = test_who_comes_when_the_requests_have_been_taken = test_what_is_news = None

    def setUp(self):
        for what, name, value in (Toy, 'settle', Lender.settle), (Toy, 'lend', Lender.lend), (nn_engine, 'LENT', 1):       # one page after the other
            self.enterContext(patch.object(what, name, value))
        Lender.given = 0

    def tearDown(self):
        print(f'pages have come back {Lender.given} times', flush=True)
        self.assertGreater(Lender.given, 0)


class Session(unittest.TestCase):
    """Two ranks that look for requests all the time."""
    def ask(self, r, rid, prompt, n=12, wait=True, **params):
        """How many tokens of the prompt were there already."""
        r.fifo_send(request(rid, n, cache=True, **params), prompt)
        return self.done(r, rid, prompt) if wait else None

    def done(self, r, rid, prompt):
        done, tokens = r.wait_done([rid])[rid], r.tokens(rid)
        self.assertEqual(tokens, continued(prompt, len(tokens)), rid)
        return done['cached']

    def session(self, net, **options):
        r = ranks(net=net, **options)
        for x in r.r:
            x.driver.prefix_pool.limit = net.planes().rewind        # not that of the active model
        return r

    def close(self, r):
        """Both ranks have kept the same."""
        r.wait_barrier(1)
        a, b = (x.driver for x in r.r)
        self.assertEqual([list(x.radix_tree.snapshots) for x in (a, b)], [list(a.radix_tree.snapshots)]*2)
        self.assertEqual(a.paged_kv.slot_pages, b.paged_kv.slot_pages)
        r.shutdown(1)


class Pictures(Session):
    """Prompts with images. Their rows go in with chunks, whatever is cached."""
    def picture(self, *sides):
        """A new image: its number."""
        grid, base = Grid(*sides), FIRST+sum(p.grid.tokens for p in self.pictures.values())
        pixels = np.random.default_rng(base).integers(0, 256, (*grid.size, 3), np.uint8)
        rows = complete(Encoder(None, None).rows(grid, pixels))
        self.pictures[base] = NS(grid=grid, pixels=pixels, ids=grid.ids(base), tokens=dict(enumerate(map(Encoder.token, rows), base)), sent=False)
        return base

    def ask(self, r, rid, prompt, *bases, n=8, wait=True):
        header, some = request(rid, n, cache=True), {b: self.pictures[b] for b in bases}
        header['images'] = [[b, p.grid.rows, p.grid.columns, 0 if p.sent else p.pixels.nbytes] for b, p in some.items()]
        r.fifo_send(header, prompt, {b: p.pixels for b, p in some.items() if not p.sent})
        for p in some.values():
            p.sent = True
        return self.done(r, rid, prompt) if wait else None

    def done(self, r, rid, prompt):
        rows = {i: t for p in self.pictures.values() for i, t in p.tokens.items()}
        done, tokens = r.wait_done([rid])[rid], r.tokens(rid)
        self.assertEqual(tokens, continued([rows.get(t, t) for t in prompt], len(tokens)), rid)
        return done['cached']

    def test_pictures(self):
        for net in Toy, Linear:
            with self.subTest(net.__name__):
                self.pictures, rng = {}, random.Random(1)
                r = self.session(net, encoder=Encoder, step_delay=.0005)
                small, large, other = self.picture(5, 7), self.picture(39, 39), self.picture(9, 20)
                ids = {b: p.ids for b, p in self.pictures.items()}
                a = [*text(rng, 700), *ids[large], *text(rng, 20)]
                self.assertEqual(self.ask(r, 'a', a, large), 0)
                b = [*a[:-3], *text(rng, 40), *ids[small], *text(rng, 9)]           # the copy is in the image, or shortly behind it
                self.assertGreaterEqual(self.ask(r, 'b', b, large, small), (len(a)-8)//32*32)
                late = dict(c=([*ids[other], *text(rng, 1)], other), d=([*b[:-2], *ids[small], *text(rng, 1200)], large, small),
                            e=(text(rng, 300),), f=([*text(rng, 33), *ids[small], *text(rng, 2)], small))
                for rid, (prompt, *bases) in late.items():
                    self.ask(r, rid, prompt, *bases, n=30, wait=False)
                cached = {rid: self.done(r, rid, prompt) for rid, (prompt, *_) in late.items()}
                self.assertGreater(cached['d'], 700)
                self.close(r)

    def test_a_model_without_chunks(self):
        """It refuses a picture, says why, and answers the next question."""
        class Steps(Toy):
            chunks = ()
        self.pictures = {}
        r = self.session(Steps, encoder=Encoder)
        info = next(e['info'] for e in r.events() if e['ev'] == 'ready')
        self.assertEqual((info['image_tokens'], info['no_images']), (0, Engine.no_images))
        base = self.picture(5, 7)
        r.fifo_send(dict(request('x', 5), images=[[base, 5, 7, 0]]), [*self.pictures[base].ids, 5])
        ended = r.wait_done(['x'])['x']
        self.assertEqual((ended['ev'], ended['fatal'], ended['message']), ('error', False, f'this engine takes no images: {Engine.no_images}'))
        self.assertEqual(self.ask(r, 'y', [5, 6, 7]), 0)
        self.close(r)


class Broken(Session):
    """The logits of a sequence are no numbers any more. Its answer ends with an error, the others go on, and nobody goes on from what it has left."""
    def setUp(self):
        self.addCleanup(setattr, Spoilt, 'sick', True)

    def broken(self, r, rid, prompt, count, **params):
        """The tokens of an answer that is broken off. count: of all so far"""
        r.fifo_send(request(rid, 500, cache=True, **params), prompt)
        end = r.wait_done([rid])[rid]
        self.assertEqual((end['ev'], end['fatal'], end['broken']), ('error', False, count))
        self.assertIn('the logits are no numbers', end['message'])
        return r.tokens(rid)

    def test_one_of_several(self):
        # Of such logits the cards choose the word 0, and that alone is no mistake. Who draws his words sees at once what they are.
        for params, most in ({}, 2*QUIET), (dict(temperature=.9, seed=3), 0):
            for size in 40, 1000, 4500:                         # in steps, chunks, and with a page that others could use
                with self.subTest(params=params, size=size):
                    Spoilt.sick = True
                    r, rng = self.session(Spoilt, step_delay=.001), random.Random(size)
                    others = {'a': text(rng, 30), 'b': text(rng, 900)}
                    for rid, prompt in others.items():
                        self.ask(r, rid, prompt, 150, wait=False)
                    bad = [*text(rng, size), Spoilt.BAD, *text(rng, 20)]
                    tokens = self.broken(r, 'bad', bad, 1, **params)
                    self.assertFalse(any(tokens))
                    self.assertLessEqual(len(tokens), most)
                    for rid, prompt in others.items():
                        self.done(r, rid, prompt)
                    Spoilt.sick = False                         # and now nothing is wrong any more
                    self.assertEqual(self.ask(r, 'again', bad), 0)
                    self.close(r)

    def test_what_it_began_with(self):
        """An answer that is too short to look. The next turn finds what it has left, and that is no number either. Then all of it is gone."""
        for size in 1000, 4500:
            with self.subTest(size=size):
                Spoilt.sick = True
                r, rng = self.session(Spoilt, step_delay=.001), random.Random(size)
                first = [*text(rng, size-100), Spoilt.BAD, *text(rng, 100)]
                r.fifo_send(request('first', 5, cache=True), first)
                self.assertEqual((r.wait_done(['first'])['first']['ev'], r.tokens('first')), ('done', [0]*5))
                other = text(rng, 700)
                self.assertEqual(self.ask(r, 'other', other), 0)
                Spoilt.sick, second = False, first+[0]*5+text(rng, 50)
                self.assertGreater(len(self.broken(r, 'second', second, 1)), 0)
                self.assertGreater(r.events('second')[0]['cached'], 0)
                self.assertEqual(self.ask(r, 'again', second), 0)
                self.assertGreater(self.ask(r, 'more', other+text(rng, 9)), 0)          # that of others is still there
                self.close(r)

    def test_a_word_again_and_again(self):
        """The word 0 is one like others. After some of them one step has logits, and no other one."""
        begin, looked = StepEngine.begin, []

        def counted(e, sequences, chunks, predict, heats=None):
            looked.append(heats is not None)
            begin(e, sequences, chunks, predict, heats)
        with patch.object(nn_toy, 'following', lambda h, token, vocab: (0, 5)), patch.object(StepEngine, 'begin', counted):
            r = self.session(Toy)
            r.fifo_send(request('zeros', 200), text(random.Random(1), 50))
            self.assertEqual((r.wait_done(['zeros'])['zeros']['ev'], r.tokens('zeros')), ('done', [0]*200))
            self.close(r)
        self.assertEqual(sum(looked), 2)                        # one on each rank


class Someone:
    """A sequence that decodes, for Driver._worth()."""
    def __init__(self, rate, left=99, sampled=False):
        self.key, self.fed, self.limit, self.generated = NS(rate=rate, sampled=sampled), 50, left, []


class Drafts(unittest.TestCase):
    """Which of them get a row."""
    def setUp(self):
        e = engine(slots=8, pool=16*4096)
        self.driver = Driver(e, e.link, max_batch=8, dspark_multi=True, chunked_prefill=Chunks(e))
        # A step of 1, 4 and 16 rows takes 5, 6 and 8 ms, the drafts 1, however many there are
        take(e, lambda n, kind, *_: {1: 5, 4: 6, 16: 8}[n] if kind in ('ids', 'logits') else 1)
        e.drafts = lambda sequences, depth: (1, 'draft', 7)

    def worth(self, *lives, room=16, depth=5):
        return [*self.driver._worth(lives, (depth,), room)[1].values()]

    def test_one(self):
        """The more likely they are right, the more. At last the step with the next larger number of rows is worth its time."""
        self.assertEqual([self.worth(Someone(rate))[0] for rate in (.1, .2, .5, .9, 1)], [0, 0, 3, 5, 5])
        self.assertEqual(self.worth(Someone(.9, left=3)), [2])
        self.assertEqual(self.worth(Someone(.9), room=2), [1])

    def test_where_there_are_copies(self):
        """Behind some pages of a prompt, and near its end. Not where they would make two half chunks of a full one, unless somebody else has gone another way there."""
        driver, tree = self.driver, NS(known=lambda prompt: 0, copied=lambda tokens: False)
        driver.radix_tree = tree

        def pages(latest, chunks, known=0):
            tree.known = lambda prompt: known*4096
            with patch.multiple(driver.model, kept=NS(latest=latest), chunk_rows=chunks):
                req = driver._request('a', [1]*70000, 90, 'greedy', SamplingParams(temperature=0), frozenset(), Sequence(), ())
                *full, end = sorted(at/4096 for at in driver._marks(req))
            self.assertEqual(end*4096, 69984)
            return full
        self.assertEqual(pages(True, [512, 4096]), [1, 2, 3, 4, 6, 8, 12, 16])
        self.assertEqual(pages(True, [512, 8192]), [2, 4, 6, 8, 12, 16])
        self.assertEqual(pages(True, [512, 8192], known=5), [2, 4, 5, 6, 8, 12, 16])
        self.assertEqual(pages(False, [512, 8192]), [1, 2, 3, 4, 6, 8, 12, 16])

    def test_what_it_says(self):
        """/health has the times of the programs: whoever looks for the time of a slow server can tell them from what comes on top."""
        info = json.loads(json.dumps(self.driver.info()))
        self.assertEqual([info[name] for name in ('step_ms', 'draft_ms', 'chunk_ms')], [{'1': 5, '4': 6, '16': 8}, {'3': 1, '7': 1}, {'64': 2, '1024': 2}])

    def test_some(self):
        self.assertEqual(self.worth(Someone(.9), Someone(.3)), [5, 5])      # there is room for all in a step of 16
        self.assertEqual(self.worth(Someone(.9), Someone(.3), room=8), [5, 1])
        self.assertEqual(self.worth(*[Someone(.8)]*0), [])
        eight = [Someone(rate) for rate in (.95, .1, .1, .1, .1, .1, .1, .1)]
        self.assertEqual(self.worth(*eight, depth=1), [1]*8)                # these eight have a step of 16 in any case
        self.assertEqual(self.worth(*eight, depth=5), [5, 1, 1, 1, 0, 0, 0, 0])
        self.assertEqual(self.worth(*[Someone(1)]*9, room=8, depth=1), [0])     # more people than rows for them, while somebody else has a prompt read

    def test_how_many(self):
        """Where fewer proposals take less time: 1 ms for each here. And where every row of a step takes some."""
        class Rounds(Toy):
            block, rounds = 4, True
        e = engine(slots=8, pool=16*4096, net=Rounds)
        driver = Driver(e, e.link, max_batch=8, dspark_multi=True, chunked_prefill=Chunks(e))
        take(e, lambda n, kind, *depth: {1: 5, 4: 5.5, 16: 6}[n] if kind in ('ids', 'logits') else sum(depth) if kind == 'draft' else 9)
        _, depths = driver._drafting([])
        self.assertEqual(depths, ())
        asked = [driver._worth([Someone(rate)], (1, 2, 4), 16) for rate in (.1, .4, .6, .75, .95)]
        self.assertEqual([(depth, *rows.values()) for depth, rows in asked], [(0, 0), (1, 1), (2, 2), (2, 2), (4, 4)])
        e.step_ms['ids'] = [5+n for n in range(17)]
        self.assertEqual([driver._worth([Someone(rate)], (1, 2, 4), 16)[0] for rate in (.3, .4, .6, .75, .95)], [0, 1, 1, 2, 4])

    def test_dear_rows(self):
        """If every row costs something beside the programs, only drafts that are likely to be right are worth it. The driver finds out what it is, and not for a
        model whose steps always take the same time."""
        driver, eight = self.driver, [Someone(rate) for rate in (.95, .8, .6, .5, .4, .3, .2, .1)]
        self.assertFalse(driver.learns)
        self.assertEqual(sum(self.worth(*eight, depth=1)), 8)
        self.assertIsNone(driver._watch(0., eight, 8))
        driver.learns = True
        for _ in range(60):                                                 # the last step had 12 rows, and took 2 ms for each of them beside the 8 of its program
            driver.watched, driver.model.clocks = (12, 8.), (30., 32.)
            driver._learn(NS(watched=None))
        self.assertAlmostEqual(driver.dear, 2., 2)
        self.assertEqual(self.worth(*eight, depth=1), [1, 1]+[0]*6)         # 8 rows bring 8 tokens in 24 ms, 9 bring 8.95 in 27, 10 9.75 in 29, and 11 10.35 in 31
        self.assertEqual(driver._watch(1., eight, 9, (1, 'draft', 7))[1:], (9, 8+sum(driver.model.programs[1, 'draft', 7].ms)))
        driver.paused = NS()
        self.assertIsNone(driver._watch(1., eight, 9), 'a chunk is under way, too')

    def test_eight_times(self):
        """Two rows for each can be better than the recording said. The slower rank and the number actually accepted both count."""
        d = self.driver
        d.learns, d.model.net.rounds = True, True
        d.model.depths[8] = (1,)
        d.model.step_ms['ids'] = [31. if n <= 8 else 52. for n in range(17)]
        eight = [Someone(.52) for _ in range(8)]

        def try_step(draft, clocks, tokens):
            self.assertEqual(self.worth(*eight, depth=1), [draft]*8)
            d.observed, d.watched = (d._compare(eight), draft, tokens), (8+8*draft, (31., 53.)[draft])
            d.model.clocks = clocks
            d._learn(NS(watched=None))

        for _ in range(4):
            try_step(0, (33., 34.), 8)
        for _ in range(64):
            try_step(1, (43., 42.), 12)
        try_step(0, (20., 21.), 8)           # another look at the other one
        for _ in range(3):
            try_step(1, (32., 58.), 8)       # after three such steps 733 ms for 180 tokens is worse than 157 for 40
        try_step(0, (31., 32.), 8)
        self.assertIsNone(d._compare(eight[:4]))
        self.assertEqual(self.worth(*eight, room=8, depth=1), [0]*8)
        eight[0].limit = 1
        self.assertEqual(self.worth(*eight, depth=1)[0], 0)

    def test_it_learns(self):
        """A sequence whose drafts are wrong goes on without, and tries again some time."""
        ask = lambda: self.driver._request('a', [1]*20, 90, 'greedy', SamplingParams(temperature=0), frozenset(), Sequence(), ())     # noqa: E731
        req = ask()
        self.assertAlmostEqual(req.rate, .75)
        steps = []
        for _ in range(200):
            steps.append(self.worth(Someone(req.rate))[0])
            req.learn(0, steps[-1])
        self.assertLess(sum(map(bool, steps[:20])), 10)
        self.assertTrue(2 <= sum(map(bool, steps[20:])) <= 8, steps)
        for _ in range(100):
            req.learn(5, 5)
        self.assertGreater(req.rate, .95)
        self.driver.drafted = [90., 10.]
        self.assertAlmostEqual(ask().rate, .9)


BOOK = [100+i for i in range(61)]


def bookish(h, token, vocab):
    """Like nn_toy.following(): the word behind this one in BOOK, but now and then another one, which all that was read decides."""
    r = int(mix(u(h)))
    return (BOOK[(token-99) % len(BOOK)] if r % 23 else 1000+r % 5000), r


class Copied(unittest.TestCase):
    """Drafts from the text itself (Driver._copy)."""
    def setUp(self):
        self.enterContext(patch.object(nn_toy, 'following', bookish))

    def said(self, requests, copying):
        """Everybody's tokens, how many drafts were right, and the steps."""
        r = ranks(pages=24, step_delay=.001)
        for x in r.r:
            x.driver.copying = copying
        r.wait_barrier(1)
        r.barrier_send({'op': 'batch'})
        for header, prompt in requests:
            r.fifo_send(header, prompt)
        done = r.wait_done([header['id'] for header, _ in requests])
        out = {rid: r.tokens(rid) for rid in done}
        r.wait_barrier(2)
        steps = r.r[0].driver.steps
        self.assertEqual(steps, r.r[1].driver.steps)
        r.shutdown(2)
        return out, {rid: d['accepted'] for rid, d in done.items()}, steps

    def test_the_same_words(self):
        rng = random.Random(7)
        requests = [(request('greedy', 90), BOOK*3), (request('long', 200, temperature=0, ignore_eos=True), text(rng, 1100)+BOOK*2),
                    (request('drawn', 80, temperature=.9, seed=3), BOOK*2), (request('none', 40), text(rng, 80)),
                    (request('stops', 90), BOOK*2)]
        requests[4][0]['sampling']['stop_token_ids'] = [130]
        # Who has read little has nothing to copy from but what stands elsewhere, like a file without the numbers of its lines
        requests.append((request('file', 90)|dict(others=[BOOK*2, text(rng, 50)]), text(rng, 40)+BOOK[:12]))
        for some in (requests[:1], requests[5:], requests):
            want, none, plain = self.said(some, copying=False)
            got, right, steps = self.said(some, copying=True)
            self.assertEqual(got, want)
            self.assertLess(steps, plain)
            for rid in got.keys() & {'greedy', 'long', 'file'}:
                self.assertGreater(right[rid], none[rid], rid)

    def test_when(self):
        """Eight tokens have to be the same. A few drafts at first, a whole step after all were right, and after none was right the model has a turn,
        unless the same run is long."""
        e = engine(slots=8, pool=16*4096)
        driver = Driver(e, e.link, max_batch=8, dspark_multi=True, chunked_prefill=Chunks(e))

        def ask(prompt, stops=frozenset(), quoted=0, others=()):
            req = driver._request('a', prompt, 90, 'greedy', SamplingParams(temperature=0), stops, Sequence(), ())
            req.others = [t for one in others for t in (*one, Copies.BETWEEN)]
            req.live.seq.tokens.extend(prompt[:-1])
            req.quoted = quoted
            return driver._copy(req.live)
        after = lambda n: (BOOK*9)[3*len(BOOK):][:n]                        # noqa: E731
        self.assertEqual(ask(BOOK*3), after(7))
        self.assertEqual(ask(BOOK*3, quoted=1), after(15))                  # a step of this engine has 16 rows
        self.assertEqual(ask(BOOK*3, stops=frozenset({BOOK[3]})), BOOK[:3])
        self.assertEqual(ask(BOOK*3, quoted=-1), after(7))                  # 32 tokens are the same
        short = [*text(random.Random(1), 40), *BOOK[:12], 5, *BOOK[:8]]
        self.assertEqual(ask(short), [*BOOK[8:12], 5, *BOOK[:2]])
        self.assertEqual(ask(short, quoted=-1), [])
        self.assertEqual(ask(short[:-1]), [])                               # 7
        self.assertEqual(ask(BOOK[:9], others=[BOOK]), BOOK[9:16])
        driver.copying = False
        self.assertEqual(ask(BOOK*3), [])

    def test_beside_the_model(self):
        """For several the rows go to who is likely to be right, and the model is asked only for who does not copy."""
        e = engine(slots=8, pool=16*4096)
        driver = Driver(e, e.link, max_batch=8, dspark_multi=True, chunked_prefill=Chunks(e))
        take(e, lambda n, kind, *_: {1: 5, 4: 6, 16: 8}[n] if kind in ('ids', 'logits') else 1)
        asked = []
        e.drafts = lambda sequences, depth: asked.append(sequences) or (1, 'draft', 7)
        copier, other = Someone(.9), Someone(.9)
        copier.key.hit, copier.key.missed = 99., 1.
        copies = {copier: [7]*15}
        self.assertEqual(driver._worth([copier], (), 16, copies), (0, {copier: 15}))
        self.assertEqual(driver._worth([copier, other], (5,), 16, copies), (0, {copier: 14, other: 0}))
        self.assertEqual(driver._worth([copier, other], (5,), 16, {copier: [7]*7}), (5, {copier: 7, other: 5}))
        self.assertEqual({*asked}, {1})
        self.assertEqual(driver._worth([copier, other], (), 16, copies), (0, {copier: 14, other: 0}))


class Turns(unittest.TestCase):
    def test_what_the_next_turn_changes(self):
        """In the official formats its prompt has all tokens of this one, but for TURN at the end or fewer."""
        from tests.test_srv_formats import FORMATS, tokenizer
        call = [dict(id='call00001', type='function', function=dict(name='look', arguments='{"what": "France"}'))]
        tools = [dict(type='function', function=dict(name='look', description='Look something up.', parameters=dict(
            type='object', properties=dict(what=dict(type='string')), required=['what'])))]
        replies = (dict(content='Paris is the capital.'), dict(content='Paris.', reasoning_content='They ask.'), dict(content=''), dict(content='', tool_calls=call),
                   dict(content='I look.', tool_calls=call), dict(content='', reasoning_content='Look.', tool_calls=call))
        before = [dict(role='system', content='You help.'), dict(role='user', content='Question?'),
                  dict(role='assistant', content='Answer.', reasoning_content='Hm.')], []
        for name in FORMATS:
            with self.subTest(name):
                tok, most = tokenizer(name), 0
                for effort, choice, reply, chat in itertools.product((None, 'none', 'low', 'high', 'max'), (None, 'auto', 'required', dict(type='function', name='look')),
                                                                     replies, before):
                    chat = [*chat, dict(role='user', content='What is the capital of France?')]
                    after = dict(role='tool', tool_call_id='call00001', content='Paris') if 'tool_calls' in reply else dict(role='user', content='And of Spain?')
                    options = dict(tools=tools, **({} if effort is None else dict(reasoning_effort=effort)))
                    now, then = tok.render_chat(chat, tool_choice=choice, **options), tok.render_chat([*chat, dict(role='assistant', **reply), after], **options)
                    now, then = list(now.ids), list(then.ids)
                    most = max(most, len(now)-next((i for i, (a, b) in enumerate(zip(now, then)) if a != b), len(now)))
                self.assertLessEqual(most, TURN)


class Cached(Session):
    """What is still there of a text is not read again, and the answers stay the same: for a graph with rings and for one with a state."""
    def test_conversation(self):
        """Every turn begins with the last prompt, but for its last tokens: they, and the answer, are written in another way there."""
        for net in Toy, Linear, Stiff:
            with self.subTest(net.__name__):
                r, rng = self.session(net, step_delay=.001), random.Random(1)
                prompt, before = text(rng, 700), 0
                self.assertEqual(self.ask(r, 't0', prompt), 0)
                for turn, n in enumerate((40, 900, 3000, 200, 50, 1500), 1):
                    mark = (len(prompt)-TURN)//32*32
                    prompt = prompt[:-TURN]+text(rng, n)
                    self.assertGreaterEqual(self.ask(r, f't{turn}', prompt), mark)
                self.close(r)

    def test_where_a_prompt_ends(self):
        """Wherever that is in its last tile, the next turn finds a copy. If the state can go back to the beginning of that tile the last chunk reads the whole
        prompt, but for one token that stands alone there: then the copy is one tile before."""
        for net in Linear, Stiff:
            with self.subTest(net.__name__):
                r, rng = self.session(net, pages=24), random.Random(12)
                for size in 577, 578, 600, 607, 608, 609, 990, 1023, 1024:              # up to the rows of a chunk
                    prompt, mark = text(rng, size), (size-TURN)//32*32
                    r.fifo_send(request(f'a{size}', 3, cache=True), prompt)
                    chunks = r.wait_done([f'a{size}'])[f'a{size}']['read']['chunks']
                    self.assertEqual(r.tokens(f'a{size}'), continued(prompt, 3))
                    self.assertEqual(sum(chunks), mark if net is Stiff else size-(size % 32 == 1), size)
                    self.assertEqual(self.ask(r, f'b{size}', prompt[:-TURN]+text(rng, 50)), mark, size)
                self.close(r)

    def test_goes_on_behind_the_answer(self):
        """A tool has been asked, and its answer follows the tokens of the model as they are."""
        for net in Toy, Linear:
            with self.subTest(net.__name__):
                r, rng = self.session(net), random.Random(2)
                prompt = text(rng, 1000)
                for turn in range(4):
                    cached = self.ask(r, f't{turn}', prompt, 25)
                    self.assertEqual(cached, len(prompt)-31 if turn else 0)
                    prompt = prompt+r.tokens(f't{turn}')+text(rng, 30)
                    prompt = prompt[:-30]+prompt[-30:]
                self.close(r)

    def test_the_same_prompt_at_once(self):
        """It is read once. All of them start from the copy at its end."""
        for net in Toy, Linear:
            with self.subTest(net.__name__):
                r, prompt = self.session(net), text(random.Random(3), 6000)
                for i in range(4):
                    self.ask(r, f'x{i}', prompt, 20, wait=False)
                cached = [self.done(r, f'x{i}', prompt) for i in range(4)]
                self.assertEqual(cached, [0]+[(6000-TURN)//32*32]*3)
                self.assertLess(r.r[1].driver.chunks_read, 10)
                self.close(r)

    def test_the_same_beginning(self):
        """Every chat has the same 150 tokens in front. The third one leaves a copy behind them, and the others go on from there."""
        for net in Toy, Linear, Stiff:
            with self.subTest(net.__name__):
                r, rng = self.session(net), random.Random(8)
                common = text(rng, 150)
                cached = [self.ask(r, f'x{i}', common+text(rng, 20+i)) for i in range(6)]
                if net is not Toy:          # the slot of somebody who has finished can go back only there
                    self.assertEqual(cached, [0, 0, 0, 128, 128, 128])
                late = {f'y{i}': common+text(rng, 40) for i in range(4)}
                for rid, prompt in late.items():
                    self.ask(r, rid, prompt, wait=False)
                self.assertGreaterEqual(min(self.done(r, rid, prompt) for rid, prompt in late.items()), 128)
                self.close(r)

    def test_the_first_token_comes_first(self):
        """A copy of the slot takes some time, for the cards at least. Where the last chunk has read the whole prompt, its first token is on its way before."""
        for net, out in (Toy, True), (Linear, True), (Stiff, False):
            with self.subTest(net.__name__):
                r, seen = self.session(net), []
                driver = r.r[1].driver
                copy = driver.radix_stager.pack_tail
                driver.radix_stager.pack_tail = lambda *a: (seen.append(driver.model.begun is not None), copy(*a))[1]
                prompt = text(random.Random(1), 1000)
                self.ask(r, 'a', prompt)
                self.assertEqual(seen, [out])
                self.assertGreaterEqual(self.ask(r, 'b', prompt+[9]), 992)
                self.close(r)

    def test_a_copy_does_not_go_back(self):
        """The window of a ring that a copy brings ends where it was made. Its slot has nothing for a text that parts from it before that."""
        r, rng = self.session(Toy, slots=2, max_batch=2, step_delay=.002), random.Random(15)
        first = text(rng, 1000)
        r.fifo_send(request('long', 4000, cache=True, temperature=1., seed=1, ignore_eos=True), first)        # its slot is taken for a while
        self.assertTrue(wait_until(lambda: len(r.tokens('long')) > 20))
        self.assertEqual(self.ask(r, 'copy', first[:-TURN]+text(rng, 20), 4), 992)
        self.assertEqual(self.ask(r, 'before', first[:600]+text(rng, 20), 4), 0)
        r.stop('long')
        r.wait_done(['long'])
        self.close(r)

    def test_a_question_and_a_book(self):
        """The question comes while the book is read, and is answered long before its end."""
        for net in Toy, Linear:
            with self.subTest(net.__name__):
                r, rng = self.session(net, pages=24, step_delay=.002), random.Random(9)
                book, question, page = text(rng, 60000), text(rng, 700), text(rng, 3000)
                driver = r.r[0].driver
                self.ask(r, 'book', book, wait=False)
                self.assertTrue(wait_until(lambda: driver.chunks_read > 3, 30))
                self.ask(r, 'question', question, wait=False)
                self.ask(r, 'page', page, wait=False)
                self.done(r, 'question', question)
                self.done(r, 'page', page)
                self.assertEqual(r.tokens('book'), [])
                self.assertLess(driver.reqs['book'].live.fed, 30000)
                self.done(r, 'book', book)
                self.close(r)

    def test_a_prompt_of_one_token(self):
        """It has no drafts in its first step, and those of the next one were decided without it: there may be no program for so many people."""
        r, rng = self.session(Toy, pages=24, slots=8, max_batch=8, step_delay=.001), random.Random(17)
        others = {f'o{i}': text(rng, 30) for i in range(2)}
        for rid, prompt in others.items():
            self.ask(r, rid, prompt, n=150, wait=False, temperature=0, ignore_eos=True)
        self.assertTrue(wait_until(lambda: all(len(r.tokens(rid)) > 5 for rid in others)))
        for i in range(4):
            self.ask(r, f'one{i}', [500+i], n=4)
        for rid, prompt in others.items():
            self.done(r, rid, prompt)
        self.close(r)

    def test_who_reads_alone(self):
        """Behind each chunk but the last one the host waits for the cards, so that a question that comes meanwhile is next. Others have steps in between,
        which wait as well."""
        waited, rest = [], Chunks.rest
        with patch.object(Chunks, 'rest', lambda feeder: (waited.append(feeder.engine.cards.rank), rest(feeder))):
            r, rng = self.session(Toy, pages=24, step_delay=.001), random.Random(16)
            self.ask(r, 'alone', text(rng, 5000))
            self.assertEqual(sorted(waited), [0]*4+[1]*4)
            r.fifo_send(request('other', 4000, temperature=1., seed=1, ignore_eos=True), text(rng, 20))
            self.assertTrue(wait_until(lambda: len(r.tokens('other')) > 5))
            waited.clear()
            self.ask(r, 'beside', text(rng, 5000))
            self.assertEqual(waited, [])
            r.stop('other')
            r.wait_done(['other'])
            self.close(r)

    def test_prompts_that_part(self):
        """They have the first pages in common, and then a part of a page. The copies are where the second one has left the first one's way."""
        for net in Toy, Linear:
            with self.subTest(net.__name__):
                r, rng = self.session(net, pages=24, slots=3, max_batch=3), random.Random(4)
                common = text(rng, 5*4096+300)
                prompts = [common+text(rng, n) for n in (3000, 500, 9000)]
                cached = [self.ask(r, f'x{i}', p) for i, p in enumerate(prompts)]
                # Behind 4 pages there was a copy. The second prompt has made one behind 5. A ring goes on in its slot.
                self.assertEqual(cached, [0, 4*4096, len(common) if net is Toy else 5*4096])
                self.close(r)

    def test_any_texts(self):
        """Many requests whose texts have grown out of each other, with too few slots, pages and copies for all of them. Some are stopped."""
        seen = {}
        for net, seed, pages, offload in (Toy, 1, 4, 0), (Linear, 2, 4, 0), (Linear, 3, 6, 1), (Toy, 4, 5, .001), (Stiff, 5, 4, .001), (Lender, 6, 12, .001):
            with self.subTest(net.__name__, pages=pages, offload=offload):
                rng = random.Random(seed)
                options = dict(radix_snapshot_gb=.0005, kv_offload_gb=offload, kv_offload_min_tokens=64)
                r = self.session(net, pages=pages, slots=4, max_batch=3, options=options, step_delay=.0005)
                texts, cached, open_ = [text(rng, 5000)], [], {}
                for i in range(40):
                    base = rng.choice(texts)
                    prompt = base[:rng.choice((len(base), len(base)-5, rng.randint(1, len(base))))]+text(rng, rng.choice((1, 30, 700, 2500)))
                    prompt = prompt[-9000:]
                    self.ask(r, f'r{i}', prompt, rng.choice((1, 20, 60)), wait=False)
                    open_[f'r{i}'] = prompt
                    if rng.random() < .1:
                        r.stop(f'r{i}')
                    while len(open_) > rng.randint(0, 5):
                        rid = next(iter(open_))
                        prompt = open_.pop(rid)
                        cached.append(self.done(r, rid, prompt) > 0)
                        texts.append(prompt+r.tokens(rid))
                for rid, prompt in open_.items():
                    self.done(r, rid, prompt)
                self.assertGreater(sum(cached), 10)
                stats = r.r[1].driver.info()
                stats.update(stats.pop('kv_offload', {}))
                seen = {what: seen.get(what, 0)+n for what, n in stats.items() if type(n) is int}
                self.close(r)
        for what in 'radix_hits', 'radix_dedups', 'radix_evictions', 'preemptions', 'recomputes', 'restores', 'evictions':
            self.assertGreater(seen[what], 0, what)


if __name__ == '__main__':
    unittest.main()
