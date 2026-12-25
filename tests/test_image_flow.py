"""Requests with images, from the bytes of the frontend to the tokens, on two ranks with the toy engine (toy_slots.py).

What a request gets must be what its rows give one after the other in an engine of their own (reference()), however its
prompt was cut into chunks, whatever was cached, and whoever else was there. The toy raises if a step gets a row of an
image, or a chunk one that the encoder has not computed."""
from functools import lru_cache
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.engine import complete
from rapidtt.images import FIRST, Grid
from rapidtt.spec import MODEL
from rapidtt.v41.toy import ToyState
from rapidtt.v41.toy_slots import ToyEncoder, row_inputs
from rapidtt.batch_sched import start_of
from rapidtt.v41.prefill import N, PANEL
from rapidtt.worker_proto import encode_request
from tests.srv_batch_ranks import BatchRanks, copy_boundary
from tests.srv_harness import toy_ranks, wait_until

SMALL, LARGE = Grid(5, 7), Grid(39, 39)         # 10 and 184 positions; the pixels of the second fill more than one frame


class Picture:
    def __init__(self, number, grid=SMALL):
        self.grid, self.base = grid, FIRST+1000*number
        self.ids = list(range(self.base, self.base+grid.tokens))
        self.pixels = np.random.default_rng(number).integers(0, 256, (*grid.size, 3), np.uint8)


def talk(*parts, seed=7):
    """A prompt: pictures, lists of tokens, and numbers for so many tokens of text."""
    rng, ids = np.random.default_rng(seed), []
    for part in parts:
        ids += (part.ids if isinstance(part, Picture) else part if isinstance(part, list) else
                rng.integers(100, 120000, part).tolist())
    return ids


def reference(prompt, count, *pictures):
    return _reference(tuple(prompt), count, tuple(pictures))


@lru_cache(None)
def _reference(prompt, count, pictures):
    rows = {p.base: complete(ToyEncoder().rows(p.grid, p.pixels)) for p in pictures}
    first, last = (ToyState(rank, eos=False) for rank in (0, 1))
    ids, done = list(prompt), 0
    while len(ids) < len(prompt)+count:
        for i in range(done, len(ids)):
            h = last.row(i, None, None, first.row(i, *row_inputs(ids, i, rows), 0))
        done = len(ids)
        ids.append(int(last.logits(h, ids[-1]).argmax()))
    return ids[len(prompt):]


class Frontend:
    """Sends what the server sends: the pixels of an image once, unless it has been dropped."""
    def __init__(self, case, **toy):
        case.enterContext(patch('rapidtt.v41.kv_copies.copy_boundary_on_device', copy_boundary))
        self.ranks = BatchRanks(eos=False, **{'pool_tokens': 1 << 17, **toy})
        self.sent, self.ready = set(), 1
        self.logs = [self.watch(r) for r in self.ranks.r]
        case.addCleanup(self.close)

    @staticmethod
    def watch(rank):
        """What a rank does, in order: ('image', base), ('chunk', slot, first row, rows) and before each of its pieces ('piece',),
        ('news',) where it stops for a request that came in, or ('step', the slot of each row)."""
        log, encoder = [], rank.model.images.encoder
        encode, chunk, run, add = encoder.rows, rank.prefill.run_chunk, rank.model.run, rank.model.images.add
        bases = {}

        def keep(base, grid, pixels):
            bases[id(pixels)] = base
            add(base, grid, pixels)

        def rows(grid, pixels):
            log.append(('image', bases[id(pixels)]))
            return encode(grid, pixels)

        def run_chunk(prompt, first, fill=None, *, slot=0, **kw):
            log.append(('chunk', slot, first, fill or N))
            for ms in chunk(prompt, first, fill, slot=slot, **kw):
                yield ms
                log.append(('piece',) if ms else ('news',))

        def step(sequences, chunks, *args, **kw):
            log.append(('step', *(rank.model.slots[s] for s, c in zip(sequences, chunks) for _ in c)))
            return run(sequences, chunks, *args, **kw)
        encoder.rows, rank.prefill.run_chunk, rank.model.run, rank.model.images.add = rows, run_chunk, step, keep
        return log

    def request(self, name, prompt, count, *pictures, drop=(), sampling=None):
        """The bytes of a request. pictures: those of the prompt."""
        self.sent -= {p.base for p in drop}
        new = {p.base: p.pixels for p in pictures if p.base not in self.sent}
        self.sent |= new.keys()
        header = {'op': 'generate', 'id': name, 'max_tokens': count, 'mode': 'sample' if sampling else 'greedy',
                  'sampling': sampling or {'temperature': 0}}
        if pictures:
            header['images'] = [[p.base, p.grid.rows, p.grid.columns, p.pixels.nbytes*(p.base in new)] for p in pictures]
        if drop:
            header['drop'] = [p.base for p in drop]
        return header, prompt, new

    def start(self, first, *others):
        """All at once: the first wakes the ranks, the others find them busy."""
        self.ranks.wait_barrier(self.ready)
        self.ready += 1
        for log in self.logs:
            log.clear()
        self.ranks.barrier_send(*first)
        for request in others:
            self.ranks.fifo_send(*request)

    def ask(self, *requests):
        """{name: the event that ended it}"""
        self.start(*requests)
        ended = self.ranks.wait_done([header['id'] for header, *_ in requests])
        self.ranks.wait_barrier(self.ready)
        return ended

    def tokens(self, name):
        return self.ranks.tokens(name)

    def log(self, *kinds):
        a, b = self.logs
        assert a == b, 'the ranks did not do the same'
        return [e for e in a if e[0] in kinds]

    def close(self):
        self.ranks.shutdown(self.ready)


class FlowTest(unittest.TestCase):
    def check(self, front, name, prompt, count, *pictures):
        self.assertEqual(front.tokens(name), reference(prompt, count, *pictures), name)

    def test_images_in_short_prompts(self):
        """Too short for a chunk without them. Each is computed once, before its chunk, and at the end of a prompt is text."""
        front = Frontend(self)
        a, b, c = Picture(1), Picture(2), Picture(3, LARGE)
        for i, (parts, images) in enumerate((([1, a, 1], [a]), ([9, b, 3, a, 40], [b]), ([2, a, b, 1], []),    # the ranks have them
                                             ([30, c, 5], [c]), ([1, c, 1, c, 2], []))):
            prompt, pictures = talk(*parts, seed=i), {p for p in parts if isinstance(p, Picture)}
            done = front.ask(front.request(f'r{i}', prompt, 12, *pictures))[f'r{i}']
            self.assertEqual((done['ev'], done['finish'], done['cached']), ('done', 'length', 0))
            self.check(front, f'r{i}', prompt, 12, *pictures)
            log = front.log('image', 'chunk', 'step')
            self.assertEqual(log[:len(images)+1], [*(('image', p.base) for p in images), ('chunk', log[len(images)][1], 0, len(prompt)-1)])
            self.assertEqual({e[0] for e in log[len(images)+1:]}, {'step'})

    def test_an_image_across_the_border_of_two_chunks(self):
        front = Frontend(self)
        a, b, c = Picture(1), Picture(2, LARGE), Picture(3)
        prompt = talk(100, a, N-110-90, b, 300, c, 2)
        self.assertTrue(prompt[N-1] >= FIRST and prompt[N] == prompt[N-1]+1)
        front.ask(front.request('long', prompt, 10, a, b, c))
        self.check(front, 'long', prompt, 10, a, b, c)
        slot = front.log('chunk')[0][1]
        self.assertEqual(front.log('image', 'chunk'), [*(('image', p.base) for p in (a, b, c)), ('chunk', slot, 0, N),
                                                       ('chunk', slot, N, len(prompt)-1-N)])

    def test_the_next_turns_of_a_conversation(self):
        """They go on behind what is cached. An image right behind it needs a chunk, which starts at the multiple of 32 before."""
        front = Frontend(self)
        a, b = Picture(1), Picture(2)
        for i, length in enumerate((40, 45, 54, 63, 64, 65)):
            with self.subTest(length=length):
                prompt = talk(20, a, length-30, seed=i)
                front.ask(front.request(f'a{i}', prompt, 9, a))
                turn = [*prompt, *front.tokens(f'a{i}')]
                cached = len(turn)-1                            # the last token was not fed
                following = [*turn, *talk(2, b, 30, seed=9)]
                done = front.ask(front.request(f'b{i}', following, 9, a, b))[f'b{i}']
                near = cached % PANEL > PANEL-4                 # the image starts 3 positions behind the cached ones
                start = cached if near else cached-cached % PANEL
                self.assertEqual((done['cached'], done['reason']), (start, 'slot_extend' if start == cached else 'slot_rewind'))
                self.check(front, f'b{i}', following, 9, a, b)
                self.assertEqual(front.log('image'), [('image', b.base)]*(not i))
                (_, _, first, rows), = front.log('chunk')
                self.assertEqual((first, first+rows), (-(-start//PANEL)*PANEL, len(following)-1))
                again = [*following, *front.tokens(f'b{i}'), 5, 6, 7]     # only text is new: no chunk
                self.assertEqual(front.ask(front.request(f'c{i}', again, 9, a, b))[f'c{i}']['cached'], len(following)+8)
                self.check(front, f'c{i}', again, 9, a, b)
                self.assertEqual(front.log('image', 'chunk'), [])

    def test_too_much_was_written_to_go_back(self):
        """The windows hold 32 rows more than a step reads. If the chunk would start further back, the prompt starts again."""
        front = Frontend(self)
        a, b = Picture(1), Picture(2)
        prompt = talk(20, a, 60)
        for kept, start in (101, 96), (93, 0):
            name = f'turn-{kept}'
            front.ask(front.request(name, prompt, 30, a))       # it writes 119 rows
            following = [*prompt, *front.tokens(name)][:kept]+talk(1, b, 9)
            text = [*following[:kept], *talk(20)]
            for driver in (r.driver for r in front.ranks.r):    # for more text all of them would be of use
                self.assertEqual(driver._match_idle(text, range(8), None)[1], kept-kept % 2)
            next = f'image-{kept}'
            self.assertEqual(front.ask(front.request(next, following, 9, a, b))[next]['cached'], start)
            self.check(front, next, following, 9, a, b)

    def test_two_requests_with_the_same_image(self):
        front = Frontend(self)
        a, b = Picture(1), Picture(2)
        one, two = talk(3, a, 50), talk(8, b, a, 20)
        sampling = {'temperature': 0.7, 'seed': 3, 'repetition_penalty': 1.2}
        front.ask(front.request('one', one, 15, a), front.request('two', two, 15, b, a), front.request('three', one, 15, a, sampling=sampling))
        self.check(front, 'one', one, 15, a)
        self.check(front, 'two', two, 15, a, b)
        self.assertEqual(sorted(front.log('image')), [('image', a.base), ('image', b.base)])
        alone = Frontend(self)
        alone.ask(alone.request('three', one, 15, a, sampling=sampling))
        self.assertEqual(front.tokens('three'), alone.tokens('three'))

    def test_shared_pages(self):
        """Two questions about one long document with an image: at the same time, then when only the snapshot is left, then
        out of host memory."""
        front = Frontend(self, offload=1 << 30)
        a, b = Picture(1), Picture(2)
        document = talk(N-4, a, 300)                            # the image lies across the border of two pages
        ask = lambda name, seed: (name, [*document, *talk(3, b, 5, seed=seed)], 6)
        (x, first, n), (y, second, _), (z, third, _) = (ask(name, i) for i, name in enumerate('xyz'))
        ended = front.ask(front.request(x, first, n, a, b), front.request(y, second, n, a, b))
        self.assertEqual((ended['y']['cached'], ended['y']['reason']), (N, 'radix_dedup'))
        self.assertEqual(sum(e[2] == 0 for e in front.log('chunk')), 1)
        for name, prompt in (x, first), (y, second):
            self.check(front, name, prompt, n, a, b)
        for driver in (r.driver for r in front.ranks.r):        # as after many other requests
            driver.prefix_pool.clear()
        ended = front.ask(front.request(z, third, n, a, b))
        self.assertEqual((ended['z']['cached'], ended['z']['reason']), (N, 'radix_extend'))
        self.check(front, z, third, n, a, b)
        for driver in (r.driver for r in front.ranks.r):
            driver.prefix_pool.clear()
            driver.radix_tree.clear(driver.paged_kv)
        again = [*third, *front.tokens(z), *talk(1, a, 9)]
        kept = len(third)+n-1
        ended = front.ask(front.request('w', again, n, a, b))
        self.assertEqual(ended['w']['cached'], start_of(kept, [(kept+2, kept+12)]))
        self.assertIn(ended['w']['reason'], ('offload_extend', 'offload_rewind'))
        self.check(front, 'w', again, n, a, b)
        self.assertEqual(front.log('image'), [])                # the engine kept its rows

    def test_a_suspended_request_goes_on(self):
        """The pool has room for one of them. The other one waits in host memory, or is computed again."""
        for offload in 0, 1 << 30:
            with self.subTest(offload=offload):
                front = Frontend(self, pool_tokens=2*N, offload=offload)
                a, b = Picture(1), Picture(2)
                one, two = talk(N-40, a, 10), talk(5, b, 20)
                front.ask(front.request('one', one, 40, a), front.request('two', two, 40, b))
                self.assertGreater(front.ranks.r[1].driver.preemptions, 0)
                self.check(front, 'one', one, 40, a)
                self.check(front, 'two', two, 40, b)


class WorkerTest(unittest.TestCase):
    def test_two_processes(self):
        """rapidtt.serve_worker --toy with pages and the chunked prefill: the ranks that a test of the server starts."""
        ranks = toy_ranks('--toy-no-eos', '--batch', '2', '--kv-pool', '128k', '--chunked-prefill', delay=0.001)
        got = []
        ranks.on_event = lambda rank, event: got.append(event)
        a = Picture(1, LARGE)
        requests = [(f'r{i}', talk(4, a, 20+i), {} if i else {a.base: a.pixels}) for i in range(2)]
        ranks.start()
        try:
            for name, prompt, pixels in requests:
                self.assertTrue(ranks.wait_barrier(120))
                size = a.pixels.nbytes if pixels else 0
                ranks.send(encode_request({'op': 'generate', 'id': name, 'max_tokens': 7, 'mode': 'greedy',
                                           'images': [[a.base, a.grid.rows, a.grid.columns, size]]}, prompt, pixels))
                self.assertTrue(wait_until(lambda: any(e['ev'] in ('done', 'error') and e['id'] == name for e in got), 60))
                self.assertEqual([t for e in got if e['ev'] == 'tok' and e['id'] == name for t in e['ids']], reference(prompt, 7, a))
        finally:
            self.assertEqual(ranks.close(timeout=60), [0, 0])
        self.assertEqual({e['info']['image_tokens'] for e in got if e['ev'] == 'ready'}, {MODEL.vision.tokens})


class RequestTest(unittest.TestCase):
    def refuse(self, front, request, reason):
        ended, = front.ask(request).values()
        self.assertEqual((ended['ev'], ended['fatal']), ('error', False))
        self.assertRegex(ended['message'], reason)

    def test_what_the_engine_cannot_feed_is_refused(self):
        front = Frontend(self)
        a, b = Picture(1), Picture(2, LARGE)
        self.refuse(front, front.request('end', talk(4, a), 5, a), 'must end with text')
        self.refuse(front, front.request('part', [*talk(4), *a.ids[:-1], 5], 5, a), 'a part of an image is at position 4')
        self.refuse(front, front.request('middle', [*talk(4), *a.ids[2:], 5], 5, a), 'a part of an image is at position 4')
        front.sent.add(b.base)                                  # the frontend is wrong about it
        self.refuse(front, front.request('gone', talk(4, b, 5), 5, b), f'pixels of image {b.base} did not come')
        prompt = talk(4, a, 5)                                  # those of a came with a request that was refused
        front.ask(front.request('good', prompt, 5, a))
        self.assertEqual(front.tokens('good'), reference(prompt, 5, a))

    def test_dropped_images(self):
        """Before those of the same request are added, whatever becomes of it. The KV stays, and the pixels can come again."""
        front = Frontend(self)
        a, b = Picture(1), Picture(2)
        held = lambda: [(set(r.driver.images), {*r.model.images.ready, *r.model.images.waiting}) for r in front.ranks.r]
        prompt = talk(40, a, 5)
        front.ask(front.request('one', prompt, 5, a))
        self.assertEqual(held(), [({a.base}, {a.base})]*2)
        self.refuse(front, front.request('long', talk(4, b, 5), 1 << 20, b, drop=[a]), 'exceeds')
        self.assertEqual(held(), [({b.base}, {b.base})]*2)
        front.start(front.request('two', talk(20), 40))
        front.ranks.fifo_send(*front.request('stopped', talk(4, a, 5), 5, a, drop=[b]))
        front.ranks.stop('stopped')
        self.assertEqual(front.ranks.wait_done(['two', 'stopped'])['stopped']['finish'], 'cancelled')
        front.ranks.wait_barrier(front.ready)
        self.assertEqual(held(), [({a.base}, {a.base})]*2)
        following = [*prompt, *front.tokens('one'), 7]
        done = front.ask(front.request('three', following, 5, a, drop=[a]))['three']
        self.assertEqual((done['cached'], front.log('image')), (len(prompt)+4, []))
        self.assertEqual(front.tokens('three'), reference(following, 5, a))

    def test_an_engine_without_the_chunked_prefill(self):
        ranks = BatchRanks(eos=False)
        a = Picture(1)
        ready = next(e for e in ranks.events() if e['ev'] == 'ready')
        self.assertEqual(ready['info']['image_tokens'], 0)
        ranks.wait_barrier(1)
        header = {'op': 'generate', 'id': 'x', 'max_tokens': 5, 'mode': 'greedy',
                  'images': [[a.base, a.grid.rows, a.grid.columns, a.pixels.nbytes]]}
        ranks.barrier_send(header, talk(4, a, 5), {a.base: a.pixels})
        ended = ranks.wait_done(['x'])['x']
        self.assertEqual((ended['ev'], ended['fatal']), ('error', False))
        self.assertRegex(ended['message'], 'takes no images: they are read in chunks, and it runs without')
        ranks.shutdown(2)


if __name__ == '__main__':
    unittest.main()
