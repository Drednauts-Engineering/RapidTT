"""Others generate while a prompt is read: the batch driver cuts chunks and images in pieces and gives them a step in between.
On two ranks with the toy engine (toy_slots.py), whose slots are half written between two pieces as the real ones are."""
import random
import time
import unittest

from rapidtt import batch_driver, vision
from rapidtt.batch_driver import PIECE_MS
from rapidtt.v41 import chunk_run
from rapidtt.v41.prefill import N
from rapidtt.v41.toy_slots import ToyPrefill
from tests.test_image_flow import SMALL, Frontend, Picture, reference, talk

PIECES = N//ToyPrefill.PIECE


class PiecesTest(unittest.TestCase):
    def check(self, front, name, prompt, count, *pictures):
        self.assertEqual(front.tokens(name), reference(prompt, count, *pictures), name)

    def wait(self, front, there):
        end = time.monotonic()+60
        while not there():
            front.ranks.check()
            self.assertLess(time.monotonic(), end)
            time.sleep(.0005)

    def begun(self, front, name, tokens=3):
        """Wait until a request generates."""
        self.wait(front, lambda: len(front.tokens(name)) >= tokens)

    def reading(self, front, first=0, pieces=2):
        """Wait until a chunk that starts at this row is some pieces on its way."""
        def there():
            log = [*front.logs[1]]
            at = next((i for i, e in enumerate(log) if e[0] == 'chunk' and e[2] == first), None)
            return at is not None and [e[0] for e in log[at:]].count('piece') > pieces
        self.wait(front, there)

    def end(self, front, *names):
        done = front.ranks.wait_done(names, timeout=120)
        front.ranks.wait_barrier(front.ready)
        for rank in front.ranks.r:
            self.assertIsNone(rank.driver._reading)
            self.assertFalse(rank.prefill.reading)
            self.assertEqual(len(rank.model.slots), 0)
        return done

    def test_a_step_after_every_piece(self):
        """What a piece takes, with the next one, is more than PIECE_MS. Then the others have a step first."""
        front = Frontend(self)
        a, text, prompt = Picture(1), talk(30), talk(50, N+700, seed=8)
        prompt[20:20] = a.ids
        front.start(front.request('text', text, 60))
        self.begun(front, 'text')
        front.ranks.fifo_send(*front.request('long', prompt, 8, a))
        self.end(front, 'text', 'long')
        self.check(front, 'text', text, 60)
        self.check(front, 'long', prompt, 8, a)
        log = [e[0] for e in front.log('image', 'chunk', 'piece', 'step')]
        want = ['image', 'step', 'chunk', 'step', *['piece', 'step']*PIECES, 'chunk', *['piece', 'step']*2]
        self.assertEqual(log[log.index('image'):][:len(want)], want)

    def test_pieces_go_together_as_long_as_they_are_short(self):
        """After one that is longer than PIECE_MS alone there are two steps."""
        for ms, together, steps in (PIECE_MS/4, 4, 1), (PIECE_MS/2, 2, 1), (PIECE_MS/2+1, 1, 1), (PIECE_MS+1, 1, 2):
            with self.subTest(ms=ms):
                front = Frontend(self)
                for rank in front.ranks.r:
                    rank.prefill.MS = ms
                text, prompt = talk(30), talk(N+1, seed=8)
                front.start(front.request('text', text, 40))
                self.begun(front, 'text')
                front.ranks.fifo_send(*front.request('long', prompt, 4))
                self.end(front, 'text', 'long')
                self.check(front, 'text', text, 40)
                self.check(front, 'long', prompt, 4)
                log = [e[0] for e in front.log('chunk', 'piece', 'step')]
                want = ['chunk']+(['piece']*together+['step']*steps)*(PIECES//together)
                self.assertEqual(log[log.index('chunk'):][:len(want)], want)

    def test_nobody_else(self):
        """Nothing comes between the pieces, and nothing between the chunks."""
        front = Frontend(self)
        prompt = talk(N+600)
        front.ask(front.request('long', prompt, 5))
        self.check(front, 'long', prompt, 5)
        want = ['chunk', *['piece']*PIECES, 'chunk', 'piece', 'piece', 'step']
        self.assertEqual([e[0] for e in front.log('chunk', 'piece', 'news', 'step')][:len(want)], want)

    def test_who_comes_meanwhile(self):
        """The prompt was read alone. A short question does not wait for the end of the chunk, nor for that of the prompt."""
        front = Frontend(self)
        prompt, question = talk(N+1000, seed=1), talk(20, seed=2)
        front.start(front.request('long', prompt, 5))
        self.reading(front)
        front.ranks.fifo_send(*front.request('short', question, 8))
        self.end(front, 'long', 'short')
        self.check(front, 'long', prompt, 5)
        self.check(front, 'short', question, 8)
        log = [e[0] for e in front.log('chunk', 'news', 'piece', 'step')]
        news = log.index('news')
        self.assertLess(news, 1+PIECES)
        # It comes with the next decision of the ranks. From then on a step follows every piece.
        self.assertEqual(log[news+1:news+4], ['piece', 'step', 'piece'])

    def test_a_prompt_that_nobody_wants_any_more(self):
        """It is left in the middle of a chunk, of an image, or before the second chunk. What comes next starts anew."""
        a = Picture(1)
        for name, prompt, there in (
                ('chunk', talk(N+500, seed=3), lambda f: self.reading(f)),
                ('second', talk(N+900, seed=4), lambda f: self.reading(f, N, 0)),
                ('image', talk(9, a, 300, seed=5), lambda f: self.wait(f, lambda: ('image', a.base) in f.logs[1]))):
            with self.subTest(name):
                front = Frontend(self, step_delay=.002)
                text = talk(30)
                front.start(front.request('text', text, 90))
                self.begun(front, 'text')
                front.ranks.fifo_send(*front.request('gone', prompt, 5, *[a]*(name == 'image')))
                there(front)
                front.ranks.stop('gone')
                front.ranks.fifo_send(*front.request('again', prompt, 5, *[a]*(name == 'image')))
                done = self.end(front, 'text', 'gone', 'again')
                self.assertEqual((done['gone']['finish'], done['gone']['n']), ('cancelled', 0))
                self.check(front, 'text', text, 90)
                self.check(front, 'again', prompt, 5, *[a]*(name == 'image'))

    def test_a_slot_that_is_being_written_is_no_source(self):
        """The windows of a slot are those of position 4,096 until a chunk goes on there. A request with the same first page then
        takes them from the snapshot instead."""
        front = Frontend(self)
        page = talk(N, seed=6)
        one, two = [*page, 5, 6, 7], [*page, *talk(9, seed=7)]
        front.ask(front.request('one', one, 6))
        more = [*one, *front.tokens('one'), *talk(3000, seed=8)]
        front.start(front.request('more', more, 5))
        self.reading(front, N+32)
        front.ranks.fifo_send(*front.request('two', two, 6))
        done = self.end(front, 'more', 'two')
        self.assertEqual((done['more']['cached'], done['two']['cached'], done['two']['reason']), (N+8, N, 'radix_extend'))
        self.check(front, 'more', more, 5)
        self.check(front, 'two', two, 6)

    def test_others_run_out_of_pages(self):
        """The one whose prompt is read keeps its pages, and is never suspended while it is read."""
        front = Frontend(self, pool_tokens=4*N, offload=1 << 30)
        writers = {f'w{i}': talk(N-20-9*i, seed=20+i) for i in range(2)}
        prompt = talk(2*N-300, seed=9)
        front.start(*(front.request(name, ids, 60) for name, ids in writers.items()))
        for name in writers:
            self.begun(front, name)
        front.ranks.fifo_send(*front.request('long', prompt, 5))
        self.end(front, 'long', *writers)
        self.assertGreater(front.ranks.r[1].driver.preemptions, 0)
        for name, ids in writers.items():
            self.check(front, name, ids, 60)
        self.check(front, 'long', prompt, 5)
        self.assertEqual([e[2:] for e in front.log('chunk') if e[3] in (N, N-301) and e[2] in (0, N)][-2:], [(0, N), (N, N-301)])

    def test_people_come_and_go(self):
        """Texts, long prompts, common pages, images and people who leave, in any order: everybody gets his own tokens."""
        for seed in range(2):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                front = Frontend(self, pool_tokens=1 << 16, offload=1 << 30)
                page, asked, gone, new = talk(N, seed=40), {}, set(), {}
                front.start(front.request('first', talk(20), 60))
                asked['first'] = talk(20), 60, ()
                kinds = ['short']*3+['long']*3+['page']*2+['image']*2
                rng.shuffle(kinds)
                for i, kind in enumerate(kinds):
                    name, pictures = f'r{i}', []
                    if kind == 'image':
                        pictures = [new.setdefault(k, Picture(k, SMALL)) for k in rng.sample(range(1, 4), 2)]
                        ids = talk(rng.randrange(1, 60), pictures[0], rng.randrange(1, 300), pictures[1], 4, seed=i)
                    else:
                        ids = dict(short=lambda: talk(rng.randrange(1, 200), seed=i), long=lambda: talk(rng.randrange(256, 1500), seed=i),
                                   page=lambda: [*page, *talk(rng.randrange(1, 500), seed=i)])[kind]()
                    count = rng.randrange(1, 30)
                    asked[name] = ids, count, pictures
                    front.ranks.fifo_send(*front.request(name, ids, count, *pictures))
                    if rng.random() < .25:
                        time.sleep(rng.random()/20)
                        front.ranks.stop(name)
                        gone.add(name)
                    time.sleep(rng.random()/10)
                done = self.end(front, *asked)
                for name, (ids, count, pictures) in asked.items():
                    want, got = reference(ids, count, *pictures), front.tokens(name)
                    self.assertEqual(got, want if name not in gone else want[:len(got)], name)
                    if name not in gone:
                        self.assertEqual(done[name]['finish'], 'length')
                front.log()                                 # both ranks did the same


class TimesTest(unittest.TestCase):
    def test_nobody_waits_long(self):
        """What the tables say, with 26 ms for a drafted block of one person and 5 for the change to it: the longest pause, and how
        much of the time he gets."""
        for rows in 1, 512, 1024, 1536, 2048, 3072, N:
            pieces, spent = [], 0
            for l in range(chunk_run.DEPTH):
                ms = chunk_run.layer_ms(l, rows)
                if spent and spent+ms > PIECE_MS:
                    pieces.append(spent)
                    spent = 0
                spent += ms
            pieces.append(spent)
            steps = 26*sum(1+(ms > PIECE_MS) for ms in pieces)
            with self.subTest(rows=rows):
                self.assertLess(max(pieces)+5+26, 100)
                self.assertGreater(steps/(sum(pieces)+5*len(pieces)+steps), .36)
        for ms in vision.SIZES['deepseek', 1].values():
            self.assertLess(ms/(vision.VISION.layers+2), PIECE_MS/4)
        self.assertLessEqual(batch_driver.STEP_MS, PIECE_MS)


if __name__ == '__main__':
    unittest.main()
