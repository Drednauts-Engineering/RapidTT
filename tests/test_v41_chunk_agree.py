"""What the hosts tell each other while they read a prompt (chunk_agree.Words), with cards that do everything in the order in which it was sent."""
import queue
import threading
from types import SimpleNamespace as NS
import unittest
from unittest import mock

import numpy as np

from rapidtt.v41 import chunk_agree


class Buffer:
    def __init__(self, data):
        self.data = np.array(data)

    def to_numpy(self):
        return self.data.copy()


class Card:
    """The queue of a first card, and what Words needs of TT-NN. late: how often a host has waited for the card."""
    def __init__(self, out, into):
        self.out, self.into, self.late, self.queue = out, into, 0, queue.Queue()
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while work := self.queue.get():
            work()

    def copy_host_to_device_tensor(self, host, buffer):
        data = host.to_numpy()
        self.queue.put(lambda: setattr(buffer, 'data', data))

    def copy_device_to_host_tensor(self, buffer, host, blocking):
        self.queue.put(lambda: setattr(host, 'data', buffer.data))

    def record_event(self, device):
        event = threading.Event()
        self.queue.put(event.set)
        return event

    def event_synchronize(self, event):
        self.late += not event.is_set()
        if not event.wait(20): raise TimeoutError

    def words(self):
        """As Words.open leaves them."""
        w = chunk_agree.Words()
        w.q, w.mine, w.other = NS(tt=self, device=None), Buffer([0]), Buffer([0])

        def swap():
            self.out.put(w.mine.data)
            w.other.data = self.into.get(timeout=20)
        w.swap = NS(submit=lambda: self.queue.put(swap), close=lambda: None)
        return w


class WordsTest(unittest.TestCase):
    def setUp(self):
        for target in (mock.patch.object(chunk_agree, 'LAYOUT', NS(ranks=2)), mock.patch.object(chunk_agree.Words, 'LAG', 1),
                       mock.patch.object(chunk_agree, 'host_u32', lambda tt, data: Buffer(data))):
            self.enterContext(target)

    def both(self, work):
        """work(rank, words, card) on both ranks: what they return, or the errors that they end with."""
        a, b = queue.Queue(), queue.Queue()
        cards, out = [Card(a, b), Card(b, a)], [None]*2

        def one(rank):
            try:
                out[rank] = work(rank, cards[rank].words(), cards[rank])
            except Exception as e:
                out[rank] = e
        threads = [threading.Thread(target=one, args=(r,)) for r in (0, 1)]
        for t in threads: t.start()
        for t in threads: t.join(40)
        for card in cards: card.queue.put(None)
        return out

    def test_both_know_it_at_the_same_layer(self):
        """Rank 1 has news from layer 3 on, rank 0 waits for rows that layer 6 speaks of."""
        a, b = self.both(lambda rank, words, card: [words.say(90+l, (l >= 3)*1 if rank else (l == 6)*2) for l in range(10)])
        self.assertEqual(a, b)
        self.assertEqual(a, [None, 0, 0, 0, 1, 1, 1, 3, 1, 1])

    def test_nobody_waits(self):
        """A host that has seen the beginning of a layer finds the words from before it."""
        def work(rank, words, card):
            for l in range(20):
                words.say(l, 0)
                begun = card.record_event(None)
                self.assertTrue(begun.wait(20))
            return card.late
        self.assertEqual(self.both(work), [0, 0])

    def test_settled_words_count_no_more(self):
        def work(rank, words, card):
            first = [words.say(l, rank) for l in range(3)]
            words.settle()
            then = [words.say(l, 0) for l in range(3, 5)]
            return first, then, words.both(7, facts=1+rank, n=5+rank), words.say(8, 0)
        self.assertEqual(self.both(work), [([None, 1, 1], [None, 0], (3, 11), None)]*2)

    def test_one_has_failed(self):
        def work(rank, words, card):
            words.say(1, 0)
            with words.agree(51):
                if rank: raise OSError('the drive')
        a, b = self.both(work)
        self.assertRegex(str(a), 'the other host has failed at stage 51')
        self.assertIsInstance(b, OSError)

    def test_one_is_somewhere_else(self):
        for error in self.both(lambda rank, words, card: [words.say(l+(l > 2 and rank), 0) for l in range(5)]):
            self.assertRegex(str(error), 'word 4 of stage 3: the other host is at word 4 of stage 4|word 4 of stage 4: the other host is at word 4 of stage 3')

    def test_a_single_host(self):
        with mock.patch.object(chunk_agree, 'LAYOUT', NS(ranks=1)), mock.patch.object(chunk_agree.Words, 'LAG', 0):
            words = chunk_agree.Words()
            self.assertEqual([words.say(l, l) for l in range(4)], [0, 1, 2, 3])
            with words.agree(5): pass
            self.assertEqual(words.both(6, facts=2, n=9), (2, 9))
            words.close()


if __name__ == '__main__':
    unittest.main()
