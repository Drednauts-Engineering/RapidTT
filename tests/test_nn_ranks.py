"""What goes between the hosts of one mesh, on real cards or in the simulator. One process that has all four cards takes each row of
the mesh for a host. On two hosts the times are printed, too."""
import os
import time
import unittest

import numpy as np

from rapidtt.engine import Sequence
from rapidtt.link import IDS, Alone
from rapidtt.nn.engine import Program, StepEngine
from rapidtt.nn.link import MeshLink
from rapidtt.nn.rows import SAID, Rows, Run
from tests.on_cards import cards

TIMES = 2 if os.environ.get('RAPIDTT_SIMULATED') else 200           # there is no time in the simulator


class TwoHosts(unittest.TestCase):
    def setUp(self):
        self.cards = cards(trace_bytes=64 << 20)
        self.addCleanup(self.cards.close)
        if self.cards.shape != (2, 2):
            self.skipTest('all cards are in one host')

    def say(self, *what):
        if TIMES > 2:
            print(f'rank {self.cards.rank}:', *what, flush=True)

    def tell(self, rows, runs, said):
        """rows.send(), where host h has said[h] for the others."""
        c, tt = self.cards, self.cards.tt
        if c.hosts > 1:
            return rows.send(runs, said=said[c.rank])
        shards = []
        for words in said:
            table = rows.write(runs).copy()
            table[rows.at['said']:][:len(words)] = words
            spec = tt.TensorSpec(rows.table.shape, tt.uint32, tt.ROW_MAJOR_LAYOUT)
            shards += [tt.host_tensor_from_bytes(np.tile(table, rows.table.shape[0]).view(np.uint8), spec)]*2
        tt.copy_host_to_device_tensor(tt.from_host_shards(shards, tt.MeshShape(2, 2)), rows.table)

    def test_every_host_hears_all(self):
        c, rng = self.cards, np.random.default_rng(3)
        rows = [Rows(c, most) for most in (1, 8, 16, 32)]
        programs = [Program(c, lambda r=r: (r.heard(), r.tensor('token'))) for r in rows]
        for step in Program.compile, Program.record:
            for p in programs:
                step(p)
        spent = {}
        for i in range(TIMES):
            for r, p in zip(rows, programs):
                said = rng.integers(0, 1 << 32, (2, SAID), np.uint32)
                tokens = rng.integers(0, 1 << 18, r.most).tolist()
                start = time.monotonic()
                self.tell(r, [Run(0, i, tokens)], said)
                p.replay()
                heard, token = p.read()
                spent.setdefault(r.most, []).append(time.monotonic()-start)
                for card in range(c.per_host):
                    np.testing.assert_array_equal(heard[card], said)
                    self.assertEqual(token[card].ravel().tolist(), tokens)
        for most, times in spent.items():
            self.say(f'a table of {most} rows to the cards, two operations, what the hosts said and the tokens back: '
                     f'{1e6*np.median(times):.0f} us')
        alone = [Program(c, lambda r=rows[1]: (r.heard(),)), Program(c, lambda r=rows[1]: (r.tensor('said'),))]
        for step in Program.compile, Program.record:
            for p in alone:
                step(p)
        with_wires, without = (self.device_time(p) for p in alone)
        self.say(f'on the cards: {with_wires:.0f} us for the words of all hosts, {without:.0f} us without the way between them')

    def median(self, f):
        times = []
        for _ in range(TIMES):
            start = time.monotonic()
            f()
            times.append(time.monotonic()-start)
        return 1e6*np.median(times)

    def device_time(self, program, times=TIMES):
        """us of one replay, among many."""
        c = self.cards
        c.tt.synchronize_device(c.mesh)
        start = time.monotonic()
        for _ in range(times):
            program.replay()
        c.tt.synchronize_device(c.mesh)
        return 1e6*(time.monotonic()-start)/times

    def test_link(self):
        """Frames through the cards: there and back."""
        c = self.cards
        link = MeshLink(c, None, None)
        for step in Program.compile, Program.record:
            for p in link.programs:
                step(p)
        for size in 64, 5000, 60000, 500000, 4 << 20:
            data = np.random.default_rng(size).bytes(size)
            if c.hosts == 1:            # one process fills the buffers of all cards, so the other rank says the same
                for rank in 0, 1:
                    link.rank = rank
                    link.agree(50, data[:32], 'different')
                    self.assertEqual(link.both(58, 1, data), (data, data))
                continue

            def there_and_back():
                if c.rank:
                    link.send(IDS, 40, 1, data)
                    got = link.recv(IDS, 41, 1, size)
                else:
                    got = link.recv(IDS, 40, 1, size)
                    link.send(IDS, 41, 1, got)
                return got
            self.assertEqual(there_and_back(), data)
            spent = self.median(there_and_back)
            self.assertEqual(link.both(58, 1, data), (data, data))
            self.say(f'a frame of {size} bytes: {spent/2:.0f} us one way (half of there and back), '
                     f'{self.median(lambda: link.both(58, 1, data)):.0f} us when both say something')

    def test_steps(self):
        """The engine on both hosts, with a Net of a few operations."""
        from tests.nn_small import Small
        c = self.cards
        e = StepEngine(c, MeshLink(c, None, None) if c.hosts > 1 else Alone(), Small, None, slots=4, pool_tokens=1 << 16)
        rng, news = np.random.default_rng(5), []
        # What a chunk leaves goes into every row.
        prompt = rng.integers(0, 4096, 201).tolist()
        e.reserve([first := Sequence()])
        e.prefill([first], [prompt[:200]])
        left = Small.expect_left(prompt[:200], 256)
        e.paged_kv.free_slot(e.slots[first])
        e.retire([first])
        e.news = lambda: c.rank == 1 and bool(news)
        s = [Sequence() for _ in range(4)]
        e.reserve(s)
        for step in range(60 if c.hosts > 1 else 6):
            some = rng.permutation(4)[:rng.integers(1, 5)]
            chunks = [rng.integers(0, 4096, rng.integers(1, 9)).tolist() for _ in some]
            if step == 30:
                news.append('a request')
            full = bool(step % 2)
            got = e.run([s[i] for i in some], chunks, step % 3 > 0, full=full)
            want = np.stack([Small.expect(t, e.slots[s[i]], left) for i, chunk in zip(some, chunks) for t in chunk])
            if full:
                np.testing.assert_allclose(got, want, atol=.5)
            if full or step % 3:
                self.assertEqual(e.last_ids, want.argmax(-1).tolist())
            self.assertEqual(e.told, step >= 30 or c.hosts == 1)
        if c.hosts == 1:
            return e.close()
        for n in 1, 8, 32:
            for predict, full, name in (False, False, 'nothing'), (True, False, 'tokens'), (True, True, 'logits'):
                self.say(f'a step of {n} rows with {name}: {self.median(lambda: e.run([s[0]], [[1]*n], predict, full=full)):.0f} us')
        e.note(c.rank)
        with self.assertRaisesRegex(RuntimeError, 'have not done the same'):
            e.run([s[0]], [[1]], True)
        e.close()


if __name__ == '__main__':
    unittest.main()
