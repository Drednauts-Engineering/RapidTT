"""What a step costs besides its programs: what the host sends, and how long it is until the next step begins. A measurement, not a test:

    bin/rapidtt python -m tests.on_cards tests.test_nn_turnaround"""
import time
import unittest

import numpy as np

from tests.on_cards import cards


class Turnaround(unittest.TestCase):
    def setUp(self):
        self.cards = cards(trace_bytes=16 << 20)
        self.addCleanup(self.cards.close)

    def us(self, name, call, times=400):
        """The middle one of so many calls. The cards have nothing else to do."""
        spent = []
        for i in range(times):
            start = time.perf_counter()
            call()
            spent.append(1e6*(time.perf_counter()-start))
            if i % 20 == 19:                            # what was sent must not pile up
                self.cards.tt.synchronize_device(self.cards.mesh)
        print(f'{self.cards.n} cards, {name}: {np.median(spent):.1f} us, nine of ten below {np.percentile(spent, 90):.1f}', flush=True)
        return np.median(spent)

    def pages(self, count, bytes):
        """A tensor of so many pages in the GDDR, and values for it."""
        tt, a = self.cards.tt, np.zeros((count, bytes//4), '<u4')
        return self.cards.put(a, tt.uint32, layout=tt.ROW_MAJOR_LAYOUT), a

    def test_calls(self):
        """What each call takes that sends something."""
        from rapidtt.nn.rows import Rows, Run
        for most in 1, 8, 32:
            rows, runs = Rows(self.cards, most), [Run(0, 300, [5]*most)]
            self.us(f'the table of {most} rows: its words', lambda: rows.write(runs))
            self.us(f'the table of {most} rows, to the L1 of all cores', lambda: rows.send(runs))
        for count, bytes in (1, 256), (1, 1024), (1, 4096), (8, 1024), (64, 256), (64, 1024), (8, 2048), (16, 4096), (64, 2048), (16, 8192):
            tensor, a = self.pages(count, bytes)
            self.us(f'{count} pages of {bytes} bytes to the GDDR', lambda: self.cards.fill(tensor, a))

    def test_loop(self):
        """Steps that compute nothing, one after the other: send, replay, read. That is what each step of a model has besides its programs."""
        from rapidtt.nn.engine import Program
        from rapidtt.nn.rows import Rows, Run
        rows, (page, one), (grams, some) = Rows(self.cards, 8), self.pages(1, 1024), self.pages(64, 256)
        runs = [Run(0, 300, [5]*8)]

        def look():
            rows.land()
            return rows.tensor('token'),
        program = Program(self.cards, look)
        program.compile(), program.record()

        def loop(*send):
            def once():
                for call in send:
                    call()
                program.replay()
                program.read()
            return once
        table, small, more = lambda: (rows.write(runs), rows.post()), lambda: self.cards.fill(page, one), lambda: self.cards.fill(grams, some)
        nothing = self.us('a step with nothing to send', loop())
        for name, *send in (('the table in a letter', table), ('and 64 pages of n-grams', table, more), ('one page to the GDDR', small),
                            ('one page, and 64 pages of n-grams', small, more)):
            print(f'    {self.us(f"a step with {name}", loop(*send))-nothing:+.1f} us', flush=True)
        self.us('replay alone', program.replay)
        program.close()


if __name__ == '__main__':
    unittest.main()
