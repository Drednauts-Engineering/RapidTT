"""Kernels on borrowed cores, beside the programs (rapidtt/aside.py): tools/sim 1 -m unittest tests.test_aside, or
bin/rapidtt python -m tests.on_cards tests.test_aside.
Ledger needs no card: there it is about what happens if something goes wrong."""
import ctypes
from functools import partial
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from rapidtt import aside
from rapidtt.aside import Aside
from tests.on_cards import cards


class Library:
    """What aside.py calls of libtt_metal.so, for a card that is not there. It notes the calls. Two kernels run on every core, those on `hung`
    never end, and the others when they have been asked for it `slow` times."""
    def __init__(self, free=7, bytes=4096, hung=(), slow=3):
        self.free, self.bytes, self.hung, self.slow = [(11, 2+i) for i in range(free)], bytes, hung, slow
        self.claimed, self.used, self.l1, self.runs, self.calls = set(), {}, {}, False, []

    def __getattr__(self, name):                                # by the name of the linker
        key = {v: k for k, v in aside.NAMES.items()}[name]
        return partial(getattr(Library, 'do_'+key, lambda *_: 1), self)         # 1: a pointer that nobody follows

    def do_unused(self, result, dispatcher, chip):
        self.kept = (aside.Core*len(self.free))(*(aside.Core(*k) for k in self.free))
        result._obj.begin = ctypes.addressof(self.kept)
        result._obj.end = result._obj.begin+ctypes.sizeof(self.kept)

    def do_borrowed(self, rules, chip, core):
        return (core.x, core.y) in self.claimed

    def several(self, vector):
        v = vector._obj
        return [(k.x, k.y) for k in (aside.Core*((v.end-v.begin)//ctypes.sizeof(aside.Core))).from_address(v.begin)]

    def do_claim(self, manager, card, vector):
        cores = self.several(vector)
        assert not self.claimed & set(cores)
        self.claimed |= set(cores)
        self.calls.append(('claim', cores))

    def do_release(self, manager, card, vector):
        self.claimed -= set(self.several(vector))
        self.calls.append(('release', self.several(vector)))

    def do_free(self, manager, card, core):
        return self.bytes-self.used.get((core.x, core.y), 0)

    def do_allocate(self, manager, card, core, size):
        k = core.x, core.y
        self.used[k] = self.used.get(k, 0)+-(-size.value//64)*64
        assert k in self.claimed and self.used[k] <= self.bytes
        return 65536-self.used[k]

    def do_wait(self, manager, card, core):
        assert (core.x, core.y) not in self.hung, 'an exception of C++: the process ends here'
        self.calls.append(('wait', (core.x, core.y)))

    def memory(self, core, address, size, host):
        l1 = self.l1.setdefault(core, np.full(65536, 0xaa, 'u1'))
        return l1[address.value:address.value+size], (ctypes.c_uint8*size).from_address(host)

    @staticmethod
    def place(core):
        """Where a kernel sees a core."""
        return SimpleNamespace(x=core.x+5, y=core.y+2)

    def do_write(self, card, core, address, span, kind):
        k = core._obj.x, core._obj.y
        there, here = self.memory(k, address, span.size, span.at)
        there[:] = here
        if self.runs and any(here):
            self.calls.append(('stop', k))

    def do_read(self, cluster, host, size, place, address):
        k = place.x-5, place.y-2
        assert k in self.claimed and place.chip == 0
        there, here = self.memory(k, address, size.value, host.value)
        words = there.view('<u4')
        if self.runs and words[0] == 1 and len(words) == 3:     # `stop`, and what the two kernels say to it
            self.slow -= 1
            words[1] = self.slow < 0                            # one of them ends anyway
            words[2] = self.slow < 0 and k not in self.hung
        here[:] = there


class Ledger(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(aside, 'pointer', lambda mesh: 1))

    def borrow(self, count=2, **how):
        """A library, and a card without a card."""
        library = Library(**how)
        self.enterContext(patch.object(aside.c, 'CDLL', lambda path: library))
        tt, mesh = MagicMock(__file__='/ttnn/__init__.py', CoreCoord=lambda x, y: SimpleNamespace(x=x, y=y)), MagicMock()
        tt.generic_op = lambda *_: setattr(library, 'runs', True)
        mesh.get_device_id.return_value = 0
        mesh.worker_core_from_logical_core = library.place
        return library, tt, partial(Aside, tt, mesh, count)

    def test_in_order(self):
        """`stop` goes to every core, all kernels end, then the firmware is asked, and then the cores go back. Once."""
        library, _, borrow = self.borrow()
        a = borrow()
        self.assertEqual(a.cores, [(11, 2), (11, 3)])
        self.assertEqual(a.room(100) % 64, 0)
        self.assertFalse(a.read(1, a.stop, 16).any(), 'what was there before is gone')
        a.start(['one', 'two'])
        with self.assertRaisesRegex(RuntimeError, 'run already'):
            a.start(['one'])
        with self.assertRaisesRegex(RuntimeError, 'run already'):
            a.room(64)
        a.close()
        a.close()
        both = [(11, 2), (11, 3)]
        self.assertEqual(library.calls, [('claim', both), *(('stop', k) for k in both), *(('wait', k) for k in both), ('release', both)])
        with borrow() as again:                                 # and somebody else can have them
            self.assertEqual(again.cores, both)

    def test_two_at_a_time(self):
        library, _, borrow = self.borrow(3)
        with borrow() as a, borrow() as b:
            self.assertFalse(set(a.cores) & set(b.cores))
            with self.assertRaisesRegex(RuntimeError, '3 cores are wanted beside the programs, but the dispatcher of card 0 leaves only 1'):
                borrow()
            self.assertEqual(len(library.claimed), 6)
        self.assertFalse(library.claimed)

    def test_closed_before_the_start(self):
        library, _, borrow = self.borrow()
        borrow().close()
        self.assertEqual([name for name, _ in library.calls], ['claim', 'release'])

    def test_the_start_fails(self):
        """A kernel that does not compile: nothing runs, so nobody waits for it."""
        library, tt, borrow = self.borrow()
        tt.generic_op = MagicMock(side_effect=RuntimeError('aside_count.cpp:5: error'))
        with self.assertRaisesRegex(RuntimeError, 'error'), borrow() as a:
            a.start(['one'])
        self.assertEqual([name for name, _ in library.calls], ['claim', 'release'])

    def test_a_failure_of_the_user(self):
        """Whatever ends the block, the kernels end too, and before the card is closed."""
        for failure in (KeyboardInterrupt, ValueError):
            library, _, borrow = self.borrow()
            with self.assertRaises(failure):
                try:
                    with borrow() as a:
                        a.start(['one', 'two'])
                        raise failure
                finally:
                    library.calls.append(('card closed', None))
            self.assertEqual([name for name, _ in library.calls], ['claim', 'stop', 'stop', 'wait', 'wait', 'release', 'card closed'])

        class Fails(unittest.TestCase):
            def runTest(test):
                a = borrow()
                test.addCleanup(a.close)
                a.start(['one', 'two'])
                test.fail()
        library, _, borrow = self.borrow()
        self.assertEqual(len(Fails().run().failures), 1)
        self.assertEqual(library.calls[-1][0], 'release')

    def test_whoever_closes_a_card(self):
        """Nobody has closed it: then the one does who closes the card, before."""
        from rapidtt.v41.card_mesh import Blackhole
        from rapidtt.nn.cards import Cards
        for kind, close in (Cards, 'close'), (Blackhole, '_close_mesh'):
            library, tt, borrow = self.borrow()
            borrow().start(['one', 'two'])
            borrow()
            card = kind.__new__(kind)
            card.tt, card.mesh, card.hosts, card.ahead, card.mail = tt, 'mesh', 1, None, MagicMock()
            tt.close_mesh_device = lambda mesh: library.calls.append(('card closed', mesh))
            getattr(card, close)()
            self.assertEqual([name for name, _ in library.calls],
                             ['claim', 'claim', 'release', 'stop', 'stop', 'wait', 'wait', 'release', 'card closed'])

    def test_kernels_that_do_not_end(self):
        """One of the two kernels of a core hangs. That is said soon, the firmware is not asked, and the cores go back: the card can be closed."""
        library, _, borrow = self.borrow(3, hung=[(11, 3)])
        self.enterContext(patch.object(aside, 'PATIENCE', .05))
        a, start = borrow(), time.monotonic()
        a.start(['one', 'two'])
        with self.assertRaisesRegex(RuntimeError, r'borrowed cores \[\(11, 3\)\] of card 0 have not ended in 0.05 s. The card must be reset'):
            a.close()
        self.assertLess(time.monotonic()-start, 2)
        self.assertEqual([name for name, _ in library.calls], ['claim', 'stop', 'stop', 'stop', 'release'])
        library, _, borrow = self.borrow(1, hung=[(11, 3)])     # the others are closed all the same
        for _ in range(3):
            borrow().start(['one', 'two'])
        with self.assertRaisesRegex(RuntimeError, r'\[\(11, 3\)\] of card 0 have not ended'):
            aside.close_all()
        self.assertFalse(library.claimed or aside.OPEN)
        self.assertEqual([core for name, core in library.calls if name == 'wait'], [(11, 4), (11, 2)])

    def test_too_much(self):
        library, _, borrow = self.borrow(8)
        with self.assertRaisesRegex(RuntimeError, '8 cores are wanted beside the programs, but the dispatcher of card 0 leaves only 7'):
            borrow()
        self.assertEqual(library.calls, [])
        library, _, borrow = self.borrow()
        with borrow() as a:
            with self.assertRaisesRegex(MemoryError, '4096 bytes of L1 are wanted on the borrowed cores of card 0, which have 4032 left'):
                a.room(4096)
            a.room(4032)
        library, _, borrow = self.borrow(bytes=32)              # not even for `stop`
        with self.assertRaises(MemoryError):
            borrow()
        self.assertEqual([name for name, _ in library.calls], ['claim', 'release'])


class Beside(unittest.TestCase):
    def counts(self, asides, address):
        """Every processor goes on counting."""
        def look():
            return np.stack([a.read(i, address, 2) for a in asides for i in range(len(a.cores))])
        first, end = look(), time.monotonic()+20
        while True:                                             # the clock of a simulated card stands still while nobody asks it for something
            now = look()
            if (now != first).all():
                return now.tolist()
            self.assertLess(time.monotonic(), end, f'they stand still: {first}, {now}')

    def test_counter(self):
        """On every card of this host: borrowed, started, stopped and closed, twice, and the card opened again. Programs, recorded ones and those
        between the cards give the right numbers meanwhile."""
        for turn in range(2):
            c = cards(trace_bytes=8 << 20)
            self.addCleanup(lambda c=c: c.mesh and c.close(together=False))
            for again in range(2):                              # the same cores, borrowed again
                self.beside(c, 1+turn, f'{turn}.{again}')
            c.close()
            c.mesh = None
            print(f'turn {turn}: closed', flush=True)

    def beside(self, c, count, name):
        tt, mesh, asides = c.tt, c.mesh, []
        for i in range(c.first, c.first+c.per_host):
            a = Aside(tt, mesh, count, divmod(i, c.shape[1]))
            self.addCleanup(a.close)                            # before the card, whatever happens
            asides.append(a)
            print(f'turn {name}: borrowed {a.cores} of card {a.metal.chip}, for the kernels {a.places}', flush=True)
            at = a.room(8)
            a.start([a.kernel('../../tests/aside_count', noc, common=[a.stop, at]) for noc in (0, 1)])
        self.counts(asides, at)
        a = np.random.default_rng(count).integers(-100, 100, (1, 1, 32, 11*320)).astype('f')
        x = c.put(a, tt.float32)
        for got in c.read(c.sum(tt.add(x, x))):                 # a sum cannot be recorded before it has run
            np.testing.assert_array_equal(got, 2*c.n*a)
        self.counts(asides, at)
        trace = tt.begin_trace_capture(mesh, cq_id=0)
        y = c.sum(tt.add(x, x))
        tt.end_trace_capture(mesh, trace, cq_id=0)
        for k in range(3):
            b = a*2**k
            tt.copy(c.put(b, tt.float32), x)
            for _ in range(20):
                tt.execute_trace(mesh, trace, cq_id=0, blocking=False)
            for got in c.read(y):
                np.testing.assert_array_equal(got, 2*c.n*b)
            print(f'   counted {self.counts(asides, at)}', flush=True)
        tt.release_trace(mesh, trace)
        for a in asides:
            a.close()
        for got in c.read(tt.add(x, x)):
            np.testing.assert_array_equal(got, b+b)


if __name__ == '__main__':
    unittest.main()
