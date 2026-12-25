"""The cards, for the tests on them: bin/rapidtt python -m tests.on_cards TEST... [--cards N], N: cards of this host. For two hosts, python -m
tests.on_cards TEST... --hosts 2 --cards N --rank R runs on each, and the standard input and output of each of the two lead to the other one.

    from tests.on_cards import cards
    class Test(unittest.TestCase):
        def setUp(self):
            self.cards = cards(trace_bytes=32 << 20)
            self.addCleanup(self.cards.close)

The same test runs on one card, on two, on the four of both hosts, and on simulated ones (tools/sim). On two hosts both run the
same tests in the same order, for they make one mesh. Without cards such a test is skipped."""
import argparse
import ctypes
import os
import sys
import unittest

import numpy as np

JOB = None                          # hosts, per_host, rank, channel of nn/cards.py, under main()
# Decorates a test beside one that tools.measure runs several times (docs/measure.md): the other passes leave it out. The pass `left` is a run of its own.
once = unittest.skipUnless(os.environ.get('RAPIDTT_MEASURE', 'time') in ('time', 'left'), 'the first pass has done it')


def cards(**options):
    """The cards of this run as one mesh (rapidtt.nn.cards.Cards). options: of Cards."""
    if JOB is None and 'RAPIDTT_SIMULATED' not in os.environ:
        raise unittest.SkipTest('cards')
    import tools.measure                # noqa: F401 - it notes which line sends which program. If the cards stand still, their log says it (stuck.py)
    from rapidtt.nn.cards import Cards
    return Cards(**(JOB or dict(per_host=int(os.environ['RAPIDTT_SIMULATED']))), **options)


def count():
    """How many cards the mesh of this run has, before it is open. 0: there are none."""
    return JOB['hosts']*JOB['per_host'] if JOB else int(os.environ.get('RAPIDTT_SIMULATED', 0))


class Result(unittest.TextTestResult):
    """Says at once what went wrong: after an error on the cards the process may not live until the end of the tests."""
    def addError(self, test, err):
        super().addError(test, err)
        self.stream.writeln(self.errors[-1][1])

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.stream.writeln(self.failures[-1][1])


def soil(cards, seed=0):
    """Fill all of the L1 that is free with random bits, as what ran before may have left it: some are NaN, infinite, or the exponents of
    giants. A fresh simulator has zeros there, and a kernel that counts on them passes its tests alone."""
    tt, n = cards.tt, cards.grid.x*cards.grid.y
    words = tt.get_memory_view(cards.mesh, tt.BufferType.L1).largest_contiguous_bytes_free_per_bank//64*16
    memory = tt.create_sharded_memory_config((n, words), tt.CoreGrid(y=cards.grid.y, x=cards.grid.x), tt.ShardStrategy.HEIGHT,
                                             orientation=tt.ShardOrientation.ROW_MAJOR)
    bits = np.random.default_rng(seed).integers(0, 1 << 32, words, '<u4')
    cards.put(np.stack([np.roll(bits, 16*i) for i in range(n)]), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT, memory=memory)


def bring(cards, letters, flag, experts):
    """What the senders in the memory do with the letter for the first units of experts (nn/push.py), for cards that have none: its first 16 cores got it, at `letters`. Returns how many
    units each card has got."""
    from rapidtt.nn import moe, push
    from rapidtt.nn.launch import Launch
    page, deep, *_ = experts.facts()
    p, area = Launch(cards), experts.area
    p.buffer(31, p.all, 'uint32', 1, page=-(-push.LETTER//64)*64)
    p.move('../../tests/nn_push_read', p.all, common=[letters.buffer_address()], all=len(p.all), page=page, deep=deep, bytes=push.LETTER)
    p.run(letters, flag, area)
    order = moe.spread(p, len(p.all))
    return [table.reshape(len(p.all), -1)[order, 0] for table in cards.read(flag)]


def bring_blocks(cards, letters, flag, matrix):
    """The same for the first blocks of a product, a Matrix that has asked for them: Matrix.expect()"""
    from rapidtt.nn import push
    from rapidtt.nn.launch import Launch
    p, area = Launch(cards), matrix.pushed.area
    p.buffer(31, p.all, 'uint32', 1, page=-(-push.LETTER//64)*64)
    p.move('../../tests/nn_push_blocks', p.all, common=[letters.buffer_address()], bytes=push.LETTER)
    p.run(letters, *(t for r in matrix.runs for t in r.matrices), flag, area)


class Late:
    """The senders of bring() again, but slower than the cores: these have started and asked for their second units, and `up` of those is there, when the first ones arrive. In a simulator the
    letter always comes first otherwise, and a mover that hands over what has come, whatever it is, passes every test. The host does it, past all queues:

        bring(cards, letters, flag, experts)
        late = Late(cards, flag, experts)                       # takes away what it has brought
        y = experts.step(z, chosen, rows)                       # goes on without the host
        late.give()                                             # how many cores of each card had all of `up` of their second unit before the first one"""
    GONE = 0xffa5a5ff                                           # what stands where nothing has come: a NaN
    CLOCKS, QUIET, MOST = 5000, 5, 100                          # of a simulator between two looks at the cores; so many looks without anything new are enough, so many too many

    def __init__(self, cards, flag, experts):
        from rapidtt.aside import Metal
        tt, mesh = cards.tt, cards.mesh
        self.metals = [Metal(tt, mesh, divmod(i, cards.shape[1])) for i in range(cards.first, cards.first+cards.per_host)]
        cores = [(x, y) for y in range(cards.grid.y) for x in range(cards.grid.x)]
        self.cores = [(k, (xy.x, xy.y)) for k in cores for xy in [mesh.worker_core_from_logical_core(tt.CoreCoord(*k))]]
        page, deep, *_ = experts.facts()
        self.up, self.bytes = 8*(deep & 0xffff)*page, 8*((deep & 0xffff)*page+(deep >> 16))     # that the senders bring
        self.flag, self.first = flag.buffer_address(), experts._to()
        self.second, end = self.first+experts._unit(), experts.area.buffer_address()+4*experts.area.memory_config().shard_spec.shape[1]
        self.clock = self._clock()
        assert self.second+self.bytes <= end, 'there is room for one unit'
        self.away = []                                          # card, core, its first unit
        nothing = np.full(self.bytes//4, self.GONE, '<u4')
        for metal in self.metals:
            for logical, place in self.cores:
                metal.write(logical, self.second, nothing)
                if self._read(metal, place, self.flag, 1)[0]:
                    self.away.append((metal, logical, place, self._read(metal, place, self.first, self.bytes//4)))
                    metal.write(logical, self.first, nothing)
                    metal.write(logical, self.flag, np.zeros(1, '<u4'))

    @staticmethod
    def _clock():
        """A simulator stands still as long as the host only looks at the cores. This lets it go on."""
        if 'RAPIDTT_SIMULATED' not in os.environ:
            return lambda clocks: None
        with open('/proc/self/maps') as f:
            path = next(line.split(maxsplit=5)[5].strip() for line in f if 'libttsim' in line)
        return ctypes.CDLL(path).libttsim_clock

    @staticmethod
    def _read(metal, place, address, words):
        out = np.empty(words, '<u4')
        metal.read(place, address, out)
        return out

    def _come(self):
        """How many words of `up` of its second unit every core that waits has."""
        return [int((self._read(metal, place, self.second, self.up//4) != self.GONE).sum()) for metal, _, place, _ in self.away]

    def _wait(self, first=False):
        """Until nothing new has come for a while; first: and something has."""
        seen, same = [], 0
        for _ in range(self.MOST if self.away else 0):
            self.clock(self.CLOCKS)
            now = self._come()
            seen, same = now, same+1 if now == seen else 0
            if same == self.QUIET and (any(now) or not first):
                break
            same = min(same, self.QUIET-1)
        return seen

    def give(self):
        come, half = self._wait(first=True), self.bytes//8
        for some in 0, 1:                                       # half of the banks have said that theirs is there, and that is not enough
            for metal, logical, place, unit in self.away:
                metal.write(logical, self.first+4*some*half, unit[some*half:][:half])
                metal.write(logical, self.flag, self._read(metal, place, self.flag, 1)+4)
            if not some:
                self._wait()
        return [sum(4*n == self.up for (metal, *_), n in zip(self.away, come) if metal is m) for m in self.metals]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('test', nargs='+')
    p.add_argument('--hosts', type=int, default=1)
    p.add_argument('--cards', type=int, default=1, help='of one host')
    p.add_argument('--rank', type=int, default=0)
    args = p.parse_args(argv)
    os.environ.setdefault('RAPIDTT_TTNN', '1')          # there are cards: the tests that ask for TT-NN run, too
    # The standard streams lead to the other rank. What a test prints goes to the log.
    sys.stdout.flush()
    channel = os.fdopen(os.dup(0), 'rb', buffering=0), os.fdopen(os.dup(1), 'wb', buffering=0)
    with open(os.devnull) as nothing:
        os.dup2(nothing.fileno(), 0)
    os.dup2(2, 1)
    from tests import on_cards      # the module that the tests import; this one is __main__
    on_cards.JOB = dict(hosts=args.hosts, per_host=args.cards, rank=args.rank, channel=channel if args.hosts > 1 else None)
    unittest.main(module=None, argv=['unittest', *args.test], testRunner=unittest.TextTestRunner(verbosity=2, resultclass=Result))


if __name__ == '__main__':
    main()
