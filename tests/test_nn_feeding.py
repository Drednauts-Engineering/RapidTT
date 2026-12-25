"""How a prompt is cut into chunks (Chunks of nn/engine.py), for every number of rows that can be left, with the sizes of the chunks and the parts that the
engines of the models have on one, two and four cards. It needs no cards, and takes a few seconds."""
from types import SimpleNamespace as NS
import unittest

from rapidtt.nets.glimmer import Glimmer
from rapidtt.nets.mistral5 import Mistral5
from rapidtt.nets.qwen4 import Qwen4
from rapidtt.nn.engine import TILE, Chunks

# Rows of the chunks. tests/test_nn_whole.py sees that its engines have the same ones
SIZES = {('muse-glimmer-1.5', 1): (640, 1920), ('muse-glimmer-1.5', 2): (640, 1920), ('muse-glimmer-1.5', 4): (512, 2048),
         ('qwen4-35b-a3b', 1): (512, 2048, 4096), ('qwen4-35b-a3b', 2): (512, 2048, 4096), ('qwen4-35b-a3b', 4): (512, 2048, 8192),
         ('mistral-5-nano', 1): (2048, 4096, 8192), ('mistral-5-nano', 2): (2048, 4096), ('mistral-5-nano', 4): (2048, 4096),
         ('mistral-5-flash', 4): (2048, 4096, 8192)}
NETS = {'muse-glimmer-1.5': Glimmer, 'qwen4-35b-a3b': Qwen4, 'mistral-5-nano': Mistral5, 'mistral-5-flash': Mistral5}
# ms of a chunk of so many rows, and of a step of 32: as they are (Mistral 5 Flash), as many as there are rows, the same for all, and slower than steps
TIMES = dict(measured=(lambda n: 430+.157*n, 75.), rows=(lambda n: .1*n, 8.), same=(lambda n: 100., 60.), slow=(lambda n: 10.*n, 1.))


class Feeding(unittest.TestCase):
    def feeders(self):
        """Of all engines and times: their name, the Net, the rows of its chunks, and its Chunks."""
        for (model, cards), sizes in SIZES.items():
            net = object.__new__(NETS[model])               # what the class says, without weights
            for name, (ms, step) in TIMES.items():
                programs = {(n, 'chunk'): NS(ms=[ms(n)]) for n in sizes} | {(n, 'tail', 'ids'): NS(ms=[1.]) for n in sizes}
                steps = [step*(.2+.8*n/32) for n in range(33)]
                yield (f'{model}, {cards} cards, {name}', net, sizes,
                       Chunks(NS(net=net, micro=32, chunk_rows=list(sizes), programs=programs, step_ms={None: steps, 'ids': steps})))

    def fits(self, net, sizes, n, start):
        """run_chunk() takes n rows from `start` on: there is a program for them, and each of its parts has some."""
        rows = n+start % net.grain
        width = next(w for w in sizes if w >= rows)
        part = min(getattr(net, 'part', width), width)
        self.assertEqual(width % part, 0)
        self.assertGreater(rows, width-part, f'{n} rows from {start} on in a chunk of {width}: a part of {part} rows is empty')

    def test_every_length(self):
        for name, net, sizes, feeder in self.feeders():
            with self.subTest(name):
                for length in range(1, 2*sizes[-1]+2):
                    for start in 0, 96:
                        at, left = start, length
                        while left:
                            n = feeder.best(left, at)
                            self.assertTrue(0 < n <= left, (length, start, at, n))
                            self.fits(net, sizes, n, at)
                            at, left = at+n, left-n
                            self.assertFalse(left and at % TILE, f'{length} rows from {start} on: a chunk ends at {at}')
                        self.assertEqual(at, start+length)

    def test_every_place_to_stop(self):
        """A chunk ends where a copy is wanted (nn/driver.py: _piece)."""
        for name, net, sizes, feeder in self.feeders():
            with self.subTest(name):
                for start in 0, 96, 4096:
                    for wanted in range(1, sizes[-1]-start % net.grain+1):
                        n = feeder.fitting(wanted, start)
                        self.assertTrue(0 < n <= wanted, (wanted, start, n))
                        self.assertTrue(n == wanted or (start+n) % TILE == 0, (wanted, start, n))
                        self.fits(net, sizes, n, start)


if __name__ == '__main__':
    unittest.main()
