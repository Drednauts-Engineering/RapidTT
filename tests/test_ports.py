"""Whether the ports of a card's memory have the same turns, whatever a process before has left there (rapidtt/ports.py).

    bin/rapidtt python -m tests.on_cards tests.test_ports.OnCards.test_turns                         # or --cards 2, or on the four cards of two hosts
    bin/rapidtt python -m tests.on_cards tests.test_ports.OnCards.test_v41 --cards 2                 # as the engine of DeepSeek V4.1 opens them
"""
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from rapidtt import ports
from rapidtt.spec import LAYOUT
from tests.on_cards import cards


class Known(unittest.TestCase):
    """What is read and written, with a driver that only has numbers."""
    def setUp(self):
        # Of each bank another tile knows who it is. The others answer with something else, and nobody may write there.
        self.right = [list(bank.items())[i % 3] for i, bank in enumerate(ports.BANKS)]
        self.words = {(*tile, address): x | y << 6 | 0x7f000 for tile, place in self.right for address, (x, y) in ((ports.NAME, tile), (ports.NODE, place))}

        def read(dev, x, y, address, value):
            value._obj.value = self.words.get((x, y, address), 0xa0 if any((x, y) == tile for tile, _ in self.right) else 0xff0000f)
            return 0

        def write(dev, x, y, address, value):
            self.words[x, y, address] = value
            return 0
        self.lib = SimpleNamespace(tt_device_open=mock.Mock(return_value=0), tt_device_close=mock.Mock(), tt_noc_read32=read, tt_noc_write32=mock.Mock(side_effect=write))
        self.enterContext(mock.patch.multiple(ports, _driver=lambda tt: self.lib, device_file=lambda tt, chip: f'/dev/tenstorrent/{chip}'))

    def test_alike(self):
        self.assertEqual((self.right[1], self.right[5]), (((17, 16), (0, 10)), ((18, 17), (9, 3))))
        self.assertEqual(ports.alike(None, [0, 1], '/'), {})
        self.lib.tt_noc_write32.assert_not_called()                             # nothing to change: only reads
        self.words[18, 17, ports.WEIGHTS+8] = 0xa5
        self.assertEqual(list(ports.alike(None, [1], '/', only_look=True)), [1])
        self.lib.tt_noc_write32.assert_not_called()
        with mock.patch('builtins.print') as said:
            left = ports.alike(None, [1], '/')
        self.assertEqual((list(left), np.argwhere(left[1]).tolist(), left[1].max()), ([1], [[5, 2]], 5))
        self.assertIn('/dev/tenstorrent/1', said.call_args.args[0])
        self.assertEqual({k: v for k, v in self.words.items() if k[2] not in (ports.NODE, ports.NAME)},
                         {(*tile, ports.WEIGHTS+4*i): 0xa0 for tile, _ in self.right for i in range(3)})
        self.assertEqual(self.lib.tt_device_open.call_count, self.lib.tt_device_close.call_count)
        self.assertEqual(ports.alike(None, [0], '/no/driver'), {})

    def test_no_tile_answers(self):
        """The cards can be used all the same, and nobody writes anywhere."""
        self.words[(*self.right[2][0], ports.NODE)] = 3 | 9 << 6
        with self.assertRaisesRegex(RuntimeError, 'no tile of bank 2 of its memory answers'), ports.Ports(None, 0):
            pass
        with mock.patch('builtins.print') as said:
            self.assertEqual(ports.alike(None, [0], '/'), {})
        self.assertIn('nobody knows', said.call_args.args[0])
        self.assertEqual(self.lib.tt_device_close.call_count, 2)
        self.lib.tt_noc_write32.assert_not_called()


@unittest.skipUnless(Path('/dev/tenstorrent').exists() and 'RAPIDTT_SIMULATED' not in os.environ, 'needs cards')
class OnCards(unittest.TestCase):
    def test_turns(self):
        """The time of a product that reads its matrix, with the ports alike, and with what TT-NN's prefetcher gives them and leaves if its process dies."""
        from rapidtt.nn.matrix import Block, Matrix
        from rapidtt.nn.weights import Weights, Writer
        from tests.test_nn_matrix import put
        from tools import measure
        c, rng = cards(trace_bytes=32 << 20), np.random.default_rng(1)
        self.addCleanup(c.close)
        folder, chips = Path(self.enterContext(tempfile.TemporaryDirectory()))/'set', c.mesh.get_device_ids()
        w = Writer(folder, {})
        w.add('in', rng.standard_normal((2048, 12288), 'f')/45, 'bfp8')
        w.close()
        matrix, x = Matrix(c, Weights(folder), Block('in', None)), put(c, [np.zeros((8, 2048), 'f')]*c.n)

        def took(name):
            step = measure.program(c, name, lambda: matrix.step(x), times=200, warm=20)
            return step.wall if step else None              # the other passes of tools/measure have none
        start = time.perf_counter()
        self.assertEqual(ports.alike(c.tt, chips), {})      # they are since the cards were opened
        print(f'to look at the ports of {len(chips)} cards takes {1e3*(time.perf_counter()-start):.1f} ms', flush=True)
        alike, waits, left = took('ports alike'), None, np.array([[0, 1, 5], [5, 1, 0], [5, 1, 0], [5, 1, 0], *[[0, 1, 5]]*4])        # what the prefetcher gives them
        if c.hosts == 1:                                    # on two hosts TT-NN 0.84 cannot stop it: that ends the process
            c.tt.experimental.start_tensor_prefetcher(c.mesh)
            with ports.Ports(c.tt, chips[0]) as p:
                np.testing.assert_array_equal(p.weights(), left)
            waits = took('beside a prefetcher that waits')
            c.tt.experimental.stop_tensor_prefetcher(c.mesh)
            self.assertEqual(ports.alike(c.tt, chips), {})  # it leaves nothing if it ends in good order
        for chip in chips:
            with ports.Ports(c.tt, chip) as p:
                p.give(left)
        died = took('with what it leaves behind')
        self.assertEqual({chip: w.tolist() for chip, w in ports.alike(c.tt, chips).items()}, {chip: left.tolist() for chip in chips})
        again = took('ports alike again')
        if alike:
            print('us:', *(f'{us:.2f} {what},' for us, what in ((alike, 'alike'), (waits, 'beside the prefetcher'), (died, 'with its weights'), (again, 'alike again')) if us), flush=True)
            self.assertGreater(died/alike, 1.04)
            self.assertLess(abs(again/alike-1), .02)

    @unittest.skipUnless(LAYOUT.cards == 2, 'opens both cards of a host')
    def test_v41(self):
        """The cards of DeepSeek V4.1 have their ports alike, whatever was there. In a process of its own: two hosts open their cards together only once."""
        import ttnn as tt
        from rapidtt.v41.card_mesh import Blackhole
        if tt.get_num_devices() < 2:
            self.skipTest('only one card')

        def with_others():
            for chip in range(2):
                with ports.Ports(tt, chip) as p:
                    p.give([1, 2, 3])

        def now():
            found = []
            for chip in range(2):
                with ports.Ports(tt, chip) as p:
                    found.append(int(p.weights().sum()))
            return found
        with_others()
        self.assertEqual(now(), [48, 48])
        board = Blackhole(None)
        self.addCleanup(board.close, lambda: None)
        self.assertEqual(now(), [0, 0])


if __name__ == '__main__':
    unittest.main()
