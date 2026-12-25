"""Do the programs of Glimmer in its real size find room in the L1 of the cards, beside all that stays there? They are laid out on cards that compute
nothing. That takes a few minutes, and none of the real ones:

    tools/sim 0x4 -m unittest tests.test_glimmer_fits         or 0x2, or 0 for one card"""
from dataclasses import replace
import os
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.link import Alone
from rapidtt.nets import glimmer
from rapidtt.nn.engine import Program, StepEngine
from rapidtt.nn.rows import everywhere
from rapidtt.nn.weights import TILE_BYTES, Weights
from tests import nn_glimmer as ours
from tests.on_cards import cards


class Nothing(Weights):
    """Zeros in the shapes and formats of a set, without a file."""
    def __init__(self, shapes):
        self.tensors = {name: dict(shape=shape, format=format) for name, (shape, format) in shapes.items()}

    def tiles(self, name):
        return np.zeros((*(-(-n//32) for n in self.shape(name)), TILE_BYTES[self.format(name)]), np.uint8)

    def forget(self, name):
        pass

    def values(self, name):
        return np.ones(self.shape(name), 'f')


class Ahead(glimmer.Ahead):
    """These cards have no cores in the memory that fill the ring, and so nn/ahead.py makes none. Its room in L1 is taken all the same."""
    def __init__(self, cards, *args, **more):
        super().__init__(cards, *args, **more)
        self.space = everywhere(cards, self.size//4)


@unittest.skipUnless('TT_METAL_MOCK_CLUSTER_DESC_PATH' in os.environ, 'cards that compute nothing')
class Fits(unittest.TestCase):
    def test_every_program(self):
        c, draft = cards(trace_bytes=256 << 20), ours.OFFICIAL.draft
        self.addCleanup(c.close)
        # Fewer layers, and all of them different ones. The drafts look at as many as they do in the release
        few = replace(ours.OFFICIAL, layers=ours.OFFICIAL.layers[:len(draft.taps)+1], draft=replace(draft, taps=tuple(range(len(draft.taps)))), vision=None)
        net = type('Few', (glimmer.Glimmer,), dict(model=few))
        # They cannot record, and no time says anything
        with patch.object(glimmer, 'Ahead', Ahead), patch.object(Program, 'record', lambda self: None), \
                patch.object(StepEngine, '_time_steps', lambda self, kind: [1.]*(self.micro+1)):
            engine = StepEngine(c, Alone(), net, Nothing(ours.shapes(few, 'bfp4')), slots=8, pool_tokens=1 << 18)
        self.addCleanup(engine.close)
        tt = c.tt
        print(f'{c.n} cards, {len(engine.programs)} programs: {tt.get_memory_view(c.mesh, tt.BufferType.L1).largest_contiguous_bytes_free_per_bank >> 10} KB '
              'of L1 are left for the buffers of a program')


if __name__ == '__main__':
    unittest.main()
