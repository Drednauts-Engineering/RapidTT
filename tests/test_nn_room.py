"""Whether the programs of a model, with the numbers of its release, find their place in the L1 of the cards, beside all that stays there. TT-Metal
looks at that when a program starts, and so nobody has to wait for a card:

    for cards in 0 0x2 0x4; do tools/sim $cards -m unittest tests.test_nn_room; done

Cards that compute nothing get the engine of the server, without its recordings. The weights are zeros. Matrices with the same shape and format
share their memory: so there is time and room for all layers, whose norms and tables stay in L1."""
import json
import os
from unittest import TestCase, mock, skipIf

import numpy as np

from rapidtt import vision
from rapidtt.link import Alone
from rapidtt.nets.glimmer import Glimmer
from rapidtt.nn import patches
from rapidtt.nn.ahead import Ahead
from rapidtt.nn.cards import ROOT, Cards
from rapidtt.nn.engine import Program, StepEngine
from rapidtt.nn.rows import everywhere
from rapidtt.nn.weights import TILE_BYTES, Weights
from rapidtt.spec.precision import Formats
from tests import nn_glimmer
from tests.on_cards import cards
from tests.test_vision import SMALL, described


class Zeros(Weights):
    """A set with these matrices: name -> ([inputs, outputs], format)."""
    def __init__(self, tensors):
        self.about, self.tensors = {}, {name: dict(shape=shape, format=format) for name, (shape, format) in tensors.items()}

    def tiles(self, name):
        down, across = (-(-n//32) for n in self.shape(name))
        return np.zeros((down, across, TILE_BYTES[self.format(name)]), np.uint8)


def share(test):
    """Matrices with the same shape and format are one tensor, from now to the end of the test."""
    known, tiles = {}, Cards.tiles

    def one(self, mine, shape, format, piece=None):
        key = tuple(shape), format, piece
        if key not in known:
            known[key] = tiles(self, mine, shape, format, piece)
        return known[key]
    test.enterContext(mock.patch.object(Cards, 'tiles', one))
    test.addCleanup(known.clear)


def glimmer(level):
    """The matrices of Muse Glimmer 1.5 in the formats of a level of precision."""
    value = json.loads((ROOT/f'config/precision/muse-glimmer-1.5/{level}.json').read_text())['value']
    formats, named = Formats(level, value, None), nn_glimmer.shapes(nn_glimmer.OFFICIAL, 'matrix')
    return Zeros({name: (shape, formats.of(name) if format == 'matrix' else format) for name, (shape, format) in named.items()})


class Encoder(vision.Encoder):
    """That of a release with weights that are zeros. All layers have the same ones."""
    hidden = tokens = 0

    def __init__(self, cards, weights):
        v, known, Stream = vision.VISION, {}, patches.Stream
        shapes, parts = dict(start=patches.Entry.of(v), end=patches.Exit.of(v)), dict(back=(True, False), front=(False, True))
        layer = patches.Shape.of(v)

        def tiles(name):
            shape, part = shapes.get(name, layer), parts.get(name.rpartition('.')[2], ())
            return np.zeros((patches.shares(shape, 1, part, 0, 1)[1], TILE_BYTES[shape.format]), np.uint8)

        def stream(cards, tiles, *cast):
            if (key := (tiles.shape, *cast)) not in known:
                known[key] = Stream(cards, tiles, *cast)
            return known[key]
        with mock.patch.object(patches, 'Stream', stream):
            super().__init__(cards, None, tiles=tiles)

    @staticmethod
    def bytes(cards, weights):
        return 0

    def read(self, x):
        return np.zeros_like(super().read(x))               # such cards give anything, and some of it would be alarms


class Room(TestCase):
    def engine(self, net, weights, images=None, **options):
        """As the server has it, with eight slots. images: whose encoder it gets, a name of SMALL."""
        make = Ahead.__init__

        def ring(ahead, cards, *args, **options):           # these cards have no cores in the memory, but in their L1 its ring takes as much
            make(ahead, cards, *args, **options)
            ahead.space = everywhere(cards, ahead.size//4+512)
        self.enterContext(mock.patch.object(Ahead, '__init__', ring))
        self.enterContext(mock.patch.object(Program, 'record', lambda program: None))
        share(self)
        c = cards()
        self.addCleanup(c.close)
        if images:
            v = self.enterContext(described(images, c.n, vision.SIZES[images, c.n], small=False, layers=None))
            self.enterContext(mock.patch.multiple(Encoder, hidden=v.projection[-1][0], tokens=v.tokens, beside=int(vision.room(v, c.n)+4e3)))
        e = StepEngine(c, Alone(), net, weights, slots=8, pool_tokens=1 << 18, encoder=Encoder if images else None, **options)
        self.addCleanup(e.close)
        view = c.tt.get_memory_view(c.mesh, c.tt.BufferType.L1)
        print(f'{len(e.programs)} programs, {c.programs()} of TT-NN. {view.total_bytes_allocated_per_bank >> 10} KB of the L1 of a core stay taken')

    def test_glimmer(self):
        self.engine(Glimmer.of(nn_glimmer.OFFICIAL), glimmer('standard'))

    def test_glimmer_high(self):
        self.engine(Glimmer.of(nn_glimmer.OFFICIAL), glimmer('high'))

    @skipIf(os.environ.get('RAPIDTT_SIMULATED') == '1', 'one card')
    def test_glimmer_divided(self):
        """If there is no room for all matrices on every card."""
        self.engine(Glimmer.of(nn_glimmer.OFFICIAL, whole=False), glimmer('standard'))

    def test_images(self):
        """With the encoder of images, whose programs start behind all that the engine keeps."""
        self.engine(Glimmer.of(nn_glimmer.OFFICIAL), glimmer('standard'), images='muse')
