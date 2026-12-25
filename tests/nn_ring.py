"""In place of the cores in the memory (rapidtt/nn/ahead.py), which the simulator does not have: the host puts the weights of a matrix into the ring before
the program that takes them. So the programs can be tried that read from a ring, one after the other. Nothing can be recorded."""
from types import SimpleNamespace

import numpy as np

from rapidtt.nn.ahead import UNIT, Ahead, Ring
from rapidtt.nn.rows import everywhere

HEAD = 1024                         # bytes in front of the ring: the page that both sides keep about it, as in hostdev/remote_dfb_config_layout.h
XY, SENT, TAKEN, ELSEWHERE = 128, 192, 256, 320             # where in it, in bytes


def remember(cards):
    """From now on `cards` knows the tiles of its matrices: {address: [cards of this host][rows, columns, bytes]}"""
    make, cards.made = cards.tiles, {}

    def tiles(mine, shape, format, piece=None):
        tensor = make(mine, shape, format, piece)
        cards.made[tensor.buffer_address()] = [np.asarray(a).reshape(shape[0]//32, shape[1]//32, -1) for a in mine]
        return tensor
    cards.tiles = tiles


class Quiet:
    """An Ahead whose memory stands still while a program reads there itself: the program has to tell it then to go on, on each core that has a ring."""
    cores, units, stops, waits, wake, prompt = 96, 7, (), True, Ahead.wake, False           # no product tells

    def __init__(self, cards):
        self.cards, self.l1, there = cards, everywhere(cards, HEAD//4), cards.mesh.worker_core_from_logical_core(cards.tt.CoreCoord(0, 0))
        page = np.zeros((cards.grid.x*cards.grid.y, HEAD//4), '<u4')
        page[:, 6], page[:, 9], page[:, XY//4], page[:, XY//4+1] = XY, ELSEWHERE, there.x, there.y      # core 0 counts
        cards.fill(self.l1, page)

    def give(self):
        return [self.cores, self.l1.buffer_address(), self.units]

    def told(self):
        """How many units of room all cores together have told until now."""
        return int(self.cards.read(self.l1)[0].reshape(-1, HEAD//4)[0, ELSEWHERE//4])


class Filled:
    """An Ahead for matrices that all take part in a step, in this order. cards: after remember(). holds: the units that are not told behind each of them."""
    def __init__(self, cards, matrices, room, holds=()):
        self.cards, self.matrices, self.ring, self.holds = cards, matrices, Ring(matrices, room), holds or [0]*len(matrices)
        self.l1 = everywhere(cards, (HEAD+self.ring.size)//4)
        self.cores, self.wide, base = cards.grid.x*cards.grid.y, cards.grid.x, self.l1.buffer_address()
        self.ring.space = SimpleNamespace(config_address=lambda: base, buffer_address=lambda: base+HEAD)
        self.image = np.random.default_rng(0).integers(0, 256, (self.cores, HEAD+self.ring.size), np.uint8)             # what is not there yet is nothing good
        page = self.words = self.image[:, :HEAD].view('<u4')
        there = cards.mesh.worker_core_from_logical_core(cards.tt.CoreCoord(0, 0))                                      # some core that counts the answers
        page[:, [2, 4, 6, 7, 8, 9]] = base+HEAD, base+HEAD, XY, SENT, TAKEN, ELSEWHERE
        page[:, XY//4], page[:, XY//4+1] = there.x, there.y
        page[:, SENT//4] = page[:, TAKEN//4] = page[:, ELSEWHERE//4] = 2**32-5           # it counts across the end
        self.next, self.given = 0, 0
        for m in matrices:
            m.ring = self

    def check(self, test):
        """Behind a program: it has taken all, and has told the memory as much as it may."""
        page = self.cards.read(self.l1)[0].reshape(self.cores, -1)[:, :HEAD//4]
        cores = self.ring.cores
        test.assertEqual({*page[:cores, TAKEN//4].tolist()}, {int(self.words[0, SENT//4])})
        test.assertEqual({*page[:cores, 4].tolist()}, {self.end})
        test.assertEqual(int(page[0, ELSEWHERE//4]-self.words[0, ELSEWHERE//4]) & 0xffffffff, self.given)
        self.words[:] = page

    def turn(self, matrix):
        k, ring = self.next, self.ring
        assert self.matrices[k] is matrix
        (size, number), (before, first, taken) = ring.blocks[k], ring.places[k]
        tiles, (high, columns) = self.cards.made[matrix.runs[0].matrices[0].buffer_address()][0], matrix.runs[0].piece
        whole, at = ring.size//size*size, first
        for b in range(number+(ring.more if k+1 == len(self.matrices) else 0)):
            for c in range(ring.cores):
                self.image[c, HEAD+at:][:size] = tiles[b*high:(b+1)*high, c*columns:(c+1)*columns].reshape(-1) if b < number else 0
            at = (at+size) % whole
        self.words[:, SENT//4] += np.uint32(taken//UNIT)
        self.cards.fill(self.l1, self.image.view('<u4'))
        base, ring.next = ring.space.buffer_address(), k
        turn = ring.turn(self.holds[k])
        self.next, self.given, self.end = (k+1) % len(self.matrices), ring.cores*(turn.owed+taken//UNIT-turn.hold), base+at
        return turn
