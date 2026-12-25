"""What the host needs of the logits of a step to draw tokens from them, so that it does not have to read them all.

    rest = room(cards, y)                                   # before anything is recorded
    told = tell(cards, y, rows, words, vocabulary, rest)    # in a step
    Told(...).draw(i, options, u)                           # on the host: the token that the random number u draws from row i, or None

y is the line with the logits (rows.py), in FP32. The host gets the words that are likely enough, `MOST` at most from every core, and what all words
weigh together (kernels/nn_draw.hpp): 7 KB for a row, not 400. Nearly always this says which token it is (native/sampler.cpp,
rapid_sample_told). If not, all logits are there, in `rest`.
"""
import ctypes

import numpy as np

from ..host_sampler import GREEDY, told_library
from .launch import Launch

MOST, TOLD = 13, 16                 # words that a core names, numbers of 32 bits that it says about a row
REACH = 7                           # the least likely of them is e^7 times less likely than the first
COLD = 1e4                          # heat of a row of which only the first word matters
SLOT = 128                          # bytes of nn_draw_io.cpp for a number of every row
NOTHING = -1                        # in place of a token


def shape(y):
    """(rows of a tile, tiles on a core, cores) of a line."""
    shard = y.memory_config().shard_spec
    return shard.shape[0], shard.shape[1]//32, shard.grid.num_cores()


def room(cards, y):
    """For all logits: uint32 [1, 1, tiles, a tile of the line], the bits of FP32 as they are. From host to host TT-NN takes no pages of 64 KB."""
    tt, (tall, each, cores) = cards.tt, shape(y)
    spec = tt.TensorSpec(tt.Shape((1, 1, cores*each, tall*32)), tt.uint32, tt.ROW_MAJOR_LAYOUT, buffer_type=tt.BufferType.DRAM)
    return tt.allocate_tensor_on_device(spec, cards.mesh)


def tell(cards, y, rows, words, vocabulary, rest, cap=None):
    """y: a line whose first columns are the `words` words of this card, whole tiles. vocabulary: the words of all cards. rows: the Rows of the
    step, with the heat 1/T of each. cap: the SoftCap that the logits get behind y, if there is one. Returns uint32 [1, 1, rows of a tile,
    16*cores] in rows."""
    tt, (tall, each, cores), p = cards.tt, shape(y), Launch(cards)
    spec = tt.TensorSpec(tt.Shape((1, 1, tall, TOLD*cores)), tt.uint32, tt.ROW_MAJOR_LAYOUT, buffer_type=tt.BufferType.DRAM)
    told, here = tt.allocate_tensor_on_device(spec, cards.mesh), range(cores)
    p.shard(0, y)
    p.buffer(1, here, 'fp32', 1)
    p.buffer(2, p.all, 'uint32', 1, page=SLOT*(p.wide+-(-cores//p.wide)+2))      # core 0 writes to all of them
    p.buffer(3, here, 'uint32', 1, page=4*TOLD*tall)
    p.buffer(16, here, 'fp32', 1)
    p.buffer(17, here, 'fp32', 1)
    p.buffer(18, here, 'uint32', -(-each//32), page=4096)
    for _ in range(3):
        p.semaphore()
    form = dict(rows=tall, each=each, parts=cores, words=words//32, vocabulary=-(-vocabulary//32), reach=REACH, cap=bool(cap))
    number = cards.number.buffer_address()
    for noc in (0, 1):
        p.move('nn_draw_io', here, noc, common=[number, rows.table.buffer_address()+4*rows.at['heat'], told.buffer_address(), rest.buffer_address()],
               most=rows.most, last=len(p.all)-1, **form)
    p.compute('nn_draw_compute', here, common=[number, *([cap.scale/cap.limit, cap.limit] if cap else ())], full=True, exact=(0, 1), **form)
    p.run(y, rows.table, rest, told)
    return told


class Form(ctypes.Structure):
    _fields_ = [*((n, ctypes.c_int) for n in ('cards', 'cores', 'each', 'words')), *((n, ctypes.c_double) for n in ('reach', 'scale', 'limit')), ('order', ctypes.c_void_p)]


class Told:
    """What all cards have told about the rows of a step, where it comes down in the memory of this host."""
    def __init__(self, arrays, hosts, form, words, cap=None, order=None):
        """arrays: of tell(), one for each card of this host, [hosts, 1, rows, 16*cores]: card i has what the cards i of all hosts say.
        form: shape(y). order: a head.Order, if the words of the line do not stand in theirs."""
        (rows, each, cores), n = form, hosts*len(arrays)
        self.arrays, self.tall, self._draw = arrays, rows, told_library()
        self.at = np.array([[a.reshape(hosts, rows, -1)[h, r].ctypes.data for h in range(hosts) for a in arrays] for r in range(rows)], np.uintp)
        self.order = np.ascontiguousarray(order.words//32, 'i4') if order else None
        self.form = Form(n, cores, each, words, REACH, *((cap.scale, cap.limit) if cap else (1, 0)), self.order.ctypes.data if order else None)
        self.rows = [row.ctypes.data for row in self.at]

    def draw(self, row, options, u):
        token = self._draw(self.rows[row], self.form, options, u)
        if token >= 0:
            return token
        if token == -5:
            return None
        raise FloatingPointError(f'nonfinite logits in row {row}' if token == -1 else f'what the cards have told about row {row} makes no sense')

    def best(self, rows):
        """The most likely token of each of the first rows, or NOTHING if its logits are no numbers."""
        found = []
        for row in range(rows):
            try:
                found.append(self.draw(row, GREEDY, 0.))
            except FloatingPointError:
                found.append(NOTHING)
        return found


def row_of(part, tall, row):
    """A row of the line of a card, FP32, from what room() has: uint32 [tiles, a tile], as they are."""
    lines = part.view('<f4').reshape(-1, tall*2, 16)        # of a tile: 16 numbers of a row each, the left half in front of the right one
    return (lines[:, [row, 8+row]] if tall == 8 else lines[:, [row//16*32+row % 16, row//16*32+16+row % 16]]).reshape(-1)
