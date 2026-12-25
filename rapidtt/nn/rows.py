"""What a step or a chunk computes, known to every core, and where its activations are.

A row is one token at one position of a sequence. The sequence has a slot, where every part of the model keeps what it remembers of
it. A step has up to 32 rows of any sequences. Those of one sequence stand together and their positions follow each other: a run.
The next step of the slot goes on behind any of these rows, and the rows behind that one are forgotten. Nobody has to tell the parts:
they compare the positions with what they have. Position 0 starts a new sequence. A chunk is one long run from a multiple of 32 on.

Between two parts of a step the activations are a line: [1, 1, tile, width] in BF16 in the L1 of the first cores, counted row by
row. A step of up to 8 rows has tiles of 8 x 32. A chunk is [1, 1, most, width] in 32 x 32 tiles, interleaved in DRAM.
"""
from collections import namedtuple
from struct import Struct

import numpy as np

NONE = 0xffffffff                   # position of a row that is not there
FIELDS = 'token', 'position', 'slot', 'first'       # of every row of a step. first: the first row of its run
STEP = 32                           # rows of a step at most
SAID = 16                           # words that every host has for the others in a step: a page that an operation can copy as it is
# Rows of one sequence, at the positions start, start+1...
#   text    all its tokens from position 0 on, for what depends on those before. The tokens of images have the IDs of images.py there.
#           None for the row of a draft
#   turn    where the rows are for a RoPE that sees images, [3, rows] (turns.py), if the Net wants to know
#   after   of a chunk: the token behind its last row
#   given   of a chunk: rows of embeddings from the host, BF16 bits [n, hidden]. In `tokens`, and as `after`, vocab+i is row i of them
#   heat    of a step: 1/T, if tokens are drawn from its rows at the temperature T (draw.py)
#   again   of a chunk: so many of its first rows the slot has already (Net.grain). They are computed for the others, and nothing is written for them
Run = namedtuple('Run', 'slot start tokens text turn after given heat again', defaults=(None,)*5+(0,))


class Rows:
    """Up to `most` rows. The table is in the L1 of all cores, at the same address. In words: the number of rows, that of runs, slot and
    position of the first row. For a chunk then Run.again. For a step the FIELDS, each [most], `more` words of every row that the model wants
    to have there, [most, more], the heat of every row in FP32, [most], and what this host has for the others, the only words that are not the
    same on all cards.

    turns: a RoPE that sees images needs one more word for every row, 'turn', behind the FIELDS. A step has no rows of images.

    Of a chunk these are tensors:
        token   uint32 [1, most]
        turn    uint32 [1, 3, most], if there are turns: time, row and column
        given   BF16 [1, most+1, given] in rows, if `given` is not 0: Run.given"""
    def __init__(self, cards, most, more=0, turns=False, given=0):
        tt = cards.tt
        self.cards, self.most, self.chunk, self.tile = cards, most, most > STEP, 8 if most <= 8 else 32
        self.at = {} if self.chunk else {name: 4+i*most for i, name in enumerate((*FIELDS, *['turn']*turns, 'more'))}
        words = 16
        if not self.chunk:
            self.at['heat'] = self.at['more']+most*more
            self.at['said'] = -(-(self.at['heat']+most)//16)*16
            words = self.at['said']+SAID
            self.fields, self.heats = Struct(f'<{self.at["more"]}I'), Struct(f'<{most}f')
        self.words, self.letter = np.zeros(words, '<u4'), cards.mail.letter(words)
        self.table = self.letter.table

        def tensor(shape, format, kind):
            return cards.put(np.zeros(shape, kind), format, layout=tt.ROW_MAJOR_LAYOUT) if self.chunk and all(shape) else None
        self.token = tensor((1, most), tt.uint32, '<u4')
        self.turn = tensor((1, 3*turns, most), tt.uint32, '<u4')
        self.given = tensor((1, most+1, given), tt.bfloat16, 'f')

    def write(self, runs, more=None):
        """The words of the table. The cards see them behind post()."""
        self.runs, w, n = runs, self.words, sum(len(run.tokens) for run in runs)
        if n > self.most or self.chunk and (len(runs) != 1 or runs[0].start % 32):
            raise ValueError(f'{n} rows in {len(runs)} runs: not for a program of {self.most} rows')
        if self.chunk:
            w[:5] = n, 1, runs[0].slot, runs[0].start, runs[0].again
            return w
        # The cards wait for this. Lists take less time than slices of arrays.
        token, position, slot, first, turn, heat = [], [], [], [], [], []
        for run in runs:
            rows = len(run.tokens)
            first += [len(token)]*rows
            token.extend(run.tokens)
            position.extend(range(run.start, run.start+rows))
            slot += [run.slot]*rows
            heat += [run.heat or 0.]*rows
            if 'turn' in self.at:
                turn.extend(run.turn[0])
        none = [0]*(self.most-n)
        self.fields.pack_into(w, 0, n, len(runs), runs[0].slot, runs[0].start, *token, *none, *position, *[NONE]*len(none), *slot, *none, *first, *none,
                              *turn, *none*('turn' in self.at))
        self.heats.pack_into(w, 4*self.at['heat'], *heat, *none)
        given = w[self.at['more']:self.at['heat']]
        size = np.size(more) if more is not None else 0
        given[size:] = 0
        if size:
            given[:size] = np.ascontiguousarray(more).view('<u4').ravel()
        return w

    def send(self, runs, more=None, said=()):
        """Before a step that was not recorded."""
        self.write(runs, more)
        self.post(said)
        self.land()

    def land(self):
        """An operation, the first one of a step: every core gets the table of the last post()."""
        self.letter.land()

    def post(self, said=()):
        """The next step has what write() has made, and said: SAID words or fewer."""
        if len(said):
            self.words[self.at['said']:][:len(said)] = said
        self.letter.write(self.words)
        if self.chunk:
            run, = self.runs
            for tensor, values, kind in (self.token, run.tokens, '<u4'), (self.turn, run.turn, '<u4'), (self.given, run.given, '<u2'):
                if tensor is not None and values is not None:
                    a = np.zeros(tuple(tensor.shape), kind)
                    a[(0, *map(slice, np.shape(values)))] = values
                    self.cards.fill(tensor, a)

    def tensor(self, field):
        """A field of a step for the operations of TT-NN: uint32 [1, most] in rows."""
        tt, at = self.cards.tt, self.at[field]
        return tt.slice(self.table, [0, at], [1, at+(SAID if field == 'said' else self.most)], memory_config=tt.DRAM_MEMORY_CONFIG)

    def heard(self):
        """What each host has said: uint32 [hosts, SAID] in rows, on all cards."""
        return self.cards.tt.all_gather(self.tensor('said'), dim=0, cluster_axis=0)


def everywhere(cards, words, table=None):
    """The same words in the L1 of all cores, at one address: a new table of so many words, or other values for one."""
    tt, (x, y) = cards.tt, (cards.grid.x, cards.grid.y)
    if table is not None:
        return cards.fill(table, np.broadcast_to(words, (x*y, len(words))))
    memory = tt.create_sharded_memory_config((x*y, words), tt.CoreGrid(y=y, x=x), tt.ShardStrategy.HEIGHT,
                                             orientation=tt.ShardOrientation.ROW_MAJOR)
    return cards.put(np.zeros((x*y, words), '<u4'), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT, memory=memory)


def line(cards, width, tile=32):
    """The memory of a line: as many tiles on each core as it takes for all of them to find a place, the same number on each. On the last
    core there can be room behind the end. Whoever writes a line leaves zeros in it."""
    tt, x, tiles = cards.tt, cards.grid.x, -(-width//32)
    each = -(-tiles//(x*cards.grid.y))
    full, rest = divmod(-(-tiles//each), x)
    ranges = [tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(x-1, full-1))] if full else []
    ranges += [tt.CoreRange(tt.CoreCoord(0, full), tt.CoreCoord(rest-1, full))] if rest else []
    spec = tt.ShardSpec(tt.CoreRangeSet(ranges), (tile, 32*each), tt.ShardOrientation.ROW_MAJOR)
    return tt.MemoryConfig(tt.TensorMemoryLayout.WIDTH_SHARDED, tt.BufferType.L1, spec)
