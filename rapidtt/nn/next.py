"""What a draft block needs that proposes the next token from the last rows of the trunk (multi-token prediction)."""
from copy import copy

from .launch import Launch
from .rows import STEP, line

RING = 2*STEP                           # rows that a slot keeps


def follow(rows, by, tokens=None):
    """rows (rows.Rows) of a step `by` positions further on: a new table, which the cards make. tokens: uint32 [1, 1, rows, 1] in rows, those
    that they have there. A row that would stand before the start is not there."""
    tt, p, after = rows.cards.tt, Launch(rows.cards), copy(rows)
    after.table = tt.allocate_tensor_on_device(rows.table.spec, rows.cards.mesh)
    p.buffer(0, [0], 'uint32', 1, page=64*rows.most)
    p.move('nn_follow', [0], common=[rows.table.buffer_address(), after.table.buffer_address(), by, tokens.buffer_address() if tokens else 0],
           rows=rows.most, words=len(rows.words), position=rows.at['position'], token=rows.at['token'], turn=rows.at.get('turn', 0),
           last=p.all[-1])
    p.run(rows.table, *([tokens] if tokens else []), after.table)
    return after


class Before:
    """The row before every row of a step: its neighbour, or what the step before has left, or the chunk. A slot keeps its last rows, so it can go on
    behind any row of a step, or behind any of the last tile of a chunk, or of the tile before."""
    def __init__(self, cards, width, state, name):
        """name: of the plane that keeps them."""
        tt, self.cards, self.width = cards.tt, cards, width
        spec = tt.TensorSpec(tt.Shape((state.slots*(width//32), RING*32)), tt.bfloat16, tt.ROW_MAJOR_LAYOUT, buffer_type=tt.BufferType.DRAM)
        self.ring = state.keep(name, tt.allocate_tensor_on_device(spec, cards.mesh))

    def step(self, x, rows):
        """x: the line of all rows of a step. Returns the line of those before them. Zeros where there is none."""
        return self._line(x, rows)

    def last(self, rows):
        """The same for rows that are not computed yet: their sequences end before them."""
        return self._line(None, rows)

    def _line(self, x, rows):
        tt, p, memory = self.cards.tt, Launch(self.cards), line(self.cards, self.width, rows.tile)
        spec = tt.TensorSpec(tt.Shape((1, 1, rows.tile, self.width)), tt.bfloat16, tt.TILE_LAYOUT, memory, tt.Tile((rows.tile, 32)))
        y, each = tt.allocate_tensor_on_device(spec, self.cards.mesh), memory.shard_spec.shape[1]//32
        cores = range(self.width//32//each)
        if x is not None:
            p.shard(0, x)
        p.shard(16, y)
        p.buffer(1, cores, 'uint32', 1, page=64*rows.most*each)
        p.move('nn_before', cores, common=[self.ring.buffer_address(), rows.table.buffer_address()], chunk=0, alone=x is None, rows=rows.most,
               height=rows.tile, each=each, columns=self.width//32, ring=RING, **{k: rows.at[k] for k in ('position', 'slot', 'first')})
        p.run(*([] if x is None else [x]), rows.table, self.ring, y)
        return y

    def chunk(self, x, rows):
        """x: the rows of a chunk."""
        p, columns = Launch(self.cards), self.width//32
        each = -(-columns//len(p.all))
        cores = range(-(-columns//each))
        p.buffer(1, cores, 'uint32', 1, page=2*2048+33*64)
        p.move('nn_before', cores, common=[self.ring.buffer_address(), rows.table.buffer_address(), x.buffer_address()], chunk=1, columns=columns,
               each=each, ring=RING)
        p.run(x, rows.table, self.ring)
