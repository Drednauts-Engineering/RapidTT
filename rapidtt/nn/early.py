"""What the experts of a block read before its mixer has written: the table of their router, and their input, a product with the same line.

The cores of both make up a rectangle: the last core and the root of the router send them the line while they read the matrices.
Part of the mixer can run beside them on the other cores (launch.together).

    early = Early(cards, weights, 'layers.3.mlp', router)
    with together(cards):
        ...                                             # some program before that
        early.expect(rows)                              # the memory brings the matrices meanwhile, if it can (push.py)
    chosen, z = early.step(x, rows, experts)            # x, z: lines
"""
import math

from .cards import FORMATS
from .dense import FIDELITY, GIVEN
from .launch import Apart, Launch, together
from .moe import PAGE, SLOW, TILE, Parts, by_columns, empty_line, empty_table, free
from .push import ask
from .weights import TILE_BYTES


class Into:
    """A product with a narrow matrix [inputs, outputs]: each core computes one tile of the line that comes out (kernels/nn_column.hpp). streams: if it can be, each card computes only
    its own part of the outputs, and what comes out are moe.Parts behind the line of these Streams."""
    def __init__(self, cards, weights, name, streams=None):
        matrix, self.format = weights.tiles(name), weights.format(name)
        self.cards, (self.inputs, self.width) = cards, matrix.shape[:2]
        self.streams = streams if streams and Parts.fit(cards, self.width, streams) else None
        parts = cards.n if self.streams else 1
        self.outputs = self.width//parts                # of a card
        if self.inputs % PAGE or self.outputs > cards.grid.x*cards.grid.y:
            raise ValueError(f'{name}: no kernel for {self.inputs} x {self.width} tiles')
        self.matrix = by_columns(cards, matrix, parts)

    def room(self, tile):
        """Memory for what comes out, with so many rows"""
        return Parts.of(self.cards, self.width, self.streams, tile) if self.streams else empty_line(self.cards, TILE*self.width, tile)

    def step(self, x, apart, told=(), later=0, *, cast=False, area=None):
        """The first ones of the cores `apart` do it. told: Ahead.wake(). later: clocks until they read the matrix. area: where the memory has brought it"""
        tt, cards, p, tile, size = self.cards.tt, self.cards, Launch(self.cards), x.shape[-2], TILE_BYTES[self.format]
        y, used = self.room(tile), apart.cores[:self.outputs]
        if not cast:                                    # otherwise Router.step gives the whole rectangle the same buffer
            p.buffer(0, used, 'bf16', self.inputs, tile=(tile, TILE))
        # The two movers hand over the halves of the same pages. So each has a buffer of its own, in the same memory.
        p.buffers.append(tt.CBDescriptor(self.inputs*size, p.cores(used), [tt.CBFormatDescriptor(i, getattr(tt, FORMATS[self.format]), size)
                                                                          for i in (1, 2)]))
        if area:
            p.buffers[-1].set_buffer_from_cb(tt.cb_descriptor_from_sharded_tensor(1, area))
        p.buffer(16, used, 'bf16', 1, tile=(tile, TILE))
        each = x.memory_config().shard_spec.shape[1]//TILE
        matrix = cards.ahead.mail.flag.buffer_address()+4 if area else self.matrix.buffer_address()
        if self.streams:                                # the second one says which card this is
            memory, to, where = y.memory, [y.memory.buffer_address(), cards.exchange.area.buffer_address()], y.constants()
        else:
            memory, to, where = y, [y.buffer_address()], dict(each_out=y.memory_config().shard_spec.shape[1]//TILE)
        for noc in 0, 1:
            p.move('nn_column_io', used, noc, common=[x.buffer_address(), matrix, *to, *told], told=len(told)//3, inputs=self.inputs, brought=bool(area),
                   outputs=self.outputs, later=later, page=PAGE*size, bytes=64*tile, each=each, cast=cast, **where, **apart.constants())
        # The longer steps used to go through dense.product: keep the same fidelity and order of the products.
        p.compute('nn_column_compute', used, inputs=self.inputs, tall=tile, fidelity=FIDELITY if tile > 8 else 'HiFi4')
        p.run(x, area or self.matrix, memory)
        return y


class Early:
    area = apart = None             # where the memory brings the matrices of the next step(), once that is asked for, and its cores

    def __init__(self, cards, weights, name, router, streams=None):
        """streams: of Into. If step() returns moe.Parts the experts need Streams.pass_on(beside=these) before them."""
        self.cards, self.router, self.into = cards, router, Into(cards, weights, name+'.into', streams)

    @property
    def part(self):
        """Of the two matrices a card has this part"""
        columns = self.router.shape.experts//TILE
        return (columns+self.into.outputs)/(columns+self.into.width)

    def expect(self, rows, others=0, behind=None):
        """The memory brings the matrices of the next step() before that, if it can. This is a kernel on the last core, beside a program that leaves it alone (push.ask).
        others: as for cores(). behind: the last product before the step(), a Matrix, whose weights come first"""
        # Without others the cores that read stand in a column more (Apart.beside). These do not read, and both products make up a rectangle.
        cards, into, columns, apart = self.cards, self.into, self.router.shape.experts//TILE, self.cores(rows, others or 1)
        size, mail = TILE_BYTES[into.format]*into.inputs, cards.ahead and cards.ahead.mail
        fits = (into.format, self.router.format, into.inputs) == ('bfp8', 'bfp8', 12*PAGE) and not self.router.shape.shared and columns+into.outputs <= 42
        if not mail or not fits or not apart or free(cards) < 2*size:
            return
        self.area, self.apart, wide = empty_table(cards, size//4), apart, cards.grid.x
        cores = [cards.mesh.worker_core_from_logical_core(cards.tt.CoreCoord(i % wide, i//wide)) for i in (*apart.cores[self.before(apart, rows):][:columns], *apart.cores[:into.outputs])]
        where = [xy.y << 6 | xy.x for xy in cores]                      # NOC_XY_ENCODING on NoC 0
        pairs = [a | b << 16 for a, b in zip(where[::2], [*where[1::2], 0])]
        matrices = self.router.matrix, into.matrix
        ask(cards, [2+16*cards.ahead.needed(behind), len(where), self.area.buffer_address(), mail.flag.buffer_address()+4, *(m.buffer_address() for m in matrices), columns, *pairs], *matrices, self.area)

    def before(self, apart, rows):
        """So many of these cores come before those of the router: one for each output, and some that have nothing to do, if there is room for them. Then both products fill
        a rectangle, and get their kernels at once (Apart.filled)."""
        outputs, last = self.into.outputs, self.router.shape.experts//TILE+self.router.shape.shared
        more = apart.filled(outputs+last)-outputs-last
        return outputs+more*(outputs+more+self.router.cores(rows) < len(apart.cores))       # the last core is that of the sender

    def cores(self, rows, others=0):
        """Those that it works on in a step. others: so many that something else has, a block of them. None if there are too few."""
        count, grid = self.into.outputs+self.router.cores(rows)+1, self.cards.grid        # the last core sends x on NoC 0
        return Apart.beside(count, others, grid.x*grid.y, grid.x)

    def spare(self, rows):
        """How many cores stand in the columns of the grid that cores() leaves to others"""
        grid = self.cards.grid
        return max(0, grid.x-math.ceil((self.into.outputs+self.router.cores(rows)+1)/grid.y))*grid.y

    def step(self, x, rows, experts, apart=None, beside=()):
        """apart: of cores(). beside: the cores that something else has in the same program. Returns the table, the input, and what the kernels on these cores
        have to tell the memory when they have read what they need (Ahead.wake)."""
        (area, there), self.area, self.apart = (self.area, self.apart), None, None
        apart, into, ahead = there or apart or self.cores(rows), self.into, self.cards.ahead
        with together(self.cards):
            idle, before = Launch(self.cards), self.before(apart, rows)
            alike = area and rows.tile == 8                 # with 32 rows the two products have different fidelities
            used = [*apart.cores[:before if alike else into.outputs], *apart.cores[before:][:self.router.cores(rows)]]
            of_both = [*self.router.busy(used, rows), apart.cores[-1], *beside]
            read = 0 if area else TILE_BYTES[into.format]*into.inputs*(into.outputs+self.router.cores(rows))
            told = ahead.wake(idle, rows, of_both, 0, once=read//SLOW) if ahead else []
            if idle.kernels:
                idle.run(rows.table, rows.table)
            # Nobody waits for the input before the experts, but behind the matrix of the router the choice has yet to be made. So that comes first
            if alike:
                y = into.room(rows.tile)
                return self.router.step(x, rows, experts, apart, before, told, area=area, input=y, outputs=into.outputs), y, told
            later = 0 if area else TILE_BYTES[self.router.format]*into.inputs*(self.router.cores(rows)-rows.most-1)//GIVEN
            return self.router.step(x, rows, experts, apart, before, told, area=area), into.step(x, apart, told, later, cast=True, area=area), told
