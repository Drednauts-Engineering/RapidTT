"""The program of a product with many rows, for matrix.py: x and y are in tiles of 32 x 32, interleaved in GDDR. kernels/nn_chunk.hpp says how it works.

A core holds a few columns of the weights and x goes by. For a long product it can take the columns in strips and keep the running sums in L1.
All additions are on the FPU and there is one rounding, as in a step (dense.py).
"""
from dataclasses import dataclass, replace
from functools import cache
from itertools import accumulate, product as product_of

from .dense import ACTS, operands, phases
from .launch import Launch
from .weights import TILE_BYTES

STAGE, RUN = 4, 52                  # runs of x that a root has room for, besides those that it gives to the cores, and the tiles of a run
SLOTS = 3, 4, 6, 8                  # pieces of x that a core can have room for
GROUPS = 2, 3, 5                    # that the cores can be: of 54, 32 or 21 that compute
PHASES = {'LoFi': 1, 'HiFi2': 2, 'HiFi3': 3, 'HiFi4': 4}
# Clocks, fitted to 1,174 ways to divide 66 products of the models (tests/test_nn_chunk.py: Speed.test_ways). All products of a chunk of a model take 3 % longer
# with this plan than with the best of those, in the mean of 16 chunks, and 13 % at most, where the chunk has 512 rows. A product of tiles takes 16 for each
# phase and OVER, and each piece of x PIECE. READ: until a run of x is at the root, for each row and for each tile of 1,088 bytes. GIVE: for each such tile
# until a piece is at the cores, and BUSY more while weights are on their way, too. LATE: from the moment when the last core has used a piece until the root
# sends the one that comes in its place. TURN: until the next rows are in DST; OUT and ACT: for each tile that the packer and the activation make before that.
# If the packer has half of DST they do it meanwhile. RATES: bytes of weights that all cores get in a clock, for so many groups. LAST: how much longer the last
# core waits for them. HOP: for a byte of them from one group to the next. BLOCK: so much of the time that a block of them is used goes by until it has all
# come. START: of the program
OVER, PIECE, READ, GIVE, BUSY, LATE, TURN, OUT, ACT = .59, 60, (400, 23), 36.65, 15, 1076, 322, 691, 876
RATES, LAST, HOP, BLOCK, START = {2: 314, 3: 383, 5: 205}, 1.02, .04, .77, 9000
PACE = 340                          # bytes of weights in a clock that all cores ask for


@dataclass(frozen=True)
class Plan:
    """What a core does of a product: `cores` of each group have `columns` of weights in a pass, and `rows` of x are in DST at once. Matrices of
    several formats have cores of their own beside each other. x goes by all of them, so they have the same rows, passes and block."""
    columns: int
    rows: int
    cores: int
    passes: int
    block: int                      # inputs of a piece of x
    hold: int                       # pieces of weights, of `block` inputs, that a core has room for: all of a pass, and some of the next one
    clocks: int                     # that the whole program takes, about
    slots: int = 3                  # pieces of x that it has room for
    split: bool = False             # DST has two halves, one for the FPU and one for the packer. Then there are up to 4 of its tiles in use, and not 8
    groups: int = 2                 # of cores, whole rows of the grid. Each has as many rows of x
    strips: int = 1                 # inputs in so many parts. Between these the sums stay in L1, in FP32

    def joined(self, inputs):
        """Pieces that a root reads together: as many as make up to RUN inputs of a row of tiles."""
        return max(n for n in range(1, max(1, RUN//self.block)+1) if inputs//self.block % n == 0) if self.rows == 1 else 1


def ways(rows, inputs, matrices, act, tile, grid, room, tile_y=1088):
    """All that there is room for: a Plan for each of the matrices, with the clocks that the product takes, about. rows: tiles of x, below each other.
    matrices: (columns, bytes of a tile, fidelity) of those side by side. tile: bytes of one of x. grid: the cores of a card, beside and below each other.
    room: bytes of L1 for the buffers of a core. tile_y: bytes of a tile of y."""
    pair, whole, pieces = operands(act), tile/1088, [n for n in range(1, min(inputs, 32)+1) if inputs % n == 0]
    # Glimmer with the rows of a chunk divided among the cards. Down in four columns takes x only once. For gate and up a strip
    # is half a pass, so the next weights can come while these are still in use. Room for two strips, four pieces of x and all sums.
    if tile == tile_y == 1088 and grid[0]*(grid[1]//2) > 52:
        us = None
        if (inputs, matrices, act) == (624, ((208, TILE_BYTES['bfp4'], 'LoFi'),), None):
            us = {16: 306, 30: 533, 60: 1055}.get(rows)
        if (rows, inputs, matrices, act) == (16, 208, ((1248, TILE_BYTES['bfp4'], 'LoFi'),), 'swiglu'):
            us = 565
        if us and 2*104*4*TILE_BYTES['bfp4']+4*26*tile+rows//2*4*4096+2*(4//pair)*tile_y <= room:
            yield (Plan(4, 1, 52, 6 if act else 1, 26, 8, us*1350, slots=4, split=True, strips=inputs//104),)
    for groups, split, high in product_of(GROUPS, (False, True), range(1, 8//pair+1)):
        turns = -(-rows//(groups*high))                 # if they do not come out even, the last rows of the last group are nothing
        for wide in product_of(*(range(pair, min(c, (4 if split else 8)//high)+1, pair) for c, _, _ in matrices)):
            # So many passes that there are cores for all. The first core of a group is its root
            passes = next((n for n in range(1, 1+max(-(-c//w) for (c, _, _), w in zip(matrices, wide)))
                           if sum(-(-c//(w*n)) for (c, _, _), w in zip(matrices, wide)) < grid[0]*(grid[1]//groups)), 0)
            if not passes:
                continue
            cores = [-(-c//(w*passes)) for (c, _, _), w in zip(matrices, wide)]
            slowest, outs = max(w*(16*PHASES[fidelity]+OVER) for w, (_, _, fidelity) in zip(wide, matrices)), high*max(wide)//pair
            load = sum(n*inputs*w*size for n, w, (_, size, _) in zip(cores, wide, matrices))/RATES[groups]  # of a pass
            packs = outs*(OUT+(ACT if act else 0))
            for block, slots in product_of(pieces, SLOTS):
                tiles, blocks = high*block, inputs//block
                if tiles < 8 and block < pieces[-1]:            # what a piece costs whatever its size is not among the clocks
                    continue
                holds = [min(2*blocks if passes > 1 else blocks, (room-slots*tiles*tile-2*outs*4096)//(block*w*b)) for w, (_, b, _) in zip(wide, matrices)]
                q = Plan(0, high, 0, passes, block, min(holds), 0, slots, split, groups)
                if (slots+STAGE*q.joined(inputs))*tiles*tile > room or q.hold < blocks:
                    continue
                core, read = tiles*slowest+PIECE, READ[0]*high/q.joined(inputs)+READ[1]*whole*tiles
                work = max(blocks*core, packs)+TURN if split else blocks*core+packs+TURN
                # A piece of x comes when the last core has done with the one in its place. Then it has as long as the others last
                turn, slow = (max(work, blocks*max(give, read, (core+LATE+give)/slots)) for give in (GIVE*whole*tiles, (GIVE+BUSY)*whole*tiles))
                # The weights come while the first rows go over them, and those of the next pass as soon as there is room. When the last block of them is
                # there it goes to the other groups, and then its piece of x is multiplied
                more, later = (groups-1)*HOP*block*max(w*b for w, (_, b, _) in zip(wide, matrices))+BLOCK*turn/blocks, load*(2-q.hold/blocks)
                waits = max(0, load+more-turns*turn, later and later+more-min(turns, 2)*turn)+min(turns, load/turn)*(slow-turn)
                waits = max(0, LAST*load+more-turn)+(passes-1)*waits
                clocks = int(passes*turns*turn+waits+START)
                yield tuple(replace(q, columns=w, cores=n, hold=hold, clocks=clocks) for w, n, hold in zip(wide, cores, holds))


@cache
def plan(rows, inputs, matrices, act, tile, grid, room, tile_y=1088):
    """The one of the ways() that should take the least time."""
    best = min(ways(rows, inputs, matrices, act, tile, grid, room, tile_y), key=lambda way: way[0].clocks, default=None)
    if not best:
        raise ValueError(f'{room} bytes of L1 are too few for a product of a chunk with {inputs} inputs: {matrices}')
    return best


def product(net, xs, fidelity, out='bf16', room=1 << 20, how=None, only=None):
    """net: a matrix.Matrix. xs: [1, 1, rows, inputs] for each of its rows of blocks, in BF16 or BFP8, all of the inputs or those of the card. fidelity: of
    the FPU, for each format of weights. room: bytes of L1 for the buffers. Returns [1, 1, rows, net.width] in `out`: bf16, bfp8 or fp32, with zeros where
    no block is. how: Plans, one for each of net.runs. only: the number of one row of blocks, if a run has a tensor for each. Then the sum of this
    one comes, without net.act."""
    cards, tt, runs, parts, act = net.cards, net.cards.tt, net.runs, net.parts, net.act
    if only is not None:
        runs = [r._replace(formats=r.formats[only:only+1], rows=r.rows[only:only+1], matrices=r.matrices[only:only+1]) for r in runs]
        parts, act = [parts[only]], None
    rows, width, p = -(-xs[0].shape[-2]//32), net.width//32, Launch(cards)
    formats = dict(bf16=(tt.bfloat16, 2048), bfp8=(tt.bfloat8_b, 1088), fp32=(tt.float32, 4096))
    (x_format, (_, tile)), = {(name, f) for name, f in formats.items() for x in xs if x.dtype == f[0]}
    y = tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((1, 1, xs[0].shape[-2], net.width)), formats[out][0], tt.TILE_LAYOUT), cards.mesh)
    # Where the columns of each run begin in y. The last one has those behind it, too, for which there are no weights: zeros
    starts, inputs = [run.at for run in runs], sum(runs[0].rows)
    spans = [end-at for at, end in zip(starts, (*starts[1:], width))]
    loops, skips = zip(*(phases(fidelity[f], f) for (f, *_) in (run.formats for run in runs)))
    kinds = [(TILE_BYTES[run.formats[0]], loop) for run, loop in zip(runs, loops)]
    plans = how or plan(rows, inputs, tuple((n*operands(act), *kind) for n, kind in zip(spans, kinds)), act, tile, (cards.grid.x, cards.grid.y), room,
                        formats[out][1])
    one, workers = plans[0], sum(q.cores for q in plans)
    group, joined = cards.grid.x*(cards.grid.y//one.groups), one.joined(inputs)
    roots = [n*group for n in range(one.groups)]
    p.buffer(0, range(one.groups*group), x_format, one.slots*one.rows*one.block)
    p.buffer(2, roots, x_format, STAGE*joined*one.rows*one.block)
    for _ in range(3+one.slots):
        p.semaphore()
    # The part of x that a card takes: a number of parts for so many cards, 0 if x has no more than that
    whole = [n if n > 1 and x.shape[-1] > 32*(n-1)*r else 0 for x, r, n in zip(xs, runs[0].rows, parts)]
    lines = [w for x in (*xs, xs[-1])[:2] for w in (x.buffer_address(), -(-x.shape[-1]//32))]
    shape = dict(inputs=inputs, block=one.block, rows=one.rows, turns=-(-rows//(one.groups*one.rows)), passes=one.passes, groups=one.groups, group=group,
                 slots=one.slots, tall=rows, split=one.split)
    if one.strips > 1:
        shape.update(strips=one.strips)
    for noc in (0, 1):
        p.move('nn_chunk_root', roots, noc, common=[*lines, cards.number.buffer_address()], tile_x=tile, inputs0=runs[0].rows[0], stage=STAGE, joined=joined,
               parts0=whole[0], parts1=whole[-1], cards=cards.n, workers=workers, **shape)
    # All weights of a pass come in this time. Each core asks for a block of them after the other
    pace = sum(q.cores*q.columns*size for q, (size, _) in zip(plans, kinds))*one.block//PACE
    for run, q, first, at, many, (size, loop), skip in zip(runs, plans, accumulate((q.cores for q in plans), initial=0), starts, spans, kinds, skips):
        cores = [root+1+first+i for root in roots for i in range(q.cores)]
        p.buffer(1, cores, run.formats[0], q.hold*one.block*q.columns)
        p.buffer(16, cores, 'float32' if out == 'fp32' else out, 2*q.rows*(q.columns//operands(act)), page=formats[out][1])
        if q.strips > 1:
            p.buffer(3, cores, 'fp32', shape['turns']*q.rows*q.columns)
        (high, wide), sheet = run.piece, run.matrices[0].shape
        mine = dict(shape, columns=q.columns, act=ACTS[act], share=q.cores, first=first, hold=q.hold, width=wide, deep=net.deep)
        for noc in (0, 1):
            p.move('nn_chunk_io', cores, noc, common=[run.matrices[0].buffer_address(), y.buffer_address(), width, at, many], tile_w=size,
                   tile_y=formats[out][1], high=high, span=sheet[-1]//32//wide, stored=-(-sheet[-2]//32), folds=run.folds,
                   pace=pace, **mine)
        p.compute('nn_chunk_compute', cores, fidelity=loop, skip=skip, full=not one.split, precise=out == 'bfp8', exact=(3,) if q.strips > 1 else (), **mine)
    p.run(*xs, *(run.matrices[0] for run in runs), y)
    return y
