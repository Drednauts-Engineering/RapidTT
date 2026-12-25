"""The program of a product, for matrix.py: lines times matrices in GDDR give a line. kernels/nn_dense.hpp says how it works.

Every core of the output line computes its own columns, `each` tiles of them. Cores beside each other whose weights have the same formats
are a run: one matrix for each input, as wide as the run, or one for both, with the rows of the second input below those of the first. It
stands in pieces: the columns of a core and so many rows that a piece has about 8 tiles. The memory gives them at its full rate, and TT-NN
takes such a matrix as any other.

A gate and its other operand can also be on two cores beside each other, if all cores have an odd number of columns of weights. Then the right one
sends its sum to the left one, and the outputs go to the cores of the line from there. So do those of a run that has cores of its own, one or more for each
column: it begins behind the cores of the first run, and not where the line has its outputs.
"""
from collections import namedtuple
from math import prod

from .launch import FORMATS, Launch
from .weights import TILE_BYTES

ACTS = {None: 0, 'silu': 1, 'relu2': 2, 'swiglu': 3}
AHEAD = 2                           # pieces of weights that a processor has on their way
PORTION = 8                         # tiles of the input in a piece, which go to all cores together: with the first one they begin. If the weights are
                                    # there before the input, it comes in four: every further one costs .8 us, the reply of all cores among them.
STAMPED = {8: (16, 32), 32: (4, 64)}    # rows of a tile -> those in a piece that is one packet with its stamp, whatever the weights do: nobody has to answer
                                    # (kernels/nn_dense_input.hpp). And how long the input must be: first all cores remove the old stamps, for .2 us
PACKET, STAMP = 16384, 64           # bytes that a packet can have, and of a stamp
ROOM = 1330000                      # bytes of L1 for the buffers of a product: on one card, for 32 rows, it nearly takes the whole input. If more stays
BESIDE = 64 << 10                   # in L1 than norms and tables, there is less. These are for the smaller buffers
RATE, GIVEN = 500, 355              # bytes of weights in a clock that all cores ask for, more than the memory gives (490 GB/s) at any clock: the
                                    # cores have 1,350 MHz in steps, but 1,190 and less when chunks keep them busy. And those that it does give
FIDELITY = 'HiFi3'                  # the fourth phase of the FPU changes no bit of a product in BFP4, and in BFP8 it takes .003 % of the .05 % of error
# Its first core, how many, for each input the format and the rows of tiles, the tensors, one for each input, or one for all, the rows and columns of
# tiles that stand together in them, the columns being those of a core, the tile of the line where its outputs begin, and how many cores multiply for each
# column, a part of the inputs each. Those of the first part come first, and add up what the others send them
Run = namedtuple('Run', 'first cores formats rows matrices piece at folds', defaults=(1,))


def operands(act):
    """Columns of weights that make one of the output: they stand side by side."""
    return 2 if act == 'swiglu' else 1


def phases(fidelity, *formats):
    """The fidelity for weights in these formats, and if the FPU leaves out the phase for the lower bits of the weights, which BFP4 and BFP2 do not have
    (kernels/nn_fpu.hpp)."""
    return ('HiFi2', True) if {*formats} <= {'bfp2', 'bfp4'} and fidelity in ('HiFi3', 'HiFi4') else (fidelity, False)


def piece(columns, deep=False):
    """Rows and columns of tiles for a core with so many columns of weights. deep: a power of two divides the rows of most matrices."""
    high = -(-8//min(columns, 8))
    return 1 << (high-1).bit_length() if deep else high, columns


def slots(format, tall, tiles, room):
    """Pieces of weights, of so many tiles, that a processor has room for: those on their way, one in use, and the more the better until the input
    is there. For 32 rows that takes 7 us, in which the memory gives a core about 100 tiles in BFP4. room: bytes for the pieces of this format."""
    return max(AHEAD+1, min(8 if tall > 16 else 4, room//(2*tiles*TILE_BYTES[format])))


def below(runs, each, width, wide):
    """The first core of the rows of the grid that a product needs for nothing but the count of its cores: its input goes to all rows before that."""
    return (max(runs[-1].first+runs[-1].cores, width//each-1)//wide+1)*wide


def far_blocks(columns, rows, near, theirs):
    """Of the blocks of a core, a row of up to eight columns each, those of which something comes from GDDR. near, theirs: as product() has them"""
    ours, (left, _, high, _) = near[0] if near else 0, theirs
    return sum((at < left and row >= high) or (min(at+8, columns) > left and row >= ours) for at in range(0, columns, 8) for row in range(rows))


def product(cards, xs, parts, runs, each, width, act=None, best=None, deep=False, ring=None, out='bf16', near=None, split=None,
            narrow=False, pushed=None, theirs=None):
    """xs: a line for each input, all in BF16, or all in BFP8, which is half as much for the way to all cores. One line for a run with two inputs: the second
    one begins where the first one ends. parts: into how many the inputs are divided over the cards. The line has the part of this card, or all of them. runs: [Run],
    in the order of the cores. Returns a line of `width` tiles, `each` on a core, with zeros where no run is.
    best: a Best (best.py). The outputs are words then, and the best ones of every row come back instead of the line. deep: a piece has all
    rows. ring: a Turn (ahead.py), if the memory brings the weights of the first run. out: the format of the line. In fp32 it keeps the sums as
    they are. near: the first rows of a draft head that are already in L1. split: use them for two halves of the head of a step (head.py). narrow: the cores from below() on are for something else in the same program (launch.together). pushed: a Pushed (matrix.py), the first blocks
    of every core that the memory puts into its L1. theirs: (columns, tiles, rows, table): the first columns of a core are those of a draft, which has so many tiles on a card (head.Order), and so many rows of them are in its table. near is for the
    other columns then."""
    tt, n, tall, p = cards.tt, len(runs[0].rows), xs[0].shape[-2], Launch(cards)
    single, xs = len(xs) < n, [*xs, *[xs[0]]*(n-len(xs))]
    given, = {'bfp8' if x.dtype == tt.bfloat8_b else 'bf16' for x in xs}
    tile, tile_y = (TILE_BYTES[f]*tall//32 for f in (given, out))           # bytes of a tile of the lines
    rows = runs[0].rows
    total, cores = sum(rows), width//each
    portion, least = STAMPED.get(tall, (0, 0))
    stamped = bool(portion) and total >= least and portion*tile+STAMP <= PACKET
    if not stamped:
        portion = max(PORTION, -(-total//4)) if ring or pushed and pushed.all else PORTION
    of_core = [x.memory_config().shard_spec.shape[1]//32 for x in xs]       # tiles of a line on a core
    # The part of a line with all inputs that a card takes: a number of parts for so many cards, 0 if the line has no more than that.
    whole = [n if n > 1 and x.shape[-1] > 32*(n-1)*r else 0 for x, r, n in zip(xs, rows, parts)]
    last = runs[-1].first+runs[-1].cores-1              # the last core that computes
    if narrow:
        p.all = range(min(below(runs, each, width, p.wide), len(p.all)))
    root = min(last+1, len(p.all)-1)                    # a core that does not compute, if there is one
    corner = last if last < p.wide else last//p.wide*p.wide+p.wide-1
    columns = runs[0].piece[1]
    halves = columns % operands(act)                    # some pairs are on two cores
    far = [r for r in runs[1:] if (r.piece[1], r.at) != (columns, r.first*each)]        # their outputs go to the line over the NoC

    for noc in 0, 1:                                    # its pieces of the input, and their stamps
        pieces = [min(portion, total-k) for k in range(noc*portion, total, 2*portion)]
        p.buffer(noc, p.all, given, max(sum(pieces)+(-(-len(pieces)*STAMP//tile) if stamped else 0), 1), tile=(tall, 32))
        p.semaphore()
    if best:
        y = best.begin(p, tall, each, last+1)
    else:
        memory = tt.MemoryConfig(tt.TensorMemoryLayout.WIDTH_SHARDED, tt.BufferType.L1,
                                 tt.ShardSpec(p.cores(range(cores)), (tall, 32*each), tt.ShardOrientation.ROW_MAJOR))
        spec = tt.TensorSpec(tt.Shape((1, 1, tall, 32*width)), getattr(tt, FORMATS[out]), tt.TILE_LAYOUT, memory, tt.Tile((tall, 32)))
        y = tt.allocate_tensor_on_device(spec, cards.mesh)
        if halves:
            p.semaphore()
            p.buffer(16, range(last+1), out, columns//2+1, tile=(tall, 32))
            for i in 6, 17:                             # the sum that goes to the core beside this one
                p.buffer(i, range(last+1), 'fp32', 1, tile=(tall, 32))
        else:
            p.shard(16, y, [i for i in range(cores) if not any(r.first <= i < r.first+r.cores for r in far)])
        for r in far:
            p.buffer(16, range(r.first, r.first+r.cores), out, r.piece[1], tile=(tall, 32))
        folded = [r for r in runs if r.folds > 1]
        if folded:                                      # the sums of the others
            p.semaphore()
        for r in folded:
            p.buffer(6, range(r.first, r.first+r.cores), 'fp32', (r.folds-1)*r.piece[1], tile=(tall, 32))
            p.buffer(17, range(r.first+r.cores//r.folds, r.first+r.cores), 'fp32', r.piece[1], tile=(tall, 32))
    room = min(ROOM, tt.get_memory_view(cards.mesh, tt.BufferType.L1).largest_contiguous_bytes_free_per_bank-BESIDE)-total*tile       # for weights
    if best:
        room -= best.room(tall, each)
    two = [*range(n), *[None]*(2-n)]
    shape = dict(inputs=n, rows0=rows[0], rows1=sum(rows[1:]), portion=portion, stamped=stamped, order=runs[0].folds, each=each, act=ACTS[act], cards=cards.n)
    shape.update(best.constants if best else dict(k=0))
    if single:
        shape['one_line'] = True

    def of(run):
        """What its kernels have to know."""
        ones = run.cores//run.folds
        end = min((r.at for r in runs if r.at > run.at), default=width)                    # where the outputs of the next one begin
        return dict(shape, columns=run.piece[1], block=run.piece[0], folds=run.folds, first=run.first, first_ones=ones, home=run.at, far=run in far,
                    blanks=end-run.at-ones*run.piece[1] if run in far else 0)
    path = dict(tile=tile, tile_y=tile_y, lines=tall, each0=of_core[0], each1=of_core[-1], whole0=whole[0], whole1=whole[-1],
                root=root, last=corner, waiting=last+1-(root <= last), ahead=AHEAD, deep=deep)
    number, result = cards.number.buffer_address(), []
    head = [number if any(whole) or best else 0, *(0 if i is None else xs[i].buffer_address() for i in two)]
    if best:
        path.update(busy=last+1, homes=best.homes)
    if split:
        path.update(busy=(last+1)//2, split=split.draft.each)
    if near or theirs:
        path.update(near=near[0] if near else 0)
    if near:
        p.shard(7, near[1], range(last+1))
    if theirs:
        path.update(theirs=theirs[0], their_tiles=theirs[1], their_rows=theirs[2])
    if theirs and theirs[2]:
        p.shard(8, theirs[3], range(last+1))
    if best or halves or far:
        result = [*(best.table if best else []), y.buffer_address()]                        # the last arguments
    # A product that reads its weights itself tells the memory then of the room that the last one from the ring has left (ahead.py)
    ahead = cards.ahead
    told = ahead.give() if ahead and ahead.prompt and ahead.waits and not ring else []
    size = sum(prod(t.shape)//1024*TILE_BYTES[f] for r in runs[bool(ring):] for t, f in zip(r.matrices, r.formats))        # that the cores read
    if pushed:
        size -= pushed.bytes*runs[0].cores
    if split and near:
        local = (split.sources >= 0).sum(0).min()
        size -= int(local)*near[0]*each*TILE_BYTES[runs[0].formats[0]]
        path.update(args=lambda i: split.sources[i] if i <= last else ())
    if theirs:
        (left, some, high, _), sizes_ = theirs, [TILE_BYTES[f] for f in runs[0].formats]
        above = lambda n: min(n, rows[0])*sizes_[0]+max(n-rows[0], 0)*sizes_[-1]            # bytes of the first n rows of a column
        size -= some*above(high)+(last+1)*(columns-left)*above(near[0] if near else 0)
    path.update(told=len(told)//3, reading=size//GIVEN)
    for run in runs:
        first, count, formats, _, tensors, (high, columns), *_ = run
        mine, own = range(first, first+count), of(run)
        blocks = max(far_blocks(columns, total, near, theirs), 1) if theirs else -(-columns//8)*sum(-(-r//own['folds']//high) for r in rows)            # of a core
        pieces = [slots(f, tall, high*min(columns, 8), room//n) for f in formats]
        sizes, places = ([0 if i is None else some[i] for i in two] for some in ([TILE_BYTES[f] for f in formats], pieces))
        addresses, brought = [t.buffer_address() for t in tensors]*(n//len(tensors)), ring if first == 0 else None
        stored = [-(-t.shape[-2]//32) for t in tensors]     # rows of tiles. A deep one can have more than are used
        if brought:                                     # a buffer of one block, and the kernels put it over the ring
            stored[0] += ring.more*high
            p.buffer(2, mine, formats[0], high*columns)
        for i, format in enumerate(() if brought else formats):
            for side in (0, 1):
                p.buffer(2+2*i+side, mine, format, pieces[i]*high*min(columns, 8))
        place, others, there = *((dict(ring=ring.size), ring.args) if brought else ({}, told)), {}
        if pushed and first == 0:                       # their first blocks come from there, the others from GDDR
            there, others, blocks = dict(brought=pushed.blocks), [*told, pushed.area.buffer_address(), pushed.flag], max(blocks-pushed.blocks, 1)
        # A processor asks for one of its blocks after the other at such a pace that all cores are done at the same time.
        for noc in (0, 1):
            p.move('nn_dense_io', mine, noc, common=[*head, *addresses, *others, *result], **own, **path, computes=1, one=len(tensors) < n,
                   span=count, pace=2*size//(RATE*blocks), size0=sizes[0], size1=sizes[1], slots0=places[0], slots1=places[1],
                   stored0=stored[0], stored1=stored[-1], **place, **there)
        facts = [ring.start, ring.first] if brought else [number, *best.table] if best else ()
        fidelity, skip = phases(FIDELITY, *formats)
        # The cores that give their sums and those that take them share one kernel: two rectangles instead of five for 96 cores.
        p.compute('nn_dense_compute', mine, fidelity=fidelity, skip=skip, full=True, exact=(6,) if halves or own['folds'] > 1 else (),
                  precise=out == 'bfp8', common=facts, **own, computes=1, tall=tall > 16, two=sum((f == 'bfp2') << i for i, f in enumerate(formats)), **place,
                  **(dict(size0=sizes[0], stored0=stored[0]) if brought else {}))
    own = of(runs[0])
    if cores > last+1 and not halves:
        p.compute('nn_dense_compute', range(last+1, cores), fidelity=FIDELITY, full=True, **own, computes=0, tall=tall > 16)
    idle = {i for i in (root, *range(best.homes if best else 0), *range(max(told[::3], default=0))) if i > last}
    for noc in (0, 1) if idle else ():
        p.move('nn_dense_io', idle, noc, common=[*head, *told, *result], **own, **path, computes=0, span=0, pace=0, size0=0, size1=0)
    p.run(*xs[:n-single], *(t for r in runs for t in r.matrices), *(near[1:] if near else ()), *(theirs[3:] if theirs and theirs[2] else ()), *([pushed.area] if pushed else ()), *([best.rows.table] if best and best.rows else ()), y)
    return y
