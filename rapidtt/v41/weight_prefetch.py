"""Weights in the L1 of the cores that multiply by them, before they begin.

The four matrices of an attention take 25 to 53 us of the GDDR's time on a card, one product after the other, and between them the GDDR has nothing to do: while the card waits for the
others, two thirds of the time between two experts, or while the heads are computed. So a program beside such a wait (kernels/v41_weight_prefetch_io.cpp) brings what the next products of this card
will need, each core for itself, as much as there is time for. A product takes what it finds and reads the rest (kernels/v41_weight_stream_pipeline.hpp). Nothing else changes, neither the cores nor the
order of the sums. On the hub that has the layer the router is a fifth product, with 9 us of the GDDR's time (kernels/v41_fpu_products_io.cpp).

    op = weight_prefetch.fill(c, weight_prefetch.items(c, layer))           # for the launch of a program that waits: direct.wait(c, ..., op=op, tells=True)
    parallel._project(...)                                     # takes from c.stash what is its own

Two products a step are far larger, and all cores of all cards compute them: the first n-gram projection and the vocabulary. For these, whole() does the same: all of the n-gram weights
have room there, and a third of a card's part of the vocabulary, behind which the product reads the rest into the same place.

The place is no buffer. The experts fill nearly all of the L1 of every core with circular buffers, and behind them it is free until the next ones: no program between them has buffers
beyond BASE (tests/test_v41_weight_prefetch.py). So neither the experts nor the chunks of a prompt lose any. A program that needs the place declares circular buffers there, behind one that fills the gap.
"""
from itertools import product
from typing import NamedTuple

from ..kernel_files import KERNELS
from ..spec import HUB, LAYOUT, MODEL
from .bfp import page_bytes
from .fpu_products import ROUTER, ROUTER_CORES, ROUTER_PAGE, ROUTER_PAGES, matrix as router_matrix
from .graph import _source
from .reference_experts import names
from .weight_stream import LINEAR, LOW, OA_CARD, OB_CARD, QB_CARD, QKV, STASH_GAP, STASH_HEAD, WHOLE_PAGES, split_low, split_whole, spread, whole_burst

# Behind the start of the circular buffers. Those of the programs between two experts end before BASE (at 479,232 B with a card on each of two hosts), and behind BASE+ROOM cards that are ahead
# with a prompt leave packets (chunk_run.cb_guard). The five matrices of the hub just fit.
BASE, ROOM = 472 << 10, 520 << 10
LINE = 64                                   # v41_weight_prefetch.hpp
CLOCKS = 1350                               # of a us
ALONE = 20                                  # us that the GDDR takes for Q_a, which has the first place on the owner's hub: until then the cores without Q_a do not ask
# In the order in which they come: that of the products, but O_b is the last one. The hub computes the gates beside it, and these take longer than O_b does with two thirds of its weights. Besides,
# there is another wait ahead of it (rest). So many rows are a tile of eight, for which the four of the attention are pipelines with a multicast.
ROLES = (('attn_q_a.weight', QKV[0]), ('attn_q_b.weight', QB_CARD), ('attn_output_a.weight', OA_CARD), ('ffn_gate_inp.weight', ROUTER), ('attn_output_b.weight', OB_CARD))
ROWS = range(5, 9)
SHARED = 28, 14                             # pages of a worker, at most, for the two programs of the shared expert: v41_expert_shared.hpp


class Item(NamedTuple):
    """The part of a matrix that the cores of a product need."""
    dims: tuple
    matrix: int                             # its address
    page: int                               # bytes
    at: int                                 # where the line is, behind the start of the circular buffers
    pages: int                              # of the core with the most, or as many as there is room for
    cores: dict                             # (x, y) -> (first stripe, stripes)

    @property
    def blocks(self):
        return ROUTER_PAGES if self.dims == ROUTER else self.dims[1]//256       # pages of a stripe

    @property
    def end(self):
        return self.at+LINE+self.pages*self.page

    @property
    def words(self):
        """For the kernel. The pages of the router's matrix lie as fpu_products._pages puts them: no gap between the stripes, but each begins at another one of its pages."""
        turned = self.dims == ROUTER
        return self.matrix, self.blocks, 0 if turned else (self.blocks | 1)-self.blocks, int(turned), self.page, self.at-BASE, self.pages


def items(c, layer):
    """What this card reads for the attention of a layer, and for the router behind it: as many of the matrices as there is room for."""
    from .parallel import beside_send, entry, with_compressor
    found, at, hub = {}, BASE, (c.rank, c.card) == (LAYOUT.layer_rank(layer), HUB)
    if c.batch not in ROWS:
        return found
    for role, dims in ROLES:
        name = f'blk.{layer}.{role}'
        if dims in (QKV[0], ROUTER) and not hub or dims == QB_CARD and hub and with_compressor(layer, c.batch):
            continue
        if dims == ROUTER:
            if not c.router_sends:          # another program, on other cores
                continue
            item = Item(dims, router_matrix(c, name).buffer_address(), ROUTER_PAGE, at, ROUTER_PAGES, ROUTER_CORES)
        else:
            matrix = c.dev.pinned[entry(name, c.card)][-1]
            bits = c.weight_width(matrix)
            place = spread(dims, 8, bits, cast=True, qa_l1=True, tp_l1=True)
            if place is None:
                continue
            x0, wide, _, spans = place
            y0 = 0
            if dims == QB_CARD and hub and beside_send(c, layer):
                x0, y0, wide, spans = 0, LOW[2], LOW[0], split_low(dims[0]//32)
            cores = {(x0+i % wide, y0+i//wide): (first, n) for i, (first, n, _) in enumerate(spans) if n}
            item = Item(dims, matrix, page_bytes(bits), at, dims[1]//256*max(n for _, n in cores.values()), cores)
        if item.end <= BASE+ROOM:
            found[dims], at = item, item.end+63 & -64
    return found


def beside(c, layer=None):
    """What a card does while it waits and its GDDR has nothing to do, for Edges.move(): it brings the weights of its products in this layer, or in another one. None for steps of other
    sizes, and if programs of another microbatch come between."""
    some = items(c, c.layer if layer is None else layer) if getattr(c, 'shares', False) else {}
    return fill(c, some, after=ALONE) if some else None


def part(c, name):
    """{dims: Item} of this card's part of a matrix that all cores of all cards multiply by: the vocabulary, or the first n-gram projection. Empty for steps of other sizes, as in beside()."""
    from .parallel import entry, partition
    if not getattr(c, 'shares', False) or c.batch not in ROWS:
        return {}
    n, k = 32*partition(name)[LAYOUT.shard(c.rank, c.card)], MODEL.hidden if name == 'output.weight' else MODEL.ngram.width
    matrix = c.dev.pinned[entry(name, c.card)][-1]
    if c.weight_width(matrix) != 8:
        return {}
    dims, blocks = (n, k, 1, LINEAR), k//256
    cores = {(i % 11, i//11): (first, count) for i, (first, count, _) in enumerate(split_whole(n//32, blocks))}
    burst = whole_burst(blocks)
    return {dims: Item(dims, matrix, page_bytes(8), BASE, min(blocks*max(count for _, count in cores.values()), WHOLE_PAGES//burst*burst), cores)}


def whole(c, name, told=True):
    """The same as beside() for such a part. With told=False it is for a launch without another program, and ends when everything that has room is there. Each goes on where the last one
    of this step has stopped."""
    some = part(c, name)
    return fill(c, some, most=None if told else max(item.pages for item in some.values()), goes_on=some.keys() <= getattr(c, 'stash', {}).keys(), told=told) if some else None


def rest(c, busy):
    """The same for the shorter wait behind O_a: what is still missing for O_b, and then for the router. busy: cores that have something else to do in that launch. They keep what they
    have. None if nobody has begun, for then nobody would tell the products so."""
    known = {dims: c.stash[dims] for dims in (OB_CARD, ROUTER) if dims in getattr(c, 'stash', {})}
    return fill(c, known, goes_on=True, busy=busy) if known else None


def shared(p, most=None):
    """The same for the shared expert, while its card waits for the input: first for Gate and Up, then for Down. None where this is not possible. most: see fill()."""
    if not getattr(p, 'shares', False) or p.batch > 8:
        return None
    up = BASE
    down = up+LINE+SHARED[0]*page_bytes(4)+63 & -64
    p.stash = {**getattr(p, 'stash', {}), 'shared': (up, down)}
    # Worker 0 waits for the input. It reads its own pages later, alone, in 2 us.
    cells = {(x, y): [x+11*y] for y in range(10) for x in range(11) if x or y}
    return _launch(p, cells, [0, *(p.dev.pinned[n][-1] for n in names(p.layer, None)), up-BASE, down-BASE], down+LINE+SHARED[1]*page_bytes(4)-BASE,
                   STASH_MATRICES=2, STASH_SHARED=1, STASH_GOES_ON=0, STASH_MOST=f'{most or 0xffffffff}u', **dict(STASH_TOLD=1) if not most else {})


def rectangles(cells):
    """The fewest rows of cores, one below the other if they are alike: [(x0, y0, x1, y1)]"""
    found = []
    for y in sorted({y for _, y in cells}):
        row, start = sorted(x for x, at in cells if at == y), 0
        for i, x in enumerate(row):
            if i+1 == len(row) or row[i+1] != x+1:
                same = next((r for r in found if (r[0], r[2], r[3]) == (row[start], x, y-1)), None)
                if same:
                    found.remove(same)
                found.append((row[start], same[1] if same else y, x, y))
                start = i+1
    return found


def fill(c, some, *, most=None, goes_on=False, told=True, after=0, busy=()):
    """The program that brings them, (tensors, descriptor), for a launch with another one. They are for the products that follow, up to the next experts. most: pages for each
    processor of a core. told: another program says when to stop (Direct.wait). goes_on: an earlier program of this kind has begun with the same ones. after: us that the first of
    them has the GDDR for itself, before the cores begin that do not need it."""
    tt, some = c.tt, list(some.values())
    if not some or not (told or most):
        raise ValueError('nothing to bring, or no end')
    if busy and not goes_on:
        raise ValueError('a core that begins has to say how much there is')
    # A rectangle, for a launch takes the longer the more pieces its cores are in.
    x, y = ([xy[i] for item in some for xy in item.cores] for i in (0, 1))
    cells = set(product(range(min(x), max(x)+1), range(min(y), max(y)+1)))-{(0, 0)}-set(busy)          # core (0, 0) waits, and reads its own weights later
    each = {xy: [first | n << 16 for item in some for first, n in [item.cores.get(xy, (0, 0))]] for xy in cells}
    common = [after*CLOCKS*(some[0].dims == QKV[0]), *(v for item in some for v in item.words)]
    c.stash = {**getattr(c, 'stash', {}), **{item.dims: item for item in some}}
    return _launch(c, each, common, max(item.end for item in some)-BASE, STASH_MATRICES=len(some), STASH_GOES_ON=int(goes_on), STASH_MOST=f'{most or 0xffffffff}u',
                   **dict(STASH_TOLD=1) if told else {})


def _launch(c, cells, common, size, **defines):
    """(tensors, descriptor) of v41_weight_prefetch_io.cpp. cells: {(x, y): arguments}. size: bytes behind BASE."""
    tt = c.tt
    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(a, b), tt.CoreCoord(x, y)) for a, b, x, y in rectangles(cells)])
    rt = tt.RuntimeArgs()
    for x, y in sorted(cells):
        rt[x][y] = cells[x, y]
    path, rev = _source('v41_weight_prefetch_io')
    defines = [('GRAPH_REV', rev), ('STASH_CB', str(STASH_HEAD)), *((k, str(v)) for k, v in defines.items())]
    kernels = [tt.KernelDescriptor(kernel_source=path, core_ranges=cores, compile_time_args=[side], runtime_args=rt, common_runtime_args=common,
                                   config=tt.DataMovementConfigDescriptor(*way), compiler_include_paths=[str(KERNELS)], defines=defines)
               for side, way in enumerate(((tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0), (tt.DataMovementProcessor.RISCV_1, tt.NOC.NOC_1)))]
    cbs = [tt.CBDescriptor(n, cores, [tt.CBFormatDescriptor(i, tt.uint32, n)]) for i, n in ((STASH_GAP, BASE), (STASH_HEAD, size+63 & -64))]
    return [], tt.ProgramDescriptor(kernels=kernels, cbs=cbs)
