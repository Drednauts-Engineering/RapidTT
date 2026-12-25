"""The encoder of images: pixels in, rows of embeddings out (images.py says where they stand in a prompt).

One for all releases: spec/vision.py says where they differ, vision_weights.py how their weights are arranged. It runs on one, two or
four cards (nn/cards.py). All of them have all weights, and each an equal part of the patches. Only keys and values are gathered.

It is made of operations of TT-NN. Between two of them everything is in DRAM, and nothing of an image stays there. The programs
are built once, for a few numbers of patches: an image takes the next larger one. In the attention the image is a window, so it
does not see what fills up its size, and one program serves every image in it. docs/engine.md says why it is like this.
"""
from ctypes import c_int64, c_void_p
from functools import lru_cache
from itertools import chain
from math import ceil

import numpy as np

from .engine import complete
from .images import CELL, END, NEWLINE, START, Grid, bf16, pixel_type
from .nn import patches
from .nn.weights import Weights
from .ops import backend
from .spec import MODEL
from .vision_weights import head, is_matrix, tensors

VISION = MODEL.vision
TILE = 32
# A core takes blocks of Q_CHUNK queries of one head. In the sizes of DeepSeek the busiest of the 110 cores has 2, 3, 4, 5 and 7 of
# them, and most others as many. Longer blocks of queries or keys do not fit beside what the engine keeps in L1.
Q_CHUNK, K_CHUNK = 6*TILE, 12*TILE
EVEN = 8*TILE                       # rows of a place: as many tiles in every bank, or TT-NN refuses other shapes of it
PIECE = 50                          # ms that others wait at most
# Layers whose attention has had scores beyond 76 (nn/patches.py, Attend). Any other one is found when it happens, and costs that image twice.
CAREFUL = dict(qwen=[26], mistral=[25, 29], muse=[13, 18])
# (release, cards) -> {rows for patches, on all cards together: ms of an image that fills them}. docs/engine.md has the measurement of DeepSeek,
# tests/test_nn_vision.py (Released.times) makes the others. On one card a size costs a smaller image little. On more, the first cards are full
# and the last ones have nothing to do, so there are more of them. The largest has room for every image of the release. The windows of Muse
# Glimmer are whole on a card, and in the worst image (30x544 patches) the fullest of two cards has 5 % more than half of it, of four 17 % more
# than a quarter.
SIZES = {('deepseek', 1): {2304: 53, 3840: 90, 4992: 120, 6528: 177, 9216: 260},
         ('qwen', 1): {2048: 13, 4096: 29, 8192: 66, 16384: 191, 32768: 696, 65536: 3152},
         ('qwen', 2): {2048: 10, 4096: 17, 6144: 26, 8192: 39, 10240: 51, 12288: 65, 16384: 104, 20480: 147, 24576: 210, 32768: 340, 40960: 529,
                       49152: 830, 65536: 1765},
         ('qwen', 4): {2048: 10, 4096: 13, 6144: 17, 8192: 23, 10240: 30, 12288: 37, 16384: 58, 20480: 80, 24576: 106, 32768: 175, 40960: 254,
                       49152: 358, 65536: 693},
         ('mistral', 1): {2048: 29, 4096: 63, 8192: 144, 12288: 216},
         ('mistral', 2): {2048: 17, 4096: 34, 6144: 53, 8192: 80, 10240: 111, 12288: 133},
         ('mistral', 4): {2048: 18, 4096: 22, 6144: 37, 8192: 43, 10240: 60, 12288: 72},
         ('muse', 1): {2048: 39, 4096: 70, 8192: 143, 16384: 358},
         ('muse', 2): {2048: 23, 4096: 41, 6144: 56, 8192: 81, 10240: 107, 12288: 145, 16384: 207, 17408: 220},
         ('muse', 4): {2048: 23, 4096: 25, 6144: 45, 8192: 47, 10240: 61, 12288: 68, 16384: 98, 19456: 116}}
TABLES = 8 << 20                    # bytes of GDDR for the numbers that go with an image to the cards, and what the banks lose
CELLS = 1024                        # of an image of DeepSeek at most, in whole tiles


# ---- the places of the patches -------------------------------------------------------------------------------------------
def in_reading_order():
    """The patches of DeepSeek V4.1 come row by row, for its last cells can lack some. Those of the others come cell by cell, and window
    by window if there are any."""
    return VISION.scaling == 'deepseek'


def order(grid, cards=1):
    """The rows and the columns of the patches as they follow each other on the cards, and for every card how many each of its windows has.
    Windows are whole tiles, except the one at the lower right: it comes first. The others come by their size, each to the card that has
    least. An image without windows is one, and goes on from card to card."""
    r, side = VISION.merge, VISION.window or max(grid.rows, grid.columns)
    if in_reading_order():
        return *np.divmod(np.arange(grid.rows*grid.columns), grid.columns), [[grid.rows*grid.columns]]
    windows = []
    for y in range(0, grid.rows, side):
        for x in range(0, grid.columns, side):
            down, across = np.arange(y, min(y+side, grid.rows)), np.arange(x, min(x+side, grid.columns))
            windows.append([a.ravel() for a in np.broadcast_arrays(down.reshape(-1, 1, r, 1), across.reshape(1, -1, 1, r))])
    shares = [windows[-1:], *([] for _ in range(cards-1))]
    for window in sorted(windows[:-1], key=lambda window: -len(window[0])):
        min(shares, key=lambda share: sum(-(-len(row)//TILE) for row, _ in share)).append(window)
    return *map(np.concatenate, zip(*chain(*shares))), [[len(row) for row, _ in share] for share in shares]


def angles(rows, columns):
    """The rotation of a query or key: BF16 bits [1, rows, head] for the rows of patches, and [1, columns, head] for the columns. Half of the
    pairs turn with the row of a patch, half with its column. Where one of the two has numbers, the other one has zeros. The two values of a pair
    are neighbours: the cos of the angle stands at the first one, the sin at the second one, with seven bits, for the FPU takes no more in LoFi.
    DeepSeek V4.1 has them half a head apart, and a table with the cos for both and one with the sin: [2, rows, head]."""
    return [turned(VISION, axis, n) for axis, n in enumerate((rows, columns))]


@lru_cache(maxsize=64)
def turned(v, axis, n):
    """One of angles(). An image often has as many rows or columns as one before."""
    size = v.dim//v.heads
    at = np.arange(0, size//2, 2, dtype='f')/(size//2)
    turns = np.arange(n, dtype='f')[:, None]*(1/np.float32(v.theta)**(at+(2/size if axis and v.alternate else 0)))
    both = np.zeros((2, n, 2, len(at)), 'f')
    both[:, :, axis] = np.cos(turns), np.sin(turns)
    both = both.reshape(2, n, -1)
    both = np.tile(both, 2) if v.scaling == 'deepseek' else patches.near(np.stack([*both], -1).reshape(1, n, -1), 7)
    return bf16(np.pad(both, ((0, 0), (0, 0), (0, head(v)-size))))


def stand(lengths, room):
    """Where the patches of order() are, on cards with room for so many rows: rows of the first tile that are no patches, the rows of every card up to
    its last patch, and for every card the row where its patches begin, and which ones they are."""
    first = -sum(lengths[0]) % TILE
    used = np.array([sum(some) for some in lengths])
    used[0] += first
    if not VISION.window:                                       # the one window goes on from card to card
        used = np.clip(used[0]-room*np.arange(len(used)), 0, room)
    begins, ends = [first]+[0]*(len(used)-1), np.cumsum(used)-first
    return first, used, [(begin, slice(end-tall+begin, end)) for begin, tall, end in zip(begins, used.tolist(), ends.tolist())]


def native(function, *given):
    """Call a function of native/patches.cpp with numbers and arrays."""
    if getattr(backend(), function)(*(a if a is None else c_int64(a) if isinstance(a, int) else a.ctypes.data_as(c_void_p) for a in given)):
        raise ValueError(f'{function} cannot take {[a.shape if hasattr(a, "shape") else a for a in given]}')


def by_patch(function, *given, row, column, parts, size, width, tiles=False):
    """A function of native/patches.cpp: `width` numbers for every patch, BF16 bits [cards, size, width]. parts: for each card the row where
    its patches begin, and which they are. tiles: as the cards have them, [cards, tiles, 32*32]."""
    out = np.empty((len(parts), size*width//TILE**2, TILE**2) if tiles else (len(parts), size, width), '<u2')
    for card, (first, some) in zip(out, parts):
        native(function, *given, row[some], column[some], first, some.stop-some.start, size, *(() if function == 'rapid_pixels' else (width,)), card)
    return out


def by_window(first, lengths, room):
    """For Attend.plan(), of layers whose patches see their window. first: rows of the first tile that are no patches. lengths: of order(). room:
    tiles of a card for patches."""
    tables = []
    for card, some in enumerate(lengths):
        ends = [0, *((np.cumsum(some)+(0 if card else first))//TILE).tolist()]
        tables.append((first, [(b, card*room+a, card*room+b, 0) for a, b in zip(ends, ends[1:])]))
    return tables


def taps(grid, row, column):
    """The four rows of the table of positions around every patch, and how much of each it takes, both [4, patches]."""
    side, near, share = VISION.table, [], []
    for n, place in ((grid.rows, row), (grid.columns, column)):
        at = np.arange(n, dtype='f')
        at = at*(side-1)/max(n-1, 1) if VISION.corners else (at+.5)*side/n-.5
        low = np.floor(at)
        both = np.stack([low, low+1]).astype(int)
        near.append(both.clip(0, side-1)[:, place])
        share.append((np.stack([1-(at-low), at-low])*((both >= 0) & (both < side)))[:, place])      # beyond the edges is nothing
    return (near[0][:, None]*side+near[1]).reshape(4, -1), (share[0][:, None]*share[1]).reshape(4, -1)


def places(grid, missing):
    """The patches of every cell in reading order: their numbers [place in the cell, cell], `missing` where the image ends before."""
    r = VISION.merge
    (down, right), (dy, dx) = grid.cells, np.divmod(np.arange(r*r)[:, None], r)
    row, column = np.divmod(np.arange(down*right), right)
    row, column = row*r+dy, column*r+dx
    return np.where((row < grid.rows) & (column < grid.columns), row*grid.columns+column, missing)


# ---- on the cards --------------------------------------------------------------------------------------------------------
def room(v, cards):
    """Bytes of L1 on every core for all buffers of a program. On several cards Muse Glimmer has a ring of weights in all that the encoder leaves."""
    return .845e6 if v and v.scaling == 'muse' and cards > 1 else patches.L1


class Encoder:
    beside = int(room(VISION, 2)+4e3)       # bytes of L1 on every core for its programs, and 2 KB that the engine needs for its tables

    def __init__(self, cards, load, marks=None, tiles=None, lofi=()):
        """load(name): a matrix of vision_weights.py on the cards, None if this release has none of that name. marks: the rows of
        embeddings of START, NEWLINE and END, if they come from the encoder. tiles(name): the weights as patches.prepare() makes them, for all
        releases but DeepSeek. lofi: which matrices of the layers have weights of five bits, as in patches.Shape. Builds the programs for every size
        of image, so that no request waits for them."""
        self.cards, self.tt, self.marks, self.head, v = cards, cards.tt, marks, head(VISION), VISION
        tt, mesh, cores, r = self.tt, cards.mesh, cards.grid, v.merge

        def config(fidelity, fp32):
            return tt.init_device_compute_kernel_config(mesh.arch(), math_fidelity=fidelity, math_approx_mode=False,
                                                        fp32_dest_acc_en=fp32, packer_l1_acc=True)
        self.exact, self.scores = config(tt.MathFidelity.HiFi3, True), config(tt.MathFidelity.HiFi2, False)
        self.chunks = {rows: tt.SDPAProgramConfig(compute_with_storage_grid_size=cores, q_chunk_size=rows, k_chunk_size=K_CHUNK,
                                                  exp_approx_mode=False) for rows in (TILE, Q_CHUNK)}
        self.blocks = tt.MinimalMatmulConfig(M_block_size=4, K_block_size=8, N_block_size=4, subblock_h=2, subblock_w=2,
                                             compute_with_storage_grid_size=cores)
        self.places = {}

        def matrix(name):
            return load(name), load(name+'.bias')
        if in_reading_order():
            self.embed, self.last = matrix('embed'), matrix('last')
            self.join = [matrix(f'join.{i}') for i in range(len(v.projection))]
            self.layers = [{part: matrix(f'{i}.{part}') for part in ('norm1', 'qk', 'v', 'out', 'norm2', 'up', 'down')} for i in range(v.layers)]
        else:
            shape = patches.Shape.of(v, lofi)
            l1, self.wire = room(v, cards.n), patches.Wire(cards, shape)
            self.start, self.layer, self.attend, self.end = (kind(cards, shape, l1) for kind, shape in (
                (patches.Start, patches.Entry.of(v)), (patches.Layer, shape), (patches.Attend, shape), (patches.End, patches.Exit.of(v))))
            self.embed, self.join = (patches.Stream(cards, tiles(name), part.shape.cast) for name, part in (('start', self.start), ('end', self.end)))
            between = [[f'{i-1}.back']*(i > 0)+[f'{i}.front']*(i < v.layers) for i in range(v.layers+1)]        # of two attentions, one program
            self.layers = [patches.Stream(cards, np.concatenate([*map(tiles, parts)])) for parts in between]
            self.alarm, self.plans = patches.alarms(cards, v.layers), {}
        self.levels = bf16((np.arange(256, dtype='f')/255-.5)/.5)
        self.sizes = SIZES[v.scaling, cards.n]
        # The layers of a kind are the same programs: here two do, of both kinds if there are two, for what is between two attentions is a program of
        # its own. First they are as they will be, then with the attention for scores of any size.
        self.active = [0, *(v.whole[:1] or [1])]
        counts = sorted((size-1 for size in self.sizes), reverse=True)
        if not in_reading_order():                              # an image for each program that the number of its patches decides, too
            tiles, some = range(counts[0]//cards.n//TILE, 0, -1), ((self.start, 1), (self.layer, 1), (self.end, patches.CELL))
            few = {(part, groups, together): rows for rows in tiles for part, each in some for groups, together, *_ in part.steps(-(-rows//each))}
            counts += [TILE*cards.n*rows for rows in sorted({*few.values()}, reverse=True)]
            if cards.hosts > 1:
                # When TT-NN builds a program that gathers, it sets flags to 0. A card of the other host that is ahead may have raised them already, and
                # both would wait for ever. So the hosts build all of them side by side, and none behind kernels that one of the two still compiles. It
                # takes 2 ms to build one, and meet() alone leaves them that far apart. The cards end a program of theirs together, whoever begins first
                # (Wire counts from what the other cards have said): behind it the hosts are apart by what they need to see that.
                self.wire.run(*(self.place(name, (1, v.heads, max(self.sizes), self.head), tt.bfloat8_b) for name in 'kv'), 1)
                tt.synchronize_device(mesh)
                self.read(self.alarm)
                for size in self.sizes:
                    self.read(self.empty(size//cards.n//r**2))
        for n in counts:
            image = Grid(r, n//r if in_reading_order() else n//r//r*r)
            for careful in [()] if in_reading_order() else [(), self.active]:
                self.careful = set(careful)
                complete(self.rows(image, np.zeros((*image.size, 3), pixel_type())))
        self.active, self.careful = range(v.layers), set(CAREFUL.get(v.scaling, ()))

    def bits(self, a, format, split=False, tiles=()):
        """Bits for the cards, still on the host. split: a[i] is for card i of this host, otherwise every card gets all of it. tiles: that a[i] has the
        tiles of a tensor of this shape."""
        tt, cards, n = self.tt, self.cards, self.cards.n

        def host(a):
            return tt.host_tensor_from_bytes(np.ascontiguousarray(a).view(np.uint8).ravel(),
                                             tt.TensorSpec(tt.Shape(tiles or a.shape), format, tt.TILE_LAYOUT if tiles else tt.ROW_MAJOR_LAYOUT))
        parts = [host(part) for part in (a if split else a[None])]
        if n == 1:
            return parts[0]
        # What stands for the cards of the other host does not matter.
        return tt.from_host_shards([parts[(i-cards.first) % len(parts)] for i in range(n)], tt.MeshShape(*cards.shape))

    def send(self, a, format, tiles=False, split=False):
        """These to the cards, there made to tiles."""
        t = self.bits(a, format, split).to(self.cards.mesh)
        return self.tt.to_layout(t, self.tt.TILE_LAYOUT) if tiles else t

    def place(self, name, shape, format, layout=None):
        """A tensor that is there as long as the encoder. What outlives a yield has to be in one: between the pieces of an image others run
        programs that were recorded before, and these use all memory that was free then. The images of all sizes share the places, and
        __init__ begins with the largest. DeepSeek V4.1 needs none: its recorded steps leave room for an image (resident.WORKSPACE)."""
        tt, tall = self.tt, layout in (None, self.tt.TILE_LAYOUT)
        if not tall:                                            # a few numbers, and TT-NN cannot view them in another shape
            name = name, shape
        if name not in self.places:
            whole = (*shape[:-2], -(-shape[-2]//EVEN)*EVEN, shape[-1]) if tall else shape
            self.places[name] = tt.allocate_tensor_on_device(
                tt.TensorSpec(tt.Shape(whole), format, layout or tt.TILE_LAYOUT, buffer_type=tt.BufferType.DRAM), self.cards.mesh)
        return tt.experimental.alias_view(self.places[name], shape, format, check_slices=False) if tall else self.places[name]

    def empty(self, rows):
        """Room for so many tokens on every card: the bits of BF16, in rows."""
        tt = self.tt
        return tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((1, 1, rows, MODEL.hidden)), tt.uint16, tt.ROW_MAJOR_LAYOUT,
                                                          buffer_type=tt.BufferType.DRAM), self.cards.mesh)

    def linear(self, x, matrix, format=None, **kw):
        tt, (weight, bias) = self.tt, matrix
        return tt.experimental.minimal_matmul(x, weight, bias_tensor=bias, dtype=format or tt.bfloat16, config=self.blocks,
                                              compute_kernel_config=self.exact, **kw)

    def norm(self, x, matrix, eps):
        tt, (scale, bias) = self.tt, matrix
        if VISION.norm == 'layer':
            return tt.layer_norm(x, epsilon=eps, weight=scale, bias=bias, compute_kernel_config=self.exact)
        return tt.rms_norm(x, epsilon=eps, weight=scale, compute_kernel_config=self.exact)

    def activate(self, x, kind):
        """kind: gelu or gelu_tanh, as in Vision."""
        tt = self.tt
        return tt.gelu(x, fast_and_approximate_mode=False) if kind == 'gelu' else tt.gelu(x, variant=tt.GeluVariant.Tanh)

    def read(self, x):
        """What every card has of a tensor in rows, BF16 as bits: [cards of a host, hosts, rows, numbers]. The host reads its own cards, and only what
        those of another host have goes from card to card. For that TT-NN builds a program for every shape."""
        tt, cards = self.tt, self.cards
        if cards.hosts > 1:
            x = tt.all_gather(x, dim=2, cluster_axis=0)         # card i of a host has the rows of the cards i, i+per_host...
        if x.dtype == tt.bfloat16:
            x = tt.bitcast(x, tt.uint16)
        *_, rows, width = x.shape
        out = np.empty((cards.per_host, rows, width), '<u2' if x.dtype == tt.uint16 else '<u4')
        cards.fetch([x], [cards.landing(x, out)])
        return out.reshape(cards.per_host, cards.hosts, -1, width)

    # ---- the attention of TT-NN, for DeepSeek V4.1 ---------------------------------------------------------------------
    @staticmethod
    def calls(rows):
        """How it takes the queries: the first row of a call and the one behind its last."""
        return (0, TILE), (TILE, rows)

    def seen(self, rows, windows):
        """What look() needs to know of an image: its windows among the keys, the first row of each, the end of the last one and that of all rows,
        and for each call where its queries stand there. The first window ends with a tile, so only the first tile of queries can also have rows
        beside it. For such a tile the card writes the mask value by value, for all keys of its windows. But it matters only in which window a
        query stands, not where: if the window goes on behind the first call, its queries stand one tile further on. The smallest image does."""
        sent = self.bits(np.array([windows], '<u4'), self.tt.uint32, split=True).to(self.cards.mesh)
        return sent, [dict(windowed_q_token_offset=first or TILE) for first, _ in self.calls(rows)]

    def look(self, q, k, v, windows, starts):
        tt, heads = self.tt, VISION.heads
        return tt.concat([tt.transformer.scaled_dot_product_attention(
            tt.slice(q, [0, 0, first, 0], [1, heads, last, self.head]), k, v, is_causal=False, cu_window_seqlens=windows,
            output_concat_heads=True, program_config=self.chunks[TILE if last == TILE else Q_CHUNK], compute_kernel_config=self.scores,
            **start) for (first, last), start in zip(self.calls(q.shape[2]), starts)], dim=2)

    # ---- the layers ----------------------------------------------------------------------------------------------------
    def layer(self, x, w, turns, seen):
        """One of DeepSeek V4.1."""
        tt, ops, heads = self.tt, self.tt.experimental, VISION.heads
        h = self.norm(x, w['norm1'], VISION.eps)
        q, k = ops.nlp_create_q_heads_split(self.linear(h, w['qk']), num_heads=heads, split_head_dim=self.head, runtime_rows=True)
        v, *_ = ops.nlp_create_qkv_heads(self.linear(h, w['v'], tt.bfloat8_b), num_heads=heads, num_kv_heads=0,
                                         transpose_k_heads=False, runtime_rows=True)
        del h                           # a tensor goes back to the card with its last name
        q = ops.rotary_embedding_hf(q, *turns, compute_kernel_config=self.exact)
        # The attention answers in the format of the queries. That of keys and values hardly shows, except in its time.
        k = tt.typecast(ops.rotary_embedding_hf(k, *turns, compute_kernel_config=self.exact), tt.bfloat8_b)
        x = tt.add(x, self.linear(self.look(q, k, v, *seen), w['out']))
        del q, k, v
        return tt.add(x, self.linear(self.linear(self.norm(x, w['norm2'], VISION.eps), w['up'], fuse_swiglu=True), w['down']))

    def deep(self, x, turns, first, lengths, used, ms):
        """All layers of the other releases, on the kernels of nn/patches.py. x changes in place. A generator, too."""
        tt, v, cards, (*_, rows, _) = self.tt, VISION, self.cards, x.shape
        here, all_rows = int(max(used)), rows*cards.n                   # here: tiles of patches that the cards compute
        tables = {True: patches.around(cards.shape, rows//TILE, first, used.tolist())}
        if v.window:
            tables[False] = by_window(first, lengths, rows//TILE)
        parts, wire = ceil(ms/PIECE), self.wire if cards.n > 1 else None
        plans = {(whole, careful): self.attend.plan(tables[whole], self.plans.setdefault((whole, careful), {}), parts, wire if whole else None, careful)
                 for whole, careful in dict.fromkeys((self.whole(i), i in self.careful) for i in self.active)}
        wide = v.heads*self.head
        q, *both = (self.place(name, (1, v.heads, tall, self.head), tt.bfloat8_b) for name, tall in (('q', rows), ('k', all_rows), ('v', all_rows)))
        out = self.place('seen', (1, 1, rows, wide), tt.bfloat8_b)
        yield ms/parts
        self.layer.run(x, None, turns, (q, *both), self.layers[0], here)
        for i in self.active:
            whole, careful, last = self.whole(i), i in self.careful, i == self.active[-1]
            for part in range(parts):
                if i or part:
                    yield ms/parts
                self.attend.run(q, *both, out, plans[whole, careful], self.alarm, i, part, wire if whole and not part else None, here, careful)
            self.layer.run(x, out, None if last else turns, None if last else (q, *both), self.layers[-1 if last else i+1], here)

    @staticmethod
    def whole(i):
        """Whether layer i attends to the whole image."""
        return not VISION.window or i in VISION.whole

    def room(self, lengths):
        """Rows of a card in the size that an image takes. lengths: of order()."""
        used = stand(lengths, max(self.sizes))[1]
        return next(size for size in self.sizes if size >= (len(used)*max(used) if VISION.window else used[0]))//len(used)

    def rows(self, grid, pixels):
        """The embeddings of all positions of an image, START, NEWLINE and END too: BF16 bits, uint16 [grid.tokens, hidden], the same on
        every rank. pixels: [height, width, 3] of grid.size and images.pixel_type().

        A generator (engine.py). Its pieces are the layers, what comes before them and what comes after them."""
        x = yield from (self.by_operations if in_reading_order() else self.by_programs)(grid, np.ascontiguousarray(pixels))
        if self.marks:
            kinds, cells, x = grid.kinds(), x, np.empty((grid.tokens, MODEL.hidden), '<u2')
            for kind, mark in self.marks.items():
                x[kinds == kind] = mark
            x[kinds == CELL] = cells
        return x

    def by_operations(self, grid, pixels):
        """The cells of an image of DeepSeek V4.1, on the operations of TT-NN."""
        tt, v, n = self.tt, VISION, grid.rows*grid.columns
        size, total = next((s, ms) for s, ms in self.sizes.items() if s > n)            # one row at least has to stay free
        ms = float(total)/(v.layers+2)
        yield ms
        row, column, _ = order(grid)
        first = -n % TILE
        place = dict(row=row, column=column, parts=[(first, slice(0, n))], size=size)

        def send(a):
            """BF16 bits [1, rows, numbers] to the card."""
            return self.send(a[:, None, None], tt.bfloat16, tiles=True, split=True)
        turns = [send(by_patch('rapid_places', *both, width=self.head, **place)) for both in zip(*angles(grid.rows, grid.columns))]
        seen = self.seen(size, [0, first, first+n, size])
        x = self.linear(send(by_patch('rapid_patches', pixels, self.levels if pixels.dtype == np.uint8 else None, grid.columns, v.patch,
                                      width=self.embed[0].shape[-2], **place)), self.embed)
        for w in self.layers:
            yield ms
            x = self.layer(x, w, turns, seen)
        yield ms
        x = self.norm(x, self.last, v.eps)
        # A table of the patches, with zeros beside the image, and from it the cells: one look-up for every place in them.
        image = np.zeros((1, size, 1), 'f')
        image[:, first:first+n] = 1
        x = tt.multiply(x, send(bf16(image)))
        x = tt.to_layout(x, tt.ROW_MAJOR_LAYOUT)
        zero = (first+n) % size
        at = places(grid, zero-first)+first
        at = np.pad(at, ((0, 0), (0, CELLS-at.shape[1]))).astype('<u4')
        x = tt.concat([tt.embedding(self.send(i[None], tt.uint32), x, layout=tt.TILE_LAYOUT) for i in at], dim=-1)
        for matrix, (_, activation) in zip(self.join, v.projection):
            x = self.linear(x, matrix)
            if activation:
                x = self.activate(x, activation)
        x = tt.to_layout(x, tt.ROW_MAJOR_LAYOUT)
        return self.cards.read(tt.bitcast(x, tt.uint16))[0].reshape(-1, MODEL.hidden)[:grid.cells[0]*grid.cells[1]]

    def by_programs(self, grid, pixels):
        """The tokens of an image of the other releases, on the kernels of nn/patches.py. These compute the patches that there are, in any size."""
        tt, v, cards, r = self.tt, VISION, self.cards, VISION.merge
        ms = float(np.interp(grid.rows*grid.columns, [*self.sizes], [*self.sizes.values()]))/(v.layers+2)
        yield ms
        row, column, lengths = order(grid, cards.n)
        room = self.room(lengths)
        first, used, parts = stand(lengths, room)
        tall, here = int(used.max()), parts[cards.first:cards.first+cards.per_host]     # tall: rows that the cards compute
        place = dict(row=row, column=column, parts=here, size=tall, tiles=True)

        def tiles(width, function, *given):
            return self.bits(by_patch(function, *given, width=width, **place), tt.bfloat16, split=True, tiles=(1, 1, tall, width))
        x, turns = (self.place(name, (1, 1, room, width), tt.bfloat16) for name, width in (('x', v.dim), ('turns', self.head)))
        (axes, *_), near = zip(*angles(grid.rows, grid.columns)), None
        tt.copy_host_to_device_tensor(tiles(self.head, 'rapid_turns', *axes), self.place('turns', (1, 1, tall, self.head), tt.bfloat16))
        if v.table:
            near = np.zeros((len(here), 1, 1, tall, 4), '<u4')
            index, share = taps(grid, row, column)
            index = (index | bf16(share).astype('<u4') << 16).T
            for card, (begin, some) in zip(near, here):
                card[0, 0, begin:begin+some.stop-some.start] = index[some]
            near = self.bits(near.reshape(len(here), 1, 1, tall//TILE, -1), tt.uint32, split=True).to(cards.mesh)
        given = tiles(TILE*self.start.shape.pixels, 'rapid_pixels', pixels, pixels.itemsize, grid.columns, v.patch).to(cards.mesh)
        self.start.run(given, near, x, self.embed, tall//TILE)
        del given, near
        cards.fill(self.alarm, np.zeros(tuple(self.alarm.shape), '<u4'))
        yield from self.deep(x, turns, first, lengths, used//TILE, ms)
        yield ms
        # One card puts the tokens in reading order. Several have the first of theirs in front, and the host puts them together. With two hosts each
        # has as many rows as its size has room for: __init__ has built the program that gathers them.
        tokens, counts = row[::r*r]//r*grid.cells[1]+column[::r*r]//r, [(some.stop-some.start)//r**2 for _, some in parts]
        most = max(counts) if cards.hosts == 1 else room//r**2
        some = np.full((len(here), 1, 1, -(-tall//(TILE*r*r)), TILE), patches.NOBODY, '<u4')
        for card, (begin, _), count in zip(some.reshape(len(here), -1), here, counts[cards.first:]):
            card[begin//r**2:begin//r**2+count] = tokens if cards.n == 1 else np.arange(count)
        x, out = self.place('x', (1, 1, some.shape[-2]*TILE*r*r, v.dim), tt.bfloat16), self.empty(most)         # x: up to a whole tile of tokens
        self.end.run(x, self.bits(some, tt.uint32, split=True).to(cards.mesh), out, self.join, some.shape[-2])
        x = self.read(out)
        if cards.n == 1:
            x = x[0, 0]
        else:
            at, x, every = np.empty(grid.tokens, int), np.empty((grid.tokens, MODEL.hidden), '<u2'), x
            where = np.arange(cards.n*most).reshape(every.shape[:3]).swapaxes(0, 1).reshape(cards.n, most)              # the rows of each card in it
            at[tokens] = np.concatenate([mine[:count] for mine, count in zip(where, counts)])
            native('rapid_tokens', every, cards.n*most, at, grid.tokens, MODEL.hidden, x)
        rang = self.read(self.alarm).any((0, 1, 3))
        if rang.any():                  # the scores of a layer were too large: once more, and from now on with the attention for any scores. What
            layer = int(rang.argmax())  # the layers behind the first one say means nothing: their x was wrong
            if layer in self.careful:
                raise ValueError(f'the scores of layer {layer} of the encoder are not finite')
            self.careful.add(layer)
            x = yield from self.by_programs(grid, pixels)
        return x

    def close(self):
        self.embed = self.layers = self.last = self.join = self.places = self.alarm = self.plans = None


class Converted(Encoder):
    """That of an engine of nn/: StepEngine(..., weights, encoder=Converted). Its weights are a set of their own beside the one of the model
    (tools/convert/vision.py), the same for every precision. Its name has the number of the order of its weights: kernels that read them in another
    order do not find it."""
    hidden, tokens, name = MODEL.hidden, VISION and VISION.tokens, f'vision-{patches.ORDER}'

    borrower = None

    def lend(self, homes, room):
        """The programs need these streams at the same addresses, but only while they compute an image."""
        if homes.borrow_images([s.pages for s in (self.embed, *self.layers, self.join)], room):
            self.borrower = homes

    def rows(self, grid, pixels):
        work = super().rows(grid, pixels)
        return self.borrower.image(work) if self.borrower else work

    @classmethod
    def there(cls, weights):
        """Whether this host has it."""
        return (weights.folder.parent/cls.name/'index.json').exists()

    @classmethod
    def bytes(cls, cards, weights):
        """Of the GDDR of every card that it keeps: all weights, and the places for the largest image (place())."""
        v, weights = VISION, Weights(weights.folder.parent/cls.name)
        rows, wide = max(SIZES[v.scaling, cards.n]), v.heads*head(v)
        # x and the angles, the queries and what they get, the keys and values of all cards
        places = rows//cards.n*(TILE_BYTES['bf16']*(v.dim+head(v))+TILE_BYTES['bfp8']*2*wide)+rows*TILE_BYTES['bfp8']*2*wide
        return sum(map(weights.size, weights.tensors))+places//TILE**2+TABLES

    def __init__(self, cards, weights):
        weights = Weights(weights.folder.parent/self.name)
        if weights.about['order'] != patches.ORDER:
            raise ValueError(f'{weights.folder} has its weights in order {weights.about["order"]}, and the kernels want {patches.ORDER}')

        def tiles(name):
            return weights.part('vision.'+name).tiles.reshape(-1, patches.TILE_BYTES[weights.format('vision.'+name)])
        super().__init__(cards, None, tiles=tiles, lofi=weights.about.get('lofi', ()))


# ---- DeepSeek V4.1: on the leaf of its engine, with the weights of the release -------------------------------------------
TILE_BYTES = dict(bf16=2048, bfp8=1088)
PROGRAMS = 4 << 20                  # what the programs of all sizes take in DRAM: measured, and rounded up


class Leaf:
    """A card that is already open, as one card of nn/cards.py: as much of Cards as Encoder uses."""
    first, n, per_host = 0, 1, 1

    def __init__(self, device):
        self.tt, self.mesh = device.tt, device.cards[-1]
        self.grid = self.mesh.compute_with_storage_grid_size()

    def gather(self, x, dim):
        return x

    def read(self, x):
        return [x.cpu().to_numpy()]


class Release:
    """What tensors() asks of the official weights."""
    def __init__(self, store):
        self.store = store

    def __contains__(self, name):
        return name in self.store.tensors

    def __call__(self, name):
        bits = np.frombuffer(self.store.read(name), '<u2').reshape(self.store.tensors[name].shape)
        return (bits.astype('<u4') << 16).view('<f4')


def on_leaf(store, device):
    """The encoder on the leaf of a rank, or on its only card. TT-NN rounds its weights."""
    tt, leaf = device.tt, Leaf(device)

    def put(name, a):
        if len(a) > 1:
            a = np.pad(a, ((0, -len(a) % TILE), (0, 0)))
        return tt.Tensor(np.ascontiguousarray(a)[None, None], tt.bfloat8_b if is_matrix(name, a) else tt.bfloat16, leaf.mesh, tt.TILE_LAYOUT)

    weights = {name: put(name, a) for name, a in tensors(VISION, Release(store))}
    return Encoder(leaf, weights.get, {kind: np.frombuffer(store.read(name), '<u2') for kind, name in (
        (START, 'image_start'), (NEWLINE, 'image_newline'), (END, 'image_end'))})


def reservation():
    """DRAM of the leaf that stays taken: the weights, as on_leaf() puts them there, and the programs. What rows() needs besides
    is free again when it returns, and fits in the room that the recorded steps leave (resident.WORKSPACE)."""
    v, d, hidden = VISION, VISION.dim, MODEL.hidden

    def size(format, *matrices):        # [(inputs, outputs)]. The tiles go round the 8 banks
        return sum(-(-(-(-k//TILE)*-(-n//TILE))//8)*8 for k, n in matrices)*TILE_BYTES[format]
    layer = (size('bfp8', (d, 2*d), (d, d), (d, d), (d, 2*v.inner), (v.inner, d))   # qk, v, out, up, down
             + size('bf16', (1, 2*d), (1, d), (1, d), (1, d), (1, d)))              # their biases, and two norms
    return (v.layers*layer + size('bfp8', (d*v.merge**2, hidden), (hidden, hidden)) + PROGRAMS
            + size('bf16', (3*v.patch**2, d), (1, d), (1, d), (1, hidden), (1, hidden)))
