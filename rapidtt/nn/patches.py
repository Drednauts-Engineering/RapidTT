"""The encoder of images on kernels of our own: many rows, and weights that all cores use.

    x = pixels @ embed + places @ table                 Start, and a norm, if the release has one here
    x += attention(norm1(x) @ (q, k, v)) @ out          Layer, Attend, Layer
    x += activation(norm2(x) @ up) @ down               Layer
    token = the norms of four rows of x @ join...       End

A Layer goes from behind an attention to before the next one. All but Attend: the rows stay on their core, one or two tiles of them for a pass, and
the weights stream by. Two cores that compute nothing read them and cast them to all others. When there are more rows, the weights come again.
kernels/nn_patch.hpp says what the two share.
Rows come in tiles of 32, so 120 of them would keep 108 cores busy for half of the time. Then several groups of cores have all rows, and each
group computes its part of the columns, from its part of the weights.
Attend: the rows of a head stay, and keys and values stream by, from GDDR to one core of a head and from there from core to core.

    x: [1, 1, patches, dim]     the patches of this card in BF16 tiles, interleaved in GDDR. Every layer changes it in place
    q, k, v, a                  queries, keys and values, [1, heads, patches, head], and the answers, [1, 1, patches, all heads], in BFP8. For TT-NN
                                they are tiles like others. But here a page is the tiles of a head for 32 patches, one behind the other: a request
                                to GDDR takes a core 100 clocks, as long as the FPU needs for six tiles. So there have to be 8, 16... such pages
"""
from ctypes import c_int64, c_void_p
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from itertools import chain, groupby

import numpy as np

from ..ops import backend
from ..vision_weights import head
from .exchange import LANES
from .launch import Kept, Launch
from .rows import everywhere
from .weights import TILE, TILE_BYTES, pack, unpack

ACTIVATIONS = dict(swiglu=0, gelu=1, gelu_tanh=2)
PHASES = dict(LoFi=0, HiFi2=2, HiFi3=3, HiFi4=4)        # MathFidelity of TT-Metal
LOFI = 'front', 'out', 'up', 'down'                     # which matrices of a layer can have it, in this order for the kernel. front: qk and v
ORDER = 5                           # the number of this way to make the weights. A set has it, and older ones have to be made again
FORMAT, FINE = 'bfp8', 'bf16'       # of the weights in the streams of the layers, and in that before them
ROWS = 2                            # tiles of patches on a core in a pass at most
BLOCK, DEPTH = 1 << 16, range(3, 6, 2)      # bytes that are cast at once, without the exponents of BFP8, and for how many blocks a core may have room
CUT = 1.0028                        # makes up for what a number in BF16 loses on average: the FPU takes the first seven of its eight bits
LARGER = 1.003                      # as much too large on average is what the packer makes of numbers in BFP8: it rounds halves away from zero
SOURCES, STAGE = 2, 3               # cores of a group that cast them, and the blocks for which one of them has room
LINE = 16                           # numbers of a patch that stand in one piece: half a row of a tile
CELL = 4                            # patches of a token
NOBODY = 0xffffffff                 # instead of the number of a token
KEYS = 16                           # tiles of keys that a core of the attention has at a time
MOST = 32                           # tiles of rows that have room there at most
TOGETHER = 8                        # tiles of rows whose weights it computes before their products with the values
ABREAST = 4                         # tiles of keys of a product
QUEUE = 4                           # pieces of work that wait for it at most
WORDS = 256, 1024                   # of a core in Attend.plan(): most images need few, those of many small windows many
ALARMS = 128                        # words of a layer in alarms()
L1 = 1.02e6                         # bytes for all buffers of a program. The rest belongs to the engine beside it
SEMAPHORES = 16                     # that a program can have
CHUNK = 32                          # tiles of weights that a core gives back at once. It holds two of these (kernels/nn_patch.hpp)
PRODUCT, TURN = 17.5, 50            # clocks for a product of two tiles, and what the angles of a tile of queries or keys add to its products
SPARE = 32                          # neurons at least that an MLP has beside those of the release, for twice()


@dataclass(frozen=True)
class Shape:
    """A layer, with the matrices of vision_weights.py."""
    dim: int
    heads: int
    head: int                       # numbers of a head, in whole tiles
    size: int                       # those of them that count: the others are zeros
    inner: int                      # of the MLP
    activation: str
    centered: bool                  # its norms take the mean away, and everything has a bias. Otherwise RMS, and no bias
    eps: float                      # of the norms
    lofi: tuple = ()                # which of LOFI have weights of five bits: the FPU needs one phase for them, and two for the others

    def __post_init__(self):
        if self.dim % (2*TILE) or self.head % TILE or self.heads*self.head % (2*TILE):
            raise ValueError(f'{self}: the programs make two tiles of a row at a time')

    # Of the FPU, the buffers in FP32, the tiles of rows of a core in a pass, and the bytes of weights that are cast at once
    fidelity, exact, rows, cast = 'HiFi2', (10,), ROWS, BLOCK

    @classmethod
    def of(cls, v, lofi=()):
        """v: spec.Vision"""
        return cls(v.dim, v.heads, head(v), v.dim//v.heads, v.inner, v.activation, v.norm == 'layer', v.eps, tuple(lofi))

    @property
    def format(self):
        return FORMAT

    @property
    def narrowest(self):
        """Tiles of the outputs of a matrix, at least."""
        return min(self.width, self.inside)

    @property
    def width(self):
        return self.dim//TILE

    @property
    def wide(self):
        """Tiles of all heads."""
        return self.heads*self.head//TILE

    @property
    def inside(self):
        """Tiles of the MLP between its matrices, an even number."""
        return -(-(self.inner+SPARE)//(2*TILE))*2

    # ---- the weights in the order in which the cores use them: [tiles, bytes] ------------------------------------------
    @property
    def ones(self):
        """Whether the right half of the last tile of a value is free for the ones that Attend needs. Otherwise they are a tile of their own."""
        return self.centered and self.head-self.size >= TILE//2

    def normed(self, w, name, norm):
        """A matrix behind a norm. It gets x itself, so the mean of every column goes, and takes the mean of x away (kernels/nn_patch_layer.cpp)."""
        weight, bias = folded(w[name], w.get(name+'.bias'), w[norm], w.get(norm+'.bias'))
        return weight-weight.mean(0) if self.centered else weight, bias

    def front(self, w, pack=pack, fits={}):
        """What comes before an attention. w: {'qk', 'v', 'norm1'} and with .bias what has one, in FP32. fits: {the name of a matrix: pack and fit for
        columns()}, if its weights are not just packed."""
        (qk, turned), v = (self.normed(w, n, 'norm1') for n in ('qk', 'v'))         # values are rounded before they are packed
        if self.ones:
            bias = v[1].reshape(self.heads, self.head).copy()
            bias[:, -TILE//2:] = 1
            v = v[0], bias
        return np.concatenate([columns(qk/LARGER, None if turned is None else turned/LARGER, **fits.get('qk', dict(pack=pack))),
                               columns(*v, **fits.get('v', dict(pack=pack)))])

    def back(self, w, pack=pack, fits={}):
        """What comes behind it. w: {'out', 'norm2', 'up', 'down'} and with .bias what has one, in FP32. fits: likewise. That of `down` also gets which
        neurons have copies, as twice() says."""
        out, up_, down_ = (dict(fits.get(name, dict(pack=pack))) for name in ('out', 'up', 'down'))
        up, bias = self.normed(w, 'up', 'norm2')
        n, k = self.inside*TILE, 1+(self.activation == 'swiglu')
        up = np.pad(up, ((0, 0), (0, k*n-up.shape[1])))
        bias = None if bias is None else np.pad(bias, ((0, 0), (0, k*n-bias.shape[1])))
        down = np.pad(w['down']/LARGER, ((0, n-len(w['down'])), (0, 0)))
        copies = twice(up, bias, down, k, down_['pack'])
        if 'fit' in down_:
            down_['fit'] = partial(down_['fit'], copies=copies)
        return np.concatenate([columns(w['out']/LARGER, w.get('out.bias'), **out), columns(up, bias, **up_), columns(down, w.get('down.bias'), **down_)])

    # ---- what each group of cores computes ------------------------------------------------------------------------------
    def plan(self, groups, behind, before):
        """For each group: six numbers for its kernels, its columns of x and of the MLP and its heads with queries and keys, the first one and the one
        behind the last, and where its weights are in the stream: [(the first tile, tiles)]. behind, before: which of the two parts there are."""
        x, b, k = cut(self.width, 2, groups), self.centered, 1+(self.activation == 'swiglu')            # k: columns of `up` for one of the MLP
        u, own, pieces, at = [0]*(groups+1), [0]*(groups+1), [[] for _ in range(groups)], 0
        if behind:
            step, a_column, a_row = 3-k, self.wide+self.inside+2*b, k*(self.width+b)                    # products for a column of x, and of the MLP
            for g in range(1, groups+1):                    # whose parts make up for what those of x are too large or too small
                even = ((self.width*a_column+self.inside*a_row)*g/groups-x[g]*a_column)/a_row
                u[g] = min(max(round(even/step)*step, u[g-1]+step), self.inside-(groups-g)*step)
            for ends, columns, inputs in (x, 1, self.wide+b), (u, k, self.width+b), (x, 1, self.inside+b):
                for g in range(groups):
                    pieces[g].append((at+ends[g]*columns*inputs, (ends[g+1]-ends[g])*columns*inputs))
                at += ends[-1]*columns*inputs
        if before:
            heads, h = self.heads, self.head//TILE
            one = 2*h*(self.width+b)                        # tiles of the weights of a head. Its values are half as much, and do not turn
            each, values = one*PRODUCT+2*h*TURN, heads*one*PRODUCT/2
            most = min(range(heads+1), key=lambda n: max(n*each*(groups > 1), max(0, heads-n*(groups-1))*each+values))
            own = [min(g*most, heads) for g in range(groups)]+[heads]                                   # the last group has the values of all heads
            for g in range(groups):
                pieces[g].append((at+own[g]*one, (own[g+1]-own[g])*one+(heads*one//2 if g+1 == groups else 0)))
        return [((x[g], x[g+1], u[g], u[g+1], own[g], own[g+1]), pieces[g]) for g in range(groups)]

    @property
    def room(self):
        """Tiles of a row for what the attention gave, and in the same place later for what the MLP has inside."""
        return max(self.inside, self.wide)

    def buffers(self, groups, rows):
        """The buffers of the program: {index: (format, tiles)}, or a page of so many bytes, and pages. Two of them: they are the same memory. rows:
        tiles of patches in a pass."""
        h, half = self.head//TILE, self.width//2
        return {(0, 4): ('bfp8', rows*self.room), 2: ('bf16', rows*(self.width+self.centered)), 5: ('bf16', 2*rows), 6: (16, 1), 7: (16, 4),
                8: (16, 1), 10: ('fp32', rows*groups), 11: (16, half), 12: (16, 1), 13: ('bfp8', 9), 14: ('bf16', 1), 15: ('bf16', rows*h),
                16: ('bfp8', 8), 17: ('bf16', 2*rows*h), 18: (16, half)}


@dataclass(frozen=True)
class Entry:
    """What comes before the layers. The inputs of its matrix are the pixels of a patch, how much a patch takes of each row of the table, and the ones
    of a bias, which is 0 if the release has none."""
    dim: int
    side: int                       # pixels of a patch
    table: int                      # rows and columns of the table of positions, 0: there is none
    norm: str                       # behind it: layer, rms, or nothing
    eps: float

    fidelity, exact, rows, cast = 'HiFi3', (4, 5, 10), ROWS, BLOCK

    @classmethod
    def of(cls, v):
        return cls(v.dim, v.patch, v.table, v.norm if v.first_norm else '', v.eps)

    @property
    def format(self):
        return FINE

    @property
    def width(self):
        return self.dim//TILE

    narrowest = width

    @property
    def centered(self):
        """Its norm takes the mean away, and has a shift."""
        return self.norm == 'layer'

    @property
    def line(self):
        """Numbers of a line of pixels in whole pieces."""
        return -(-3*self.side//LINE)*LINE

    @property
    def pixels(self):
        """Tiles of a patch."""
        return self.side*self.line//TILE

    @property
    def inputs(self):
        return self.pixels+-(-self.table**2//TILE)+1

    def start(self, w, pack=pack):
        """The weights in the order in which the cores use them: [tiles, bytes]. w: {'embed', 'table', 'first'} and with .bias what has one, in FP32,
        those that there are. The release has all of the red of a patch before its green and its blue. Here the three of a pixel are neighbours, as
        in the image, and behind every line are zeros up to a whole piece."""
        embed = np.zeros((self.side, self.line, self.dim), 'f')
        embed[:, :3*self.side] = w['embed'].reshape(3, self.side, self.side, -1).transpose(1, 2, 0, 3).reshape(self.side, 3*self.side, -1)
        embed = embed.reshape(-1, self.dim)
        if self.table:
            embed = np.concatenate([embed, np.pad(w['table'], ((0, -len(w['table']) % TILE), (0, 0)))])
        parts = [columns(embed, w.get('embed.bias', np.zeros((1, self.dim), 'f')), pack, FINE)]
        if self.norm:
            for c in range(0, self.dim, 2*TILE):
                here, shift = slice(c, c+2*TILE), w.get('first.bias')
                parts.append(columns(np.diag(w['first'][0, here]), None if shift is None else shift[:, here], pack, FINE))
        return np.concatenate(parts)

    def plan(self, groups):
        """As Shape.plan(): the columns of x, and nothing."""
        x, plan = cut(self.width, 2, groups), []
        for a, b in zip(x, x[1:]):
            pieces = [(a*self.inputs, (b-a)*self.inputs)]
            if self.norm:
                each = 2+self.centered
                pieces.append((self.width*self.inputs+a*each, (b-a)*each))
            plan.append(((a, b, 0, 0, 0, 0), pieces))
        return plan

    def buffers(self, groups, rows):
        """As those of Shape."""
        norm = {3: ('bf16', rows*(self.width+self.centered)), 4: ('fp32', rows*self.width), 5: ('fp32', rows), 6: (16, 1), 8: (16, 1),
                10: ('fp32', rows*groups)}
        return {0: ('bf16', rows*self.inputs), 2: (512, rows), 7: (16, 4), 16: ('bf16', 4*rows), **(norm if self.norm else {})}


@dataclass(frozen=True)
class Exit:
    """What comes behind the layers. A token has CELL patches one behind the other, each through the same norm, and two or three matrices."""
    dim: int
    joins: tuple                    # for each matrix the numbers that it gives, and the activation behind it, or None
    centered: bool
    eps: float
    last: float | None              # of an RMS norm without a scale at the end, None: there is none
    double: bool = True             # whether there is room for the next patches and the next outputs, while the kernels work at the ones before

    fidelity, exact, rows, cast = 'HiFi2', (10,), 1, BLOCK//2       # tiles of tokens. The rows of these take most of the L1

    def __post_init__(self):
        if self.dim % (2*TILE) or any(n % (2*TILE) for n, _ in self.joins):
            raise ValueError(f'{self}: the program makes two tiles of a row at a time')

    @classmethod
    def of(cls, v):
        return cls(v.dim, v.projection, v.norm == 'layer', v.eps, v.final_eps)

    @property
    def format(self):
        return FORMAT

    @property
    def width(self):
        return self.dim//TILE

    @property
    def outputs(self):
        """Tiles that each matrix gives."""
        return [n//TILE for n, _ in self.joins]

    @property
    def narrowest(self):
        return min(self.width, *self.outputs)

    def seen(self, x):
        """The mean of what comes to the first matrix, and of what the FPU takes of it: [2, CELL*dim]. x: of some patches, [patches, dim]."""
        x = x-x.mean(-1, keepdims=True) if self.centered else x
        x = (x/np.sqrt(np.square(x).mean(-1, keepdims=True)+self.eps)).reshape(-1, CELL*self.dim)
        return np.stack([x.mean(0), taken(x).mean(0)])

    def end(self, w, seen, pack=pack):
        """The weights in the order in which the cores use them: [tiles, bytes]. w: {'last', 'join.0', ...} and with .bias what has one, in FP32. The
        first input of a matrix is a tile of ones: its first row is the bias, the second one what the format leaves of it.

        seen: of an image. For it the first matrix is right, whatever the rounding does. One number of a patch is a giant there, 30 to 33 in Qwen4
        where others are around 1, and the shift of the norm takes nearly all of it away. The matrix has the scale of the norm in it, and what rounding
        does to the weights of the giant would stay: the rows of Qwen4 were off by 17 %, and now by 4 %. Any image will do (tools/convert/vision.py)."""
        scale, shift = np.tile(w['last'], CELL), w.get('last.bias')
        weight, bias = folded(w['join.0'], w.get('join.0.bias'), scale, None if shift is None else np.tile(shift, CELL))
        exact, have = seen
        bias = (0 if bias is None else bias)+exact @ weight/CUT-have @ unpack(pack(weight, FORMAT), FORMAT, weight.shape)
        parts = [(weight, bias), *((w[f'join.{i}']*CUT, w.get(f'join.{i}.bias')) for i in range(1, len(self.joins)))]
        tiles = []
        for weight, bias in parts:
            ones = np.zeros((TILE, weight.shape[1]), 'f')
            if bias is not None:
                ones[0] = bias
                ones[1] = (ones-unpack(pack(ones, FORMAT), FORMAT, ones.shape))[0]
            tiles.append(columns(np.concatenate([ones, weight]), None, pack))
        return np.concatenate(tiles)

    def plan(self, groups):
        """As Shape.plan(): the columns of x, and nothing."""
        inputs, x, plan = [1+n for n in (CELL*self.width, *self.outputs)], cut(self.width, 2, groups), []
        for g in range(groups):
            at, pieces = 0, []
            for n, wide in zip(inputs, self.outputs):
                ends = cut(wide, 2, groups)
                pieces.append((at+ends[g]*n, (ends[g+1]-ends[g])*n))
                at += wide*n
            plan.append(((x[g], x[g+1], 0, 0, 0, 0), pieces))
        return plan

    def rooms(self, groups):
        """Tiles of the two buffers in which the rows of tokens are in turns, with that of the ones. Of what the last matrix gives a core has only the
        columns of its group."""
        *between, last = self.outputs
        behind = [CELL*self.width, *between, *[widest(last, groups)]*(1+(self.last is not None))]
        return 1+max(behind[::2]), 1+max(behind[1::2])

    def buffers(self, groups, rows):
        """As those of Shape."""
        (h, u), n = self.rooms(groups), 1+self.double
        return {0: ('bf16', n*widest(self.width, groups)), 2: ('bf16', CELL**2), 3: ('bf16', h), 4: ('bf16', u), 5: ('bf16', 1), 6: (16, 1),
                7: (16, 4), 8: (16, 1), 9: (128, 1), 10: ('fp32', groups), 16: ('bf16', 2*n)}


def cut(n, step, parts):
    """0 and where each part of n ends, a multiple of step."""
    return [n//step*i//parts*step for i in range(parts+1)]


def widest(n, groups):
    """What the group with most of them has, if cut() shares n out two by two."""
    return -(-n//2//groups)*2


def size(buffers):
    """Bytes of what Shape.buffers() and its like give."""
    return sum((format if isinstance(format, int) else TILE_BYTES[format])*pages for format, pages in buffers.values())


def block(cast, tile):
    """Tiles of weights in `cast` bytes, which do not count the exponents of BFP8. tile: bytes of one."""
    return cast//(tile//1024*1024)


def folded(weight, bias, scale, shift):
    """(x*scale+shift) @ weight + bias as one matrix with its bias, for an x that is cut off. bias, shift: None if there is none."""
    if shift is not None:
        bias = (0 if bias is None else bias)+shift @ weight
    return weight*scale.T*CUT, bias


def twice(up, bias, down, gated, pack=pack):
    """Give some neurons of an MLP a copy, each in the place of one that does nothing. In the last layer a few of them write giants into one number
    of x, and their other weights in `down` that share an exponent with it are off by as much: this alone made the rows of Qwen4 wrong by 27 %,
    and those of Mistral 5 by 3 %. The copy has what BFP8 leaves of these weights. No neuron that does something gives way: the three that
    did the least, by the size of their weights, were worth 2 % in Mistral 5. gated: outputs of `up` for a neuron, a tile of each in turns. Returns
    the neurons with a copy, and their copies."""
    left = down-unpack(pack(down, FORMAT), FORMAT, down.shape)
    size = np.square(up).sum(0)+(0 if bias is None else np.square(bias[0]))
    size = np.sqrt(size.reshape(-1, gated, TILE).prod(1).ravel())
    free = np.flatnonzero(~down.any(1))
    worst = np.argsort(-size*np.sqrt(np.square(left).sum(1)), kind='stable')[:len(free)]
    down[free] = left[worst]
    down[worst] -= down[free]
    for w in (up,) if bias is None else (up, bias):
        for g in range(gated):
            to, of = ((n//TILE*gated+g)*TILE+n % TILE for n in (free, worst))
            w[:, to] = w[:, of]
    return worst, free


def near(numbers, bits):
    """The nearest ones with so many bits."""
    part, exponent = np.frexp(numbers)
    return np.ldexp(np.rint(2**bits*part), exponent-bits)


def taken(numbers):
    """What the FPU takes of numbers in FP32 that come to it in BF16: the first seven of their eight bits (kernels/nn_product.hpp)."""
    bits = np.ascontiguousarray(numbers, '<f4').view('<u4')
    return (bits+0x7fff+(bits >> 16 & 1) & 0xfffe0000).view('<f4')


def columns(weight, bias, pack=pack, format=None, fit=None):
    """The tiles of a matrix [inputs, outputs] in the order in which the cores use them, [tiles, bytes]: two columns after each other, input by
    input. With a bias there is one more tile of inputs, whose first two are 1: the bias in BFP8, and in the second row what that leaves. For a
    bias is off by the same in every patch, and with one row alone the first two layers of Qwen4 are off by 6 %, with two by 0.7 %. Behind a norm
    these inputs are not 1, but the large part of a number, and the small part of it is in the right half of the tile. format: if it is not that of
    the layers. fit: gives the tiles of the weights, instead of pack(), and the bias that goes with them (tools/convert/vision.py)."""
    format = format or FORMAT
    down, across = (-(-n//TILE) for n in weight.shape)
    across += across % 2
    w = np.zeros((TILE*down, TILE*across), 'f')
    w[:weight.shape[0], :weight.shape[1]] = weight
    if bias is not None:
        bias = np.pad(bias.reshape(1, -1), ((0, 0), (0, TILE*across-bias.size)))
    tiles, bias = fit(w, bias) if fit else (pack(w, format), bias)
    if bias is not None:
        last = np.zeros((TILE, TILE*across), 'f')
        last[0] = bias
        last[1] = (last-unpack(pack(last, format), format, last.shape))[0]
        last[TILE//2] = last[0]
        tiles = np.concatenate([tiles, pack(last, format)])
    return tiles.reshape(-1, across//2, 2, tiles.shape[-1]).swapaxes(0, 1).reshape(-1, TILE_BYTES[format])


def prepare(v, weights, images, pack=pack):
    """weights: the pairs of vision_weights.tensors(). Pairs with tiles instead: `start`, N.front and N.back for every layer, and `end`. images: what the
    encoder makes of some, for which the weights are rounded (tools/convert/vision.py). pack: that of nn/weights.py, or a faster one (tools/convert/tiles.py)."""
    shape, ends = Shape.of(v), dict(embed='start', table='start', first='start', last='end', join='end')
    for part, pairs in groupby(weights, lambda pair: ends.get(first := pair[0].partition('.')[0], first)):
        w = dict(pairs)
        if part == 'start':
            images.start(w)
            yield part, Entry.of(v).start(w, pack)
        elif part == 'end':
            yield part, Exit.of(v).end(w, images.end(), pack)
        else:
            fits = images.layer(int(part), w)
            w = {name.partition('.')[2]: values for name, values in w.items()}
            yield f'{part}.front', shape.front(w, pack, fits)
            yield f'{part}.back', shape.back(w, pack, fits)


# ---- on the cards --------------------------------------------------------------------------------------------------------
class Stream:
    """Weights in GDDR in the order of a pass. A block of them is a page in every bank."""
    def __init__(self, cards, tiles, cast=BLOCK):
        """tiles: [tiles, bytes]. cast: of the shape"""
        tt, self.tiles, some = cards.tt, len(tiles), block(cast, tiles.shape[1])
        pages = np.zeros((-(-len(tiles)//some)*8, some//8*tiles.shape[1]), np.uint8)
        pages.reshape(-1)[:tiles.size] = tiles.reshape(-1)
        self.pages = cards.put(pages.view('<u4'), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT)


class Part:
    """A program in which rows stay and a stream comes by. Those of a card are divided over the cores of a group, whole rows of the grid. Every group
    has a stream of its own, which two cores cast that compute nothing: the first and the last one of the group, or of three groups two in the row
    below them."""
    few = None                                              # cores of a group that have rows at most, for tests
    costs = {2: .56, 3: .42, 5: .3}                         # what a tile on every core takes if there are so many groups. With one group: 1

    def __init__(self, cards, shape, l1=L1):
        """l1: bytes for all buffers of a program"""
        wide, tall = cards.grid.x, cards.grid.y
        self.cards, self.shape, self.l1, self.last, self.programs = cards, shape, l1, wide*tall-1, Kept()
        self.block = block(shape.cast, TILE_BYTES[shape.format])
        self.apart = {1: wide*tall, 2: tall//2*wide, 3: (tall-1)//3*wide, 5: tall//5*wide}  # from one group to the next
        self.cores = {groups: n-SOURCES*self.inside(groups) for groups, n in self.apart.items()}            # of a group that compute

    def inside(self, groups):
        """Whether the cores that cast are in their groups, one before those that compute and one behind them."""
        return groups*self.apart[groups] > self.last

    def divide(self, rows):
        """The programs for so many tiles of patches: [(groups of cores, the first tile, how many)]. First each core gets as many whole rows. What
        is left goes to more groups, if that is faster than one row more for some."""
        s, ways, all = self.shape, [], self.cores[1]
        for each in range(-(-rows//all), -1, -1):
            left, whole = max(0, rows-each*all), [(1, 0, min(rows, each*all))]*(each > 0)
            if not left:
                ways.append((each, whole))
            for groups, cost in self.costs.items() if left else ():
                if s.narrowest >= 2*groups and self.places(groups, 1):          # each group needs two columns of every matrix
                    ways.append((each+cost*-(-left//self.cores[groups]), [*whole, (groups, rows-left, left)]))
        return min(ways)[1]

    def launch(self, name, rows, stream, numbers, *tensors, parts=(), **constants):
        """Send the program, or two. name: of its kernels. numbers: for the kernels, the addresses first. tensors: all that it reads and writes.
        parts: for the plan of the shape, which parts of it this program has."""
        s = self.shape
        for groups, together, first, count, active in self.steps(rows):
            records, tiles = shares(s, groups, parts, self.apart[groups], self.block)
            if tiles != stream.tiles:
                raise ValueError(f'{stream.tiles} tiles of weights are not those of {s}: make the set again (tools/convert/vision.py)')
            passes = -(-(-(-count//active))//together)
            common = [count, passes, active, first, float(s.eps), stream.pages.buffer_address(), *numbers, *records]
            self.programs.run((groups, together, *parts), [common], lambda common: self.build(name, groups, together, parts, common, constants),
                              *tensors)

    def steps(self, rows):
        """What divide() says, and what a program depends on: the groups of cores, the rows that a core has together in a pass, the first tile, how many,
        and how many cores of a group have some."""
        for groups, first, count in self.divide(rows):
            active = min(count, self.few or self.cores[groups])
            yield groups, next(n for n in range(min(-(-count//active), self.shape.rows), 0, -1) if self.places(groups, n)), first, count, active

    def places(self, groups, rows):
        """How many blocks of weights have room beside the other buffers, an odd number. 0 if they are too few: the rows of a pass get the weights of
        two columns one after the other, and the last of them has to come while the first one is there."""
        s, some = self.shape, self.block
        most = min((self.l1-size(s.buffers(groups, rows)))//(some*TILE_BYTES[s.format]), SEMAPHORES-SOURCES-2*groups+1, DEPTH[-1])
        most -= most % 2 == 0
        return int(most)*(most >= max(DEPTH[0], 1+(rows > 1)*(2*(s.width+s.centered)+2*CHUNK)/some))

    def build(self, name, groups, rows, parts, common, constants):
        s, p, some, apart = self.shape, Launch(self.cards), self.block, self.apart[groups]
        inside, buffers = self.inside(groups), s.buffers(groups, rows)
        workers = [g*apart+inside+i for g in range(groups) for i in range(self.cores[groups])]
        sources = [i for g in range(groups) for i in (g*apart, (g+1)*apart-1)] if inside else range(self.last+1-SOURCES*groups, self.last+1)
        depth, flags = self.places(groups, rows), lambda n: [p.semaphore() for _ in range(n)][0]
        kernel = dict(common=common, groups=groups, apart=apart, last=self.last, pieces=len(s.plan(groups, *parts)[0][1]))
        flow = dict(tile=TILE_BYTES[s.format], block=some, depth=depth, ready=flags(depth), there=flags(SOURCES), **kernel)
        if groups > 1:
            constants = dict(constants, asked=flags(groups-1), came=flags(groups-1))
        p.buffer(1, p.all, s.format, some*depth)
        p.buffer(2, sources, s.format, some*STAGE)
        room(p, workers, buffers)
        says = p.semaphore()
        for noc in (0, 1):
            p.move('nn_patch_source', sources, noc, cb=2, room=1, stage=STAGE, says=says, **flow)
        p.move('nn_patch_sink', workers, 1, cb=1, **flow)
        both = dict(kernel, rows=rows, width=s.width, bias=s.centered, **constants)
        p.move(name+'_rows', workers, 0, small=TILE_BYTES['bfp8'], **both)
        p.compute(name, workers, fidelity=s.fidelity, exact=s.exact, phases=PHASES[s.fidelity], block=some, depth=depth, centered=s.centered, **both)
        return p


@lru_cache
def shares(shape, groups, parts, apart, block):
    """What the kernels of Part know of the groups of cores, and how many tiles of weights these have together. parts: of the shape. block: tiles."""
    records, sizes = [], []
    for g, (numbers, pieces) in enumerate(shape.plan(groups, *parts)):
        sizes.append(sum(n for _, n in pieces))
        records += [g*apart, (g+1)*apart-1, -(-sizes[-1]//block), sizes[-1], *numbers, *chain(*pieces)]
    return records, sum(sizes)


def room(p, cores, buffers):
    for index, (format, pages) in buffers.items():
        p.buffer(index, cores, *(('uint32', pages, format) if isinstance(format, int) else (format, pages)))


class Start(Part):
    """What comes before the layers."""
    def run(self, pixels, places, x, stream, rows):
        """pixels: [1, 1, patches, 32*Entry.pixels] in BF16, a line of a patch after the other. places: for each patch four rows of the table and how
        much it takes of each, in BF16, 16 bits each, and 32 patches in a page. None without a table. x: [1, 1, patches, dim] in BF16. rows: tiles
        of patches."""
        s, given = self.shape, [t for t in (pixels, places) if t]
        self.launch('nn_patch_start', rows, stream, [t.buffer_address() for t in (x, *given)],
                    *given, stream.pages, x, inputs=s.inputs, pixels=s.pixels, normed=bool(s.norm))


class Layer(Part):
    """From behind the attention of a layer to before that of the next one."""
    def run(self, x, a, turns, out, stream, rows):
        """a: what the attention has given, [1, 1, patches, all heads], or None before the first one. out: queries, keys and values for the next one,
        [1, heads, patches, head], or None behind the last one. Keys and values have room for the patches of all cards, one card behind the other.
        turns: the angles, [1, 1, patches, head] in BF16 with seven bits, the cos in the even columns and the sin in the odd ones. stream:
        Shape.back() of the one layer, and behind it Shape.front() of the next one. rows: tiles of patches that are computed, the first ones."""
        s, tensors = self.shape, [x, a, turns, *(out or [None]*3)]
        tall = [t.padded_shape[2]//TILE for t in out[:2]] if out else [0, 0]
        self.launch('nn_patch_layer', rows, stream, [*(t.buffer_address() if t else 0 for t in tensors), *tall, self.cards.number.buffer_address()],
                    *(t for t in tensors[1:] if t), stream.pages, x, parts=(a is not None, out is not None), heads=s.wide, head=s.head//TILE,
                    inner=s.inside, room=s.room, gated=s.activation == 'swiglu', activation=ACTIVATIONS[s.activation], behind=a is not None,
                    before=out is not None, lofi=sum(1 << i for i, name in enumerate(LOFI) if name in s.lofi))


class Wire:
    """Every card gets the keys and values of all."""
    def __init__(self, cards, shape):
        self.cards, self.shape, self.words, self.programs = cards, shape, everywhere(cards, 32), Kept()
        self.cores = cards.exchange.links*LANES+1           # that it needs, the last ones
        if cards.n > 1:
            cards.tt.synchronize_device(cards.mesh)         # a card that is ahead must not say that its places are free before the others have these words
            cards.meet()

    def run(self, k, v, rows):
        """k, v: of a Layer. rows: how many tiles of its patches each card has there, the first ones of its part."""
        def build(common):
            p = Launch(self.cards)
            self.send(p, common)
            return p
        self.programs.run((), [self.numbers(k, v, rows)], build, k, v, self.words, v)

    def numbers(self, k, v, rows):
        """For its kernels, wherever they run."""
        cards, e = self.cards, self.cards.exchange
        gate, *senders = range(cards.grid.x*cards.grid.y)[-self.cores:]
        return [0, e.area.buffer_address(), 0, *senders, gate, *(t.buffer_address() for t in (k, v, self.words)), k.padded_shape[2]//TILE//cards.n, rows]

    def send(self, p, common):
        """The same in a program p. common: numbers(). Returns the first of cards.n semaphores: that of card i counts the blocks of KEYS tiles that
        have come from there."""
        cards, s, e = self.cards, self.shape, self.cards.exchange
        gate, *senders = p.all[-self.cores:]
        here, *_ = (p.semaphore() for _ in range(cards.n))
        page = (e.shape['header']+127)//64*64+e.packet
        p.buffer(0, senders, 'uint32', 16, page=page)
        p.buffer(1, senders, 'uint32', 1, page=2*e.shape['header']+64)
        for noc, cores in (0, senders), (1, [*senders, gate]):              # nn_sum.hpp is there for its ways. This is no sum of a line
            p.move('nn_patch_wire', cores, noc, common=common, heads=s.heads, head=s.head//TILE, block=KEYS, here=here, all=len(p.all), page=page,
                   line=1, each=1, tile=8, seats=16, steps=1, **e.shape)
        return here


class End(Part):
    """What comes behind the layers. There are few rows of tokens, and one group of cores has no room for them beside the weights."""
    costs = {2: 1/2, 3: 1/3, 5: 1/5}

    def __init__(self, cards, shape, l1=L1):
        super().__init__(cards, shape, l1)
        if not any(self.places(groups, 1) for groups in self.costs):
            self.shape = replace(shape, double=False)

    def divide(self, rows):
        cost, groups = min((cost*-(-rows//self.cores[groups]), groups) for groups, cost in self.costs.items()
                           if self.shape.narrowest >= 2*groups and self.places(groups, 1))
        return [(groups, 0, rows)]

    def run(self, x, order, out, stream, rows):
        """x: [1, 1, patches, dim] in BF16. order: which row of `out` each token gets, or NOBODY: [1, 1, rows, 32]. out: [1, 1, tokens, numbers], the
        bits of BF16 in rows. rows: tiles of tokens."""
        s = self.shape
        n, kinds = len(s.joins), [ACTIVATIONS.get(kind, 3) for _, kind in s.joins]
        self.launch('nn_patch_end', rows, stream, [t.buffer_address() for t in (x, order, out)], x, order, stream.pages, out,
                    cell=CELL, joins=n, normed=s.last is not None, last_eps=np.float32(s.last or 0).view(np.uint32), double=s.double,
                    **{f'outputs{i}': s.outputs[i] if i < n else 0 for i in range(3)}, **{f'kind{i}': kinds[i] if i < n else 3 for i in range(3)})


# What the patches of each card attend to, for Attend.plan(): the rows of tile 0 of its keys that are no patches, and
# [(the tile behind some patches of this card, the first tile of the keys that they see, the one behind the last, who sends them), ...].
# Patches that see several ranges of keys are there for each. Who: 0, or 1+the number of a card, if Wire brings them at the same time.
def spread(n, rows, hidden, ends):
    """Tables for n cards of which each has the `rows` tiles of patches behind those of the last one, and the keys of all. hidden: rows of the first
    tile of all that are no patches. ends: the tile behind the last one of each window."""
    windows = [*zip([0, *ends], ends)]
    return [(hidden, [(min(b, first+rows)-first, a, b, 0) for a, b in windows if a < first+rows and b > first])
            for first in range(0, n*rows, rows)]


def around(shape, room, hidden, used):
    """Those of one window, while Wire brings what the other cards have: each card begins with its own keys, and the others follow in the
    order in which they come. shape: rows and columns of cards. used: how many tiles of patches each has, with room for so many."""
    (down, across), tables = shape, []
    for card, mine in enumerate(used):
        y, x = divmod(card, across)
        order = [card, (y+1) % down*across+x, y*across+(x+1) % across, (y+1) % down*across+(x+1) % across]
        tables.append((hidden, [(mine, i*room, i*room+used[i], 0 if i == card else 1+i) for i in dict.fromkeys(order) if mine and used[i]]))
    return tables


def plans(tables, heads, cores, page, most=MOST, times=1):
    """What every core does for each card and part of the rows, the words of nn_patch_attend_rows.cpp: [cards, parts*page, words]. tables: see spread(). cores:
    of each part, page: so many for each of them have room. most: tiles of rows for which a core has room. times: how often the keys come."""
    tables = [(hidden, np.array(rows, np.int64).reshape(-1, 4)) for hidden, rows in tables]
    for words in WORDS:
        out, need = np.zeros((len(tables), len(cores), page, words), '<u4'), 0
        for card, (hidden, rows) in zip(out, tables):
            patches = int(rows[-1, 0]) if len(rows) else 0
            for i, (some, n) in enumerate(zip(card, cores)):
                given = len(rows), i*patches//len(cores), (i+1)*patches//len(cores), heads, n, most, KEYS, hidden, times, words
                got = backend().rapid_attention(rows.ctypes.data_as(c_void_p), *map(c_int64, given), some.ctypes.data_as(c_void_p))
                if got < 0:
                    raise ValueError(f'no plan for the rows {rows.tolist()}')
                need = max(need, got)
        if need <= words:
            return out.reshape(len(tables), -1, words)
    raise ValueError(f'a core needs {need} words to know its part of {len(rows)} windows')


def alarms(cards, layers):
    """Where the attention of a layer says that its scores were too large, words that are not 0 in its row: [1, 1, layers, a word for each core]."""
    return cards.put(np.zeros((1, 1, layers, ALARMS), '<u4'), cards.tt.uint32, layout=cards.tt.ROW_MAJOR_LAYOUT)


class Attend:
    """The attention: a = softmax(q k'/sqrt(size)) v, every row to its window. It is right if the largest score of every row is between -76 and 76,
    and otherwise says so. It does not say that a score is below -170, which would count as a large one: the least one of the releases was -118 in the layers
    whose largest scores are not too large (tests/test_nn_patches.py). careful: any scores from -600 to 350, but then the cores need all keys twice, and take
    almost twice as long."""
    fine = True                                             # all bits of the keys count. Otherwise they have been rounded to five

    def __init__(self, cards, shape, l1=L1):
        """l1: as for Part"""
        self.cards, self.shape, self.l1, self.workers, self.programs = cards, shape, l1, range(cards.grid.x*cards.grid.y), Kept()
        self.scale = np.float32(shape.size**-.5)

    def most(self, careful):
        """Tiles of rows for which a core has room, beside all that the engine of a model keeps there: 240 KB with one card of Muse Glimmer."""
        rest, row = (size(self.buffers(rows, careful)) for rows in (0, 1))
        return min(MOST, int((self.l1-rest)//(row-rest)))

    def buffers(self, most, careful):
        """Those of the program."""
        n = self.shape.head//TILE
        wide, deep = n+(not self.shape.ones), n+careful                                 # tiles of a value with the ones, of a query with one more number
        return {0: ('bfp8', most*deep), 1: ('bfp8', 2*KEYS*deep), 2: ('bfp8', 2*KEYS*wide), 3: ('bfp8', TOGETHER*KEYS), 4: ('fp32', most*wide), 5: (16, 1),
                7: (16, QUEUE), 8: (4*WORDS[-1]+64, 1), 9: (128, QUEUE), 16: ('bfp8', 8*n)}

    def plan(self, tables, rooms, parts=1, wire=None, careful=False):
        """What every core does in run() for an image, a tensor. tables: for each card, see spread(). rooms: {shape: a tensor of plan()} that an image
        before has left, for this one. parts: programs that share the rows. wire: brings keys during the first of them."""
        cards, all = self.cards, len(self.workers)
        a = plans(tables, self.shape.heads, [all-(wire.cores if wire and not i else 0) for i in range(parts)], all, self.most(careful), 1+careful)
        if a.shape in rooms:
            cards.fill(rooms[a.shape], *a[cards.first:cards.first+cards.per_host])
        else:
            rooms[a.shape] = cards.put(a, cards.tt.uint32, split=0, layout=cards.tt.ROW_MAJOR_LAYOUT)
        return rooms[a.shape]

    def run(self, q, k, v, out, plan, alarm, layer, part=0, wire=None, sent=0, careful=False):
        """All in BFP8. q: [1, heads, patches of this card, head]. k, v: the patches that they attend to, those of this card or of all. out:
        [1, 1, patches of this card, all heads]. alarm: of alarms(). part: which one of plan(). wire: brings the keys and values of the other cards
        meanwhile, the first `sent` tiles of each."""
        workers = self.workers[:-wire.cores] if wire else self.workers
        common = [[*(t.buffer_address() for t in (q, k, v, out, plan)), q.padded_shape[2]//TILE, k.padded_shape[2]//TILE, alarm.buffer_address(), layer,
                   part*len(self.workers), 4*plan.shape[-1], bool(wire)]]
        if wire:
            common.append(wire.numbers(k, v, sent))
        self.programs.run((bool(wire), careful), common, lambda *common: self.build(workers, wire, careful, *common),
                          q, k, v, plan, alarm, *([wire.words] if wire else ()), out)

    def build(self, workers, wire, careful, common, sent=None):
        s, p, small, n = self.shape, Launch(self.cards), TILE_BYTES['bfp8'], self.shape.head//TILE
        most = self.most(careful)
        there, taken, _ = (p.semaphore() for _ in range(3))                             # `taken` is two
        here = wire.send(p, sent) if wire else 0
        room(p, workers, self.buffers(most, careful))
        both = dict(head=n, keys=KEYS, wide_v=n+(not s.ones), together=TOGETHER, abreast=ABREAST, most=most, careful=careful)
        p.move('nn_patch_attend_rows', workers, 0, common=common, small=small, page=4*WORDS[-1], there=there, taken=taken, here=here, **both)
        p.move('nn_patch_attend_out', workers, 1, common=common, heads=s.heads, head=n, small=small, alarm=4*ALARMS)
        p.compute('nn_patch_attend', workers, fidelity='HiFi2', exact=(4,), scale=int(self.scale.view(np.uint32)), fine=self.fine, **both)
        return p
