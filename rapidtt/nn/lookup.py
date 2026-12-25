"""Attention over the few positions of a long sequence that an index chooses for every row.

The index has one key for every `every` positions: the mean of their projections, normed. A row scores it with index_heads queries,
the sum of w relu(q k) / sqrt(index_dim), and attends to the positions of the budget/every best keys, and to those since the last
whole group, which has no key yet. While a sequence is not longer than the budget, that is all of it.

KV and index keys are in pages of 4,096 positions, which State.table lists for every slot. They stand by position, so rows that
were taken back are written over.

    net = Lookup(cards, weights, 'layers.3.mixer', shape, state)    # state: engine.State
    y = net.step(x, rows)       # x, y: lines [1, 1, tile, hidden]
    y = net.chunk(x, rows)      # x, y: [1, 1, rows, hidden]
    net.note(x, rows)           # what step() or chunk() leaves in KV and in the index, and no attention

KV and the index are on every card, all of it. x is the same on all. In a step each of n cards has 1/n of the heads, and y is its part of the sum:
cards.sum(y). A chunk they divide by its rows, as Cards.share() and Cards.gather() do: a card computes all heads, for an n-th of the rows. So
nothing has to be added up, and what the index chooses is found out once. For that a card has the whole matrices, too:

    net.widen()                 # when the net is made
    y = net.chunk(x, rows, own) # x: all rows, own and y: those of this card

The matrices of `name`, [inputs, outputs]:
    q                   from hidden: heads x dim, or with a gate for every head its query and then its gate, heads x 2 x dim
    kv                  from hidden: for every KV head its key and then its value, kv x 2 x dim
    iq, ik              from hidden: the index_heads x index_dim queries of the index, and index_dim of its key
    out                 heads x dim to hidden
    q_norm, k_norm      [1, dim] the scales of the norms, if there are any (norm)
    iq_norm, ik_norm    index_norm 'rms': [1, index_dim] the scales for queries and key. 'layer': [2, hidden] and [2, index_dim], scale and
                        bias, for what the queries are projected from, and for the key
    share               from hidden: the weight w of every index head, if the shape has them. The sum over the heads is then divided by
                        sqrt(index_heads), which changes no choice

The queries, the keys and those of the index turn by the positions, or if a text can have images (rows.Rows.turn) by three numbers of
every row, which take turns (Shape.sections).

A step is a product with q, kv, iq and ik (or two of them: Lookup), the programs of Attend, and the product with out. A chunk has programs of
its own between them.
"""
from dataclasses import dataclass
from functools import cached_property
import re
from weakref import WeakKeyDictionary

import numpy as np

from .cards import FORMATS
from .launch import Launch
from .matrix import Block, Matrix
from .moe import free
from .rows import STEP, line
from .weights import TILE_BYTES, Part, pack
from ..spec.model import ImageRope

DIM, TILES = 256, 8                 # of a head
PAGE = 4096                         # positions
RECORD = {4: 1088, 1: 320}          # bytes of a page of K or V, by the positions in it. kernels/nn_lookup_write.hpp says what is where
KEYS = 32, 4*1088                   # groups of a page of the index, and its bytes
NUMBERS = 3*32*4                    # bytes: 32 rows have time, row and column, if a text can have images (rows.Rows.turn)
RING = 64, 320                      # positions of which a slot keeps the projections for the index, and the bytes of each
SCORES = 96                         # tiles in FP32 on a core at most, for the scores of the groups. For more, a step chooses in passes.
CHUNKS = 4                          # tiles of 32 positions that a core attends to at a time, and in a batch of a chunk's lists
# What gather() does once for a list takes as long as so many tiles of 32 positions of it, by the positions of a group, if a core has HANDS
# heads. For fewer heads it is less, but K and V have to come all the same. Without a norm and gates it is nothing to speak of.
ENDS = {4: 13, 1: 0}
BOUND = 82                          # logits below this have weights that can be made faster: Attend.gather()
HANDS = 8                           # heads that a core has in gather() at most: their sums are in its L1, twice
PICKED = 224                        # pages of keys, 32 groups each, whose scores pick() keeps in the L1 of a core at most
LATER = 48 << 10                    # bytes of the L1 that others can take after the first program of a chunk: tables for chunks of other sizes, and the like
# Tiles in FP32 on a core for what others send it to add up: so many at most, and with the queries for all rows no more bytes than that.
# Then all buffers of look() end 192 KB below the end of the L1. The tensors of a graph are there.
ROOM, BESIDE = 110, 920_000


def spill_pages(shape, cores, room, context):
    """GDDR pages per core. Only one block at a time can need more score tiles than the cores have."""
    pages = -(-context//(KEYS[0]*shape.every*cores))
    if pages <= room:
        return 0
    kept = (room//6-1)*6                     # the last six tiles stage one batch, as in nn_lookup_pick.hpp
    if pages > min(8*kept, 65536//KEYS[0]):  # one eighth of a tile for the flags, 16 bits for the place of a candidate
        raise ValueError(f'the attention index has no room for the flags of {pages} pages per core')
    return pages-kept


@dataclass(frozen=True)
class Shape:
    hidden: int
    heads: int = 16
    kv: int = 1                     # heads of keys and values
    dim: int = 256
    index_heads: int = 4
    index_dim: int = 128
    index_norm: str = 'rms'         # or 'layer', without the mean
    share: bool = False             # the index heads have weights of their own in every row; otherwise they are 1
    every: int = 1                  # positions of an index key
    budget: int = 2048              # positions
    gate: bool = False              # the output of a head is multiplied by the sigmoid of its gate
    norm: bool = False              # RMS norm of queries and keys
    rope: int = 0                   # values of a query or key, and of those of the index, that turn with the position
    theta: float = 1e4
    sections: tuple | None = None   # of the turns, for the three positions of an image
    eps: float = 1e-6               # of all norms

    @classmethod
    def of(cls, part, hidden):
        """That of a GroupedAttention with an Index (spec/model.py)"""
        rope, index = part.rope, part.index
        turns = (rope.dims, rope.theta, tuple(len(range(i, rope.dims//2, 3)) for i in range(3)) if isinstance(rope, ImageRope) else None) if rope else ()
        return cls(hidden, part.heads, part.kv_heads, part.head_dim, index.heads, index.dim, 'layer' if index.centered else 'rms',
                   index.weighted, index.block, index.keep, part.gated, part.norm is not None, *turns, eps=index.norm_eps)


TURNS = WeakKeyDictionary()         # cards -> the tables that they have: all layers use the same


def turns(cards, positions, dims, theta):
    """cos and sin of every position, [positions, dims], a page for each. The official code has the angles in FP32, and these in BF16."""
    have, key = TURNS.setdefault(cards, {}), (positions, dims, theta)
    if key not in have:
        speed = 1/np.float32(theta)**(np.arange(0, dims, 2, dtype='f')/np.float32(dims))
        angle = np.arange(positions, dtype='f')[:, None]*speed
        u = np.concatenate([np.cos(angle), np.sin(angle)], 1).view('<u4')
        bits = ((u+0x7fff+(u >> 16 & 1)) >> 16).astype('<u2')
        have[key] = cards.put(bits.view('<u4'), cards.tt.uint32, layout=cards.tt.ROW_MAJOR_LAYOUT)
    return have[key]


def centred(matrix, scale, bias):
    """A layer norm and the product behind it: norm(x) @ matrix = (x @ a)/deviation(x)+b. Returns a [inputs, outputs] and b [outputs]."""
    a = matrix*scale[:, None]
    return a-a.mean(0), bias @ matrix


class Centred:
    """A set of weights with another matrix `name`: it has the layer norm of its inputs in it, but for their deviation and the bias."""
    def __init__(self, weights, name, norm):
        self.weights, self.name, self.matrix = weights, name, centred(weights.values(name), *weights.values(norm))[0]

    def __getattr__(self, name):
        return getattr(self.weights, name)

    def part(self, name, *split):
        if name != self.name:
            return self.weights.part(name, *split)
        if split and split[0] is not None:
            raise ValueError(f'{name} is not split')
        return Part(self.matrix.shape, pack(self.matrix, self.weights.format(name)).reshape(-1))


class Attend:
    """What is between the two products: the norms and turns, KV, and attention itself, in three programs (kernels/nn_lookup.hpp).

    The projections p are a line. `at` are the first columns in it, in tiles, of the matrices q, kv, ik, iq and share. With a layer norm iq
    is the matrix of centred(). x is the line that was projected, for this norm. In a chunk, p and x are tiles in GDDR."""
    # Of the products of gather(). In HiFi3 a query and a weight have all of their bits, in HiFi2 they do not have the last one. With the
    # real weights of Qwen4 that makes no difference to be seen.
    fidelity, ahead = 'HiFi2', 2        # ahead: Lookup

    def __init__(self, cards, weights, name, shape, state, chunks='bf16'):
        s, tt, self.chunks = shape, cards.tt, chunks        # chunks: the format of what chunk() gives, bf16 or bfp8
        self.cards, self.shape, self.state, self.cores = cards, shape, state, cards.grid.x*cards.grid.y
        self.kv = max(1, s.kv//cards.n)                     # of a step: the KV heads that this card has queries for, and how many
        self.fans = s.heads//cards.n//self.kv
        self.n, self.left = cards.n, {}                     # cards that divide the rows of a chunk. Rows of one -> bytes of L1 for pick()
        one = s.every == 1                                  # The kernels have two forms: that of Mistral 5, and that of Qwen4.
        if (s.dim, s.index_dim) != (DIM, 128) or s.index_heads not in (4, 8) or self.fans not in (1, 2, 4, 8, 16, 32) or (
                s.every, s.norm, s.rope, s.index_norm, s.share) != ((1, False, 0, 'layer', True) if one else (4, True, 64, 'rms', False)):
            raise ValueError(f'{name}: the kernels do not have the form {s}')
        draft, layer = re.fullmatch(r'(draft\.)?layers\.(\d+)\..+', name).groups()

        def plane(kind, pages, size):
            spec = tt.TensorSpec(tt.Shape((pages, size//4)), tt.uint32, tt.ROW_MAJOR_LAYOUT, buffer_type=tt.BufferType.DRAM)
            return state.keep(f'{draft or ""}{kind}.{layer}', tt.allocate_tensor_on_device(spec, cards.mesh))
        groups = state.pages*PAGE//s.every
        self.keys, self.values = (plane(kind, groups*s.kv, RECORD[s.every]) for kind in ('keys', 'values'))
        self.index = plane('index', groups//KEYS[0], KEYS[1])
        self.block = None if one else plane('block', state.slots*RING[0], RING[1])
        # Tiles with the scales of 32 columns in four rows: for the keys of the index, with their bias 16 rows below, for queries, for K and
        # for the queries for the index. If these have a layer norm in front of them, the four tiles of what they get behind it, a row for
        # a head. Every bank of the GDDR has them all.
        banks, tiles = cards.mesh.dram_grid_size(), [pack(np.repeat(weights.values(f'{name}.{m}').reshape(-1, 32), 4, 0), 'fp32')
                                                     for m in ('ik_norm', *(() if one else ('q_norm', 'k_norm', 'iq_norm')))]
        if one:
            bias = centred(weights.values(name+'.iq'), *weights.values(name+'.iq_norm'))[1].reshape(s.index_heads, s.index_dim)
            tiles.append(pack(np.tile(bias, (32//s.index_heads, 1)), 'fp32'))
        self.scales = cards.put(np.repeat(np.concatenate(tiles), banks.x*banks.y, 0).view('<u4'), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT)
        self.turns = None if one else turns(cards, state.context, s.rope, s.theta)
        self.asks = state.context > s.budget                # whether the index has to choose at all
        if s.norm:                                          # So that exp(logit-base) does not leave FP32, whatever the rows have
            q, k = (np.square(weights.values(f'{name}.{m}')[0]) for m in ('q_norm', 'k_norm'))
            q, k = (np.concatenate([np.maximum(*a[:s.rope].reshape(2, -1)), a[s.rope:]]) for a in (q, k))
            self.most = s.dim**.5*float(np.sqrt(q*k).max())  # The largest logit that there can be
            self.base = max(0., self.most-60)

    # ---- the sizes of a step -------------------------------------------------------------------------------------------
    def _heads(self, most):
        """A row of a tile of queries is a head: (rows of a tile, tiles below each other), for so many rows of a step."""
        span = max(4, self.fans)
        # Give the norm and rotation of each eight heads a core. For a step of 32 rows the cores at the other end are needed for K and V.
        tall = 8 if self.shape.norm and span <= 8 and most <= 16 else min(32, max(8, most*span))
        return tall, -(-most*span//tall)*self.kv

    def _parts(self, most):
        """What a core gets from others in look(), to add up: parts of so many rows, stacked in tiles. (parts in a tile, sums, tiles for one)"""
        stack, pairs, (tall, blocks) = 32//max(4, self.fans), -(-most*self.kv*TILES//self.cores), self._heads(most)
        room = min(ROOM, (BESIDE-64*tall*blocks*TILES)//4096)
        return stack, pairs, min(-(-(self.cores//self.kv)//stack), 2*(room//pairs)//3)

    def _asks(self, rows):
        """Likewise for the queries for the index."""
        heads = rows.most*self.shape.index_heads
        tall = min(32, max(8, heads))
        return tall, -(-heads//tall)

    def _size(self, rows, **more):
        s, numbers = self.shape, rows.turn is not None or 'turn' in rows.at
        if numbers:                                         # The rows do not turn by their positions.
            more.update(rows_end=3*s.sections[1], columns_end=3*s.sections[2])
        return dict(dict(most=rows.most, line_rows=rows.tile, kv=self.kv, fans=self.fans, stored=s.kv, cards=self.cards.n, gate=s.gate, norm=s.norm,
                         every=s.every, budget=s.budget, all=self.cores, tall=self._heads(rows.most)[0], iq_tall=self._asks(rows)[0],
                         asks=s.index_heads, shares=s.share, turns=numbers), **more)

    @staticmethod
    def _addresses(rows, *tensors):
        """Arguments for a kernel. The first one is that of the table."""
        return [0 if t is None else t.buffer_address() for t in (rows.table, *tensors)]

    def _line(self, columns, tile):
        """The memory of a line, and its tiles on a core."""
        memory = line(self.cards, columns, tile)
        return memory, memory.shard_spec.shape[1]//32

    def _everywhere(self, tile, tiles):
        """Tiles of so many rows, and all of them on every core."""
        tt, rows, launch = self.cards.tt, tile*tiles, Launch(self.cards)
        shard = tt.ShardSpec(launch.cores(launch.all), (rows, 32), tt.ShardOrientation.ROW_MAJOR)
        return self._tensor(32, tt.MemoryConfig(tt.TensorMemoryLayout.HEIGHT_SHARDED, tt.BufferType.L1, shard), tile, self.cores*rows)

    def _tensor(self, columns, memory, tile, height):
        tt = self.cards.tt
        spec = tt.TensorSpec(tt.Shape((1, 1, height, columns)), tt.bfloat16, tt.TILE_LAYOUT, memory, tt.Tile((tile, 32)))
        return tt.allocate_tensor_on_device(spec, self.cards.mesh)

    # ---- the programs --------------------------------------------------------------------------------------------------
    def write(self, p, rows, at, x=None, apart=None):
        """K, V and the keys of the index for the rows go to GDDR, if p has them. If it has queries, it returns them and those for the
        index, normed and turned: all of them on every core. apart: a line of its own with ik, iq and share, if p does not have them."""
        s, state, q, iq, asks = self.shape, self.state, None, None, self.asks and 'q' in at
        x = None if s.norm else x
        launch, (tall, blocks), (iq_tall, iq_blocks) = Launch(self.cards), self._heads(rows.most), self._asks(rows)
        everywhere, each, columns = launch.all, self._line(p.shape[-1], rows.tile)[1], 32 if x is None else x.shape[-1]
        x_each = self._line(columns, rows.tile)[1]
        launch.shard(0, p)
        if apart is not None:
            launch.shard(15, apart)
        buffers = [(2, 'bf16', 2, 32), (6, 'bf16', 1, 32), (7, 'fp32', 1, 32), (17, 'bfp8', 2, 32), (18, 'bfp8', KEYS[1]//1088, 32)]
        if s.norm:
            buffers += (3, 'fp32', 1, 32), (4, 'bf16', 1, 32), (8, 'bf16', 1, 32)
        if 'q' in at:
            q, iq = self._everywhere(tall, blocks*TILES), self._everywhere(iq_tall, s.share+iq_blocks*4)
            buffers += (1, 'bf16', TILES, tall), (9, 'bf16', 4, iq_tall), (12, 'fp32', 1, iq_tall), (19, 'bf16', 4, iq_tall)
            if s.norm:
                buffers += (5, 'fp32', 1, tall), (16, 'bf16', TILES, tall), (10, 'fp32', 1, 32), (11, 'bf16', 1, 32)
            else:                                           # sums over the columns of x: of a core, and those of all for a block of rows
                launch.shard(13, x)
                buffers += (20, 'fp32', 1, rows.tile), (14, 'fp32', -(-iq_tall//s.index_heads//4), 32), (10, 'fp32', 4, 32)
        for index, format, tiles, height in buffers:
            launch.buffer(index, everywhere, format, tiles, tile=(height, 32))
        for _ in range(6):
            launch.semaphore()
        size = self._size(rows, width=p.shape[-1]//32, each=each, queries=q is not None, index=asks, centred=asks and not s.norm,
                          x_tiles=columns//32, x_each=x_each, facts='kv' in at, apart=0 if apart is None else apart.shape[-1]//32,
                          apart_each=0 if apart is None else self._line(apart.shape[-1], rows.tile)[1],
                          **{'at_'+m: at.get(m, 0) for m in ('q', 'kv', 'ik', 'iq', 'share')})
        launch.move('nn_lookup_write_io', everywhere, **size,
                    common=self._addresses(rows, state.table, self.keys, self.values, q, self.index, self.block, iq))
        launch.move('nn_lookup_write_tables', everywhere, 1, common=self._addresses(rows, self.scales, self.turns, self.block, p, apart), **size)
        launch.compute('nn_lookup_write_compute', everywhere, common=[*self._addresses(rows), s.eps], full=True,
                       exact=(3, 5, 7, 10, 12, 14), **size)
        launch.run(p, rows.table, state.table, self.scales, *(t for t in (apart, x, self.turns, q, iq, self.block) if t is not None),
                   self.keys, self.values, self.index)
        return q, iq

    def choose(self, iq, rows):
        """The groups of `every` positions that the rows attend to, for look(). Row r has them on core r: how many, and their numbers, the
        smaller ones first. None if no sequence gets longer than the budget."""
        if not self.asks:
            return None
        s, tt, state, most, best = self.shape, self.cards.tt, self.state, rows.most, self.shape.budget//self.shape.every
        launch = Launch(self.cards)
        everywhere = launch.all
        shard = tt.ShardSpec(launch.cores(range(most)), (1, 1+best), tt.ShardOrientation.ROW_MAJOR)
        memory = tt.MemoryConfig(tt.TensorMemoryLayout.HEIGHT_SHARDED, tt.BufferType.L1, shard)
        spec = tt.TensorSpec(tt.Shape((most, 1+best)), tt.uint32, tt.ROW_MAJOR_LAYOUT, memory)
        choice = tt.allocate_tensor_on_device(spec, self.cards.mesh)
        (tall, blocks), pages = self._asks(rows), PAGE//s.every//KEYS[0]
        # One quarter of a long four-row run per card. Behind its 16 tiles of scores a sender has a packet per core of its lane.
        quarters = self.cards.n == 4 and s.every == 1 and most >= 4 and tall >= 4*s.index_heads and state.context >= 131072 and self.cores <= 128
        launch.shard(0, iq)
        for index, format, tiles in (10, 'bfp8', 32), (11, 'bfp8', 32), (5, 'fp32', 2), (16, 'fp32', 2), (17, 'fp32', 1):
            launch.buffer(index, everywhere, format, tiles)
        marks, places, mask = 64*(1+most), most*((self.cores+3)//4*16), 4*8*tall//s.index_heads        # mask: bytes for a tile of scores
        # Exchange the lists by the way of a sum, without adding anything. A piece of a list has a core and a packet of its own.
        divide = 3072                                        # below this a round trip per round costs more than splitting the pages saves
        cards = self.cards.n
        pieces = -(-(best+1)//1024)
        cores = pieces*-(-most//cards)
        across = cards > 1 and cores <= self.cores and (most > 1 or state.context >= divide*32*s.every)
        common, extra, wire = self._addresses(rows, state.table, self.index, choice), [], {}
        if across:
            from .exchange import cut
            exchange = self.cards.exchange
            # 5 to 8 tiles: just one piece per packet. Keep the packets as even as possible.
            each = max(5, -(-(best+1)//(pieces*128)))
            one = cut(cores, 512*each, self.cards.grid.x, exchange.packet)
            assert one[:2] == (1, 1)
            extra = [exchange.area]
            common = [rows.table.buffer_address(), exchange.area.buffer_address(), 0, choice.buffer_address(),
                      *([sum(v << (8*i) for i, v in enumerate(one))]*8), *common[1:3]]
            wire = dict(exchange.shape, line=cores, each=each, tile=8, seats=one[-1], steps=1, line_in=9, pieces=pieces)
            launch.buffer(2, everywhere, 'uint32', wire['seats'], page=wire['header']+wire['packet'])
            launch.buffer(9, everywhere, 'uint32', 1, page=512*each)
            places += 64                                    # boundaries of the list if the cards share a row
        launch.buffer(18, everywhere, 'uint32', 2, page=4096)
        words = {4: marks, 6: max(marks, places), 7: places, 8: max(16*most, 4*best)+64}
        # Tiles of scores: one for four pages of keys and the rows of a block, which get two words for every page, too. As many as there is room for beside all else that is in L1,
        # such as what the memory brings for the router behind this (mistral5.py)
        left = free(self.cards)-sum(b.total_size for b in launch.buffers[1:])-sum(size+63 for size in words.values())
        least = self._scores(-(-state.context//PAGE)*pages, 1)
        if quarters:
            least = max(least, 16-(-self.cores//2)*(self.cards.exchange.shape['header']+4096+64)//4096)
        room = max(least, min(SCORES, self._scores(state.pages*pages+most, blocks), left//(TILE_BYTES['fp32']+mask)))
        masks = mask*room
        words[8] += masks
        launch.buffer(3, everywhere, 'fp32', room)
        for index, size in words.items():
            launch.buffer(index, everywhere, 'uint32', 1, page=-(-size//64)*64)
        for _ in range(7+across):
            launch.semaphore()
        size = self._size(rows, masks=masks, room=room, across=across, divide=divide, quarters=quarters and across, **wire)
        for side in 0, 1:
            launch.move('nn_lookup_choose_io', everywhere, side, side=side, common=common, **size)
        launch.compute('nn_lookup_choose_compute', everywhere, common=self._addresses(rows, *extra), full=True, exact=(3, 5), **size)
        launch.run(iq, rows.table, state.table, self.index, *extra, choice)
        return choice

    def _scores(self, pages, blocks):
        """Tiles of scores on a core at most, for so many pages of keys: tiles() in kernels/nn_lookup_choose.hpp."""
        mine = -(-pages//self.cores)
        parts = 2+mine//(self.shape.budget//self.shape.every//32+1)
        return blocks*((mine+3*parts)//4+1)

    def look(self, p, q, rows, at, choice=None):
        """What the heads of this card give, [1, 1, tile, heads x dim]. choice: of choose()"""
        s, (tall, _), columns = self.shape, self._heads(rows.most), self.kv*self.fans*DIM
        # In a step of any width a list has the same parts: those for which there is room in the widest one. For the sums over them are rounded.
        (stack, pairs, _), deep = self._parts(rows.most), self._parts(STEP)[2]
        chunks = -(-(s.budget//4+1)//(deep*stack*8))           # size_of() in nn_lookup_look.hpp, in tiles
        if chunks > CHUNKS:
            raise ValueError(f'a core cannot add up what a budget of {s.budget} needs')
        memory, each = self._line(columns, rows.tile)
        out = self._tensor(columns, memory, rows.tile, rows.tile)
        launch = Launch(self.cards)
        everywhere = launch.all
        launch.shard(0, q)
        launch.shard(19, out)
        for index, format, tiles, height in ((1, 'bfp8', 2*chunks*TILES, 32), (2, 'bfp8', 2*chunks*TILES, 32), (3, 'fp32', chunks, tall),
                                             (4, 'fp32', pairs*(deep+(deep+1)//2), 32), (5, 'fp32', each, rows.tile),
                                             (6, 'bf16', each, rows.tile), (16, 'fp32', 2, tall), (17, 'fp32', 2*TILES, tall),
                                             (18, 'fp32', 2, tall)):
            if s.gate or index != 6:
                launch.buffer(index, everywhere, format, tiles, tile=(height, 32))
        # What a mover has read and has to sort: records, and the numbers of groups
        records = 8*chunks*4//s.every
        room = records*RECORD[s.every]+64+-(-records*4//64)*64
        for index in (7, 8):
            launch.buffer(index, everywhere, 'uint32', 1, page=room)
        for _ in range(4 if s.every == 4 and rows.most >= 4 else 2):     # K and V of one piece can go to more than one core
            launch.semaphore()
        size = self._size(rows, chunks=chunks, parts=deep*stack, out_each=each, width=p.shape[-1]//32,
                          each=self._line(p.shape[-1], rows.tile)[1], at_q=at['q'])
        # K and V of the rows take as long to come as all the rest, and longer if the memory brings weights at the same time
        told = self.cards.ahead.wake(launch, rows, everywhere, 0) if self.cards.ahead else []
        for noc, plane in enumerate((self.keys, self.values)):
            mine = [] if noc else told
            launch.move('nn_lookup_look_io', everywhere, noc, values=noc, told=len(mine)//3, **size,
                        common=[*self._addresses(rows, self.state.table, plane, choice, p, self.cards.number), *mine])
        launch.compute('nn_lookup_look_compute', everywhere, common=self._addresses(rows), full=True, exact=(4, 5), **size)
        launch.run(p, q, rows.table, self.state.table, self.cards.number, self.keys, self.values, *([] if choice is None else [choice]), out)
        return out

    # ---- the programs for a whole chunk --------------------------------------------------------------------------------
    def _whole(self, name, p, rows, at, tensors, buffers, rooms=(), flags=0, fidelity='HiFi4', exact=True, compute=(), **size):
        """nn_lookup_NAME_io on both NoCs, and nn_lookup_NAME_compute, on all cores. tensors: what they read and write, that comes last.
        The kernels get their addresses, and those of p. buffers: (index, format, tiles), rooms: others, (index, pages, bytes). exact: what is in FP32
        goes to DST as it is. The way through the FPU is much shorter, but it leaves 11 bits of a number. compute: more arguments for the
        kernel that computes. They are for all heads."""
        s, number, launch = self.shape, self.cards.number, Launch(self.cards)
        for index, format, n in buffers:
            launch.buffer(index, launch.all, format, n)
        for index, n, size_ in rooms:
            launch.buffer(index, launch.all, 'uint32', n, page=size_)
        for _ in range(flags):
            launch.semaphore()
        size = self._size(rows, kv=s.kv, fans=s.heads//s.kv, width=p.shape[-1]//32,
                          **{'at_'+m: at.get(m, 0) for m in ('q', 'kv', 'ik', 'iq', 'share')}, **size)
        addresses = self._addresses(rows, number, *tensors, p, rows.turn)
        for noc in 0, 1:
            launch.move(f'nn_lookup_{name}_io', launch.all, noc, common=addresses, values=noc, **size)
        launch.compute(f'nn_lookup_{name}_compute', launch.all, common=[*addresses[:2], s.eps, *compute], fidelity=fidelity, full=True,
                       exact=[index for index, format, _ in buffers if exact and format == 'fp32'], **size)
        launch.run(rows.table, number, p, *(t for t in (rows.turn, *tensors) if t is not None))

    def _words(self, n):
        """So many words in the L1 of every core"""
        tt, launch = self.cards.tt, Launch(self.cards)
        shard = tt.ShardSpec(launch.cores(launch.all), (1, n), tt.ShardOrientation.ROW_MAJOR)
        memory = tt.MemoryConfig(tt.TensorMemoryLayout.HEIGHT_SHARDED, tt.BufferType.L1, shard)
        spec = tt.TensorSpec(tt.Shape((self.cores, n)), tt.uint32, tt.ROW_MAJOR_LAYOUT, memory)
        return tt.allocate_tensor_on_device(spec, self.cards.mesh)

    def facts(self, p, rows, at):
        """write() without the queries, for all rows of a chunk: kernels/nn_lookup_facts.hpp"""
        s = self.shape
        buffers, pages = [(0, 'bf16', 2*TILES), (17, 'bfp8', 2*TILES), (6, 'bf16', 8), (7, 'fp32', 1), (18, 'bfp8', 4)], []
        if s.norm:
            buffers += (8, 'fp32', 1), (9, 'bf16', 2), (10, 'fp32', 1), (12, 'bf16', 2)
            pages = [(11, 1, 32*2*s.rope+NUMBERS)]
        tensors = self.state.table, self.scales, self.block, self.turns, self.index, self.keys, self.values
        self._whole('facts', p, rows, at, tensors, buffers, [(13, 1, 32//s.every*RECORD[s.every]), *pages], cards=1)

    # The others are for the rows of this card, and p and x have only these.
    def _blocks(self, rows):
        """Of 32 rows"""
        return rows.most//self.n//STEP

    def _teams(self, rows):
        """For pick(): for how many pages of keys a core has room, for how many blocks it works at a time, and how many tiles the records of
        the cores for a block need, 8 each"""
        left = self.left.setdefault(rows.most, free(self.cards)-LATER)          # the same for all programs of these rows
        team = self.team(self.shape, self._blocks(rows), self.cores, left, self.state.context)
        spill_pages(self.shape, self.cores, team[0], self.state.context)
        return team

    @staticmethod
    def team(s, blocks, cores, left, context):
        pages = -(-context//(KEYS[0]*s.every))
        fewest = max(1, s.budget//s.every//KEYS[0])         # pages of keys that a block sees
        shares = 2+(blocks*(fewest+blocks//s.every+1)//cores+1)//fewest
        for room in range(PICKED, 0, -8):
            # Pass::size leaves one record free: no team needs more than all cores and this one.
            landed = -(-min(-(-pages//room)+2, cores+1)//8)
            buffers, rooms = Attend._picking(s, room, shares, landed, spill=pages > cores*room)
            if sum(n*TILE_BYTES[format] for _, format, n in buffers)+sum(n*page for _, n, page in rooms) <= left:
                return room, shares, landed
        raise MemoryError('no room for the attention index in L1')

    @staticmethod
    def _picking(s, room, shares, landed, x='bf16', spill=False):
        """The buffers of a core in pick(). x: the format of the rows"""
        heads = s.index_heads*4
        buffers = [(0, 'bf16', heads), (1, 'bf16', heads), (2, 'bfp8', 16), (3, 'bfp8', 16), (4, 'fp32', room), (5, 'fp32', 1),
                   (6, 'fp32', shares), (7, 'fp32', shares+landed), (10, 'fp32', 1), (16, 'fp32', 2), (17, 'fp32', shares)]
        rooms = [(18, 2, 4096), (19, 1, 5120*shares), (20, 1, 2560*shares), (21, 1, 256*shares), (22, 1, 64*(8*landed+1)),
                 (23, 1, max(4*Attend._page(s), 5120))]
        if spill:
            rooms += [(i, 1, 64) for i in (24, 25, 26)]   # just the flags: the tiles reuse the end of cb_scores
        if s.norm:
            return [*buffers, (8, 'fp32', 1), (9, 'bf16', 2)], [*rooms, (11, 1, 32*2*s.rope+NUMBERS)]
        return [*buffers, (11, 'bf16', 1), (12, x, 12), (13, 'fp32', 1), (14, 'fp32', 4), (15, 'bf16', 1)], rooms

    @staticmethod
    def _page(s):
        """Bytes of a page of the lists"""
        return 2*4*32*CHUNKS//s.every

    def _lists(self, rows):
        """Room for what the blocks of 32 rows look at, and for how long these lists are: kernels/nn_lookup_lists.hpp"""
        s, tt, blocks = self.shape, self.cards.tt, self._blocks(rows)
        # At most every row has a whole budget of its own, and the rows see themselves. Every core of a team can leave a tile half empty.
        batches, page = min(self.state.context, 32*s.budget)//(32*CHUNKS)+2+2*self._teams(rows)[2], self._page(s)
        spec = tt.TensorSpec(tt.Shape((blocks*batches, page//4)), tt.uint32, tt.ROW_MAJOR_LAYOUT, buffer_type=tt.BufferType.DRAM)
        return tt.allocate_tensor_on_device(spec, self.cards.mesh), self._words(4*-(-blocks//self.cores)), batches, page

    def pick(self, p, rows, at, x, lists):
        """What the rows of a chunk look at, for gather(): kernels/nn_lookup_pick.hpp. lists: of _lists()"""
        (lists, lengths, batches, _), (room, shares, landed) = lists, self._teams(rows)
        tt = self.cards.tt
        spill = spill_pages(self.shape, self.cores, room, self.state.context)
        buffers, rooms = self._picking(self.shape, room, shares, landed, 'bfp8' if x.dtype == tt.bfloat8_b else 'bf16', spill)
        tensors = self.state.table, self.scales, self.index, self.turns, x, lists, lengths
        if spill:
            spec = tt.TensorSpec(tt.Shape((self.cores*spill, 1024)), tt.uint32, tt.ROW_MAJOR_LAYOUT, buffer_type=tt.BufferType.DRAM)
            tensors += (tt.allocate_tensor_on_device(spec, self.cards.mesh),)
        self._whole('pick', p, rows, at, tensors, buffers, rooms, flags=8, fidelity='HiFi2', cards=self.n, room=room, shares_most=shares,
                    landed=landed, x_tiles=x.shape[-1]//32, chunks=CHUNKS, batches=batches, index=self.asks, spill=spill)

    def gather(self, p, rows, at, lists):
        """look() for a chunk: kernels/nn_lookup_gather.hpp. lists: what pick() has filled"""
        s, state, blocks, hands, tiles = self.shape, self.state, self._blocks(rows), min(self.shape.heads//self.shape.kv, HANDS), CHUNKS*TILES
        lists, lengths, batches, page = lists
        # When cores share K, they can put the mask alongside it in the second pass, once for all heads of the lane.
        folded = not s.norm and s.heads//s.kv > hands
        keys = tiles+CHUNKS*folded
        buffers = [(1, 'bf16', hands*TILES), (2, 'bfp8', 2*keys), (3, 'bfp8', 2*tiles), (4, 'bf16', 4*CHUNKS), (5, 'fp32', hands*TILES),
                   (6, 'fp32', hands), (16, self.chunks, self.ahead*TILES), (17, 'fp32', hands*(TILES+1+(not s.norm))), (25, 'bfp8', 1 if s.norm else CHUNKS)]
        if s.gate:
            buffers += (7, 'bf16', self.ahead*TILES),
        if s.norm:
            buffers += (0, 'bf16', self.ahead*TILES), (8, 'fp32', 1), (9, 'bf16', 4), (10, 'fp32', 1)
        else:
            buffers += (13, 'fp32', hands), (14, 'fp32', hands), (26, 'bf16', hands), (27, 'fp32', 2)
            if folded:
                buffers += (28, 'bf16', 1),
        groups, brought = 32*CHUNKS//s.every, -(-CHUNKS*hands//(s.heads//s.kv))*32//s.every         # of a batch, and of these a core gets from GDDR
        rooms = [(12, 3, page-4*groups), *((i, 1, 64) for i in (15, 18, 19)), (20, 1, -(-2*4*blocks//64)*64),
                 *((i, 2, brought*RECORD[s.every]) for i in (21, 22)), *((i, 1, -(-max(3*4*groups, 16*blocks)//64)*64) for i in (23, 24))]
        if s.norm:
            rooms += (11, 1, 32*2*s.rope+NUMBERS),
        if folded:
            rooms += (29, 1, 64),
        tt = self.cards.tt
        spec = tt.TensorSpec(tt.Shape((1, 1, blocks*STEP, s.heads*DIM)), getattr(tt, FORMATS[self.chunks]), tt.TILE_LAYOUT, tt.DRAM_MEMORY_CONFIG)
        out = tt.allocate_tensor_on_device(spec, self.cards.mesh)
        # kernels/nn_lookup_weigh.hpp. bounded: from the smallest logit to the largest one, with all positions together, no power of two leaves FP32.
        bounded = s.norm and self.most < BOUND
        shift = self.most*np.log2(np.e)-125 if bounded else 512+127-2.0972658921-(self.base if s.norm else 0)*np.log2(np.e)
        tensors = state.table, self.scales, self.keys, self.turns, self.values, lists, lengths, out
        exact = not s.norm or 8*blocks*s.kv < self.cores    # A list goes on in many cores, and what each of them cuts off adds up.
        self._whole('gather', p, rows, at, tensors, buffers, rooms, flags=5, fidelity=self.fidelity, exact=exact, compute=[float(shift)], cards=self.n,
                    hands=hands, phases=int(self.fidelity[-1]), bounded=bounded, blocks=blocks, chunks=CHUNKS, batches=batches, index=self.asks,
                    end=ENDS[s.every]*hands//HANDS)
        return out

    # ---- all of them ---------------------------------------------------------------------------------------------------
    def step(self, p, rows, at, x=None, apart=None):
        """For the rows of a step. Returns what look() does, or nothing if p has no queries. apart: of write()"""
        q, iq = self.write(p, rows, at, x, apart)
        if q is not None:
            choice = self.choose(iq, rows)
            del iq, apart                                   # They have to leave the L1 before look() comes.
            return self.look(p, q, rows, at, choice)

    def chunk(self, p, rows, at, x=None):
        """What all heads give for the rows of this card, [1, 1, rows/n, heads x dim], when facts() has been there for all rows. p has their queries,
        and x is what these were made of."""
        lists = self._lists(rows)
        if self.asks:
            self.pick(p, rows, at, x, lists)
        return self.gather(p, rows, at, lists)


class Lookup:
    def __init__(self, cards, weights, name, shape, state, loose=False, chunks='bf16', gives='bf16', apart=False, ahead=2):
        """loose: of the products of a chunk (matrix.py). chunks: the format of what the last of them gets, bf16 or bfp8. gives: of its result. apart: where
        q and kv alone fit a ring, a step projects them and what the index gets in two products. Then the first one is `mix`, whose
        weights the memory can bring (ahead.py). ahead: heads for whose queries, gates and results a core has room in Attend.gather() while they come
        and go. One takes as long as two, and 41 KB less of L1."""
        self.cards, self.name, self.attend = cards, name, Attend(cards, weights, name, shape, state, chunks)
        self.attend.ahead = ahead
        facts, asks = ([Block(f'{name}.{m}', None) for m in of] for of in (('kv', 'ik'), ('iq', 'share')[:self.attend.asks*(1+shape.share)]))
        if asks and shape.index_norm == 'layer':
            weights = Centred(weights, name+'.iq', name+'.iq_norm')
        self.product = lambda blocks, **how: Matrix(cards, weights, blocks, loose=loose, **how)
        self.parts, self.gives = (facts, [name+'.q', *asks], Block(name+'.out', 'inputs')), gives
        self.out = self.product(self.parts[2], deep=True, chunks=gives)         # deep: for ahead.py
        q, kv, index = shape.heads//cards.n*(1+shape.gate)*TILES, 2*shape.kv*TILES, 4*(1+shape.index_heads)+shape.share        # tiles of a line
        self.whole = self.index = None
        self.leaves = self.out                              # the product of a step that leaves the last core alone, for what goes beside it
        # With columns of zeros q and kv fit the 96 cores of the ring of the linear attention: the 160 of Qwen4 on two cards, which would take 80, and
        # those of Nano on several, where all projections are one column a core, but reading them there takes longer than the ring and a product more
        few = cards.n > 1 and q+kv+index <= self.attend.cores
        ringed = self.attend.cores >= 96 and (few or cards.n == 2 and q+kv == 160)
        self.index_first = False
        if apart and (ringed or -(-(q+kv+index)//self.attend.cores) > -(-(q+kv)//self.attend.cores)):
            self.project = self.mix = self.product([name+'.q', facts[0]], deep=True, **(dict(cores=96, padding=1/5) if ringed else {}))
            if ringed:
                self.leaves = self.mix                      # the memory has all the time of the attention for what somebody asks it for there
            # So few columns are on two rows of cores, and all that these read has to come over the two wires there: 16 us. Several cores for a column take 7
            self.index = self.product([facts[1], *asks], cores=next(n*index for n in (4, 2, 1) if n*index <= self.attend.cores))
            # Behind q and kv it would read while the memory still pushes what their product has made room for: 14 us, not 11 on Nano or 9 on Qwen4
            self.index_first = cards.n > 1
        else:
            # Flash on four cards: two BFP8 columns of q and kv per core, but only one BF16 column of the index for as many bytes.
            spread = (q+kv, index) == (80, 37) and self.attend.asks and self.attend.cores >= 78
            if spread:
                spread = [weights.format(name+'.'+m) for m in ('q', 'kv', 'ik', 'iq', 'share')] == ['bfp8']*2+['bf16']*3
            self.project = self.product([name+'.q', *facts, *asks], cores=40 if spread else 0)

    @cached_property
    def facts(self):
        """For note(): without the queries."""
        return self.product(self.parts[0])

    def widen(self):
        """What chunk() needs on several cards. A net with chunks asks for it when it is made: later nobody counts this memory."""
        if self.cards.n > 1 or self.index:
            _, asks, out = self.parts
            self.whole = self.facts, self.product(asks, whole=True), self.product(out, whole=True, chunks=self.gives)

    def at(self, matrix):
        return {name.removeprefix(self.name+'.'): column for name, column in matrix.at.items()}

    def step(self, x, rows, beside=None):
        """beside(): launches what goes together with the product `leaves` (Matrix.beside)."""
        early = self.leaves is not self.out
        return self.out.beside(self._attend(x, rows, beside if early else None), None if early else beside)

    def _attend(self, x, rows, beside=None):
        if not self.index:
            return self.attend.step(self.project.step(x), rows, self.at(self.project), x)
        if self.index_first:
            iq, p = self.index.step(x), self.project.beside(x, beside)
        else:
            p, iq = self.project.beside(x, beside), self.index.step(x)
        return self.attend.step(p, rows, {**self.at(self.project), **self.at(self.index)}, x, iq)

    def chunk(self, x, rows, own=None):
        """own: of x the rows of this card, if there are several. The result has only these."""
        if not self.whole:                                  # one product for all
            p, at = self.project.chunk(x), self.at(self.project)
            self.attend.facts(p, rows, at)
            return self.out.chunk(self.attend.chunk(p, rows, at, x))
        facts, asks, out = self.whole
        self.attend.facts(facts.chunk(x), rows, self.at(facts))
        return out.chunk(self.attend.chunk(asks.chunk(own), rows, self.at(asks), own))

    def note(self, x, rows):
        product, attend = (self.facts.chunk, self.attend.facts) if rows.chunk else (self.facts.step, self.attend.step)
        attend(product(x), rows, self.at(self.facts))
