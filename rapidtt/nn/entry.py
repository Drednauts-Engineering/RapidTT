"""The streams that the draft layer of Qwen4 begins with (multi-token prediction).

    h'[s] = n[s] @ hidden + tokens[t]       n: the four streams of the row before, through one RMS norm. t: the token of this row

A row of the draft stands at the position of those streams, one before that of its token (next.py: follow()). `tokens` is what the embedding of
every token gives behind a norm and a matrix of its own: a table that is made once, when the weights come to the cards.

    entry = Entry(cards, weights, 'draft', hidden, state, eps)
    t = entry.step(s, rows)         # behind the trunk: the rows of a step, each with the one before it. A slot keeps its last rows
    t = entry.last(rows)            # rows that come next: their sequences end before them
    t = entry.again(t, rows)        # the streams of these rows themselves, behind the draft layer
    t, e = entry.chunk(room, y, after, rows)        # the rows of a chunk, each with the token behind it: kernels/nn_entry_chunk.hpp. It keeps the last ones

s, t: streams of gated.py that were read last by a part that is behind all of the layers: their norms are still there. kernels/nn_entry.hpp says
how it works. The weights of `name`, [inputs, outputs]:
    embed_norm, embed       [1, hidden], hidden to hidden: for the embeddings of the model
    hidden_norm, hidden     [1, 4 x hidden], hidden to hidden: for the streams, one behind the other in the norm
"""
from dataclasses import replace

import numpy as np

from .cards import FORMATS
from .embed import Embed
from .gated import STREAMS
from .launch import Launch
from .matrix import Block, Matrix
from .moe import spread
from .rows import STEP, line


class Entry:
    def __init__(self, cards, weights, name, hidden, state, eps=1e-6):
        tt, self.cards, self.hidden, self.parts = cards.tt, cards, hidden, hidden//32
        self.tokens = Embed(cards, weights, table=self._tokens(weights, name, eps))
        self.matrix = Matrix(cards, weights, Block(name+'.hidden', None), loose=True)
        # A tile of 16 rows for every core, four for the scale of each stream: as in gated.py
        scale = np.repeat(weights.values(name+'.hidden_norm').reshape(STREAMS, self.parts, 2, 16), 4, 0).reshape(STREAMS, 4, self.parts, 2, 16)
        self.scale = cards.put(np.ascontiguousarray(scale.transpose(2, 3, 0, 1, 4).reshape(self.parts, -1)), tt.float32, layout=tt.ROW_MAJOR_LAYOUT)
        # For a chunk: a row for the columns c and the stream s in every 4c+s, as the nearest numbers of which the FPU takes all bits
        self.eps, self.all = eps, {}
        scale = np.ascontiguousarray(weights.values(name+'.hidden_norm'), '<f4').reshape(STREAMS, self.parts, 32).swapaxes(0, 1).reshape(1, 1, -1, 32)
        self.of_chunk = cards.put((np.ascontiguousarray(scale).view('<u4')+0x1000 & 0xffffe000).view('<f4'), tt.float32)
        room = tt.TensorSpec(tt.Shape((state.slots*self.parts, 2*STEP*STREAMS*16)), tt.uint32, tt.ROW_MAJOR_LAYOUT, buffer_type=tt.BufferType.DRAM)
        self.ring = state.keep(name+'.hidden', tt.allocate_tensor_on_device(room, cards.mesh))

    def _tokens(self, weights, name, eps, each=1 << 14):
        """[1, 1, tokens, hidden] in BF16, in rows"""
        tt, cards = self.cards.tt, self.cards
        exact = tt.init_device_compute_kernel_config(cards.mesh.arch(), math_fidelity=tt.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        embed, matrix, scale = cards.load(weights, 'embed'), cards.load(weights, name+'.embed'), cards.put(weights.values(name+'.embed_norm')[None, None], tt.float32)
        parts = []
        for first in range(0, embed.shape[-2], each):
            x = tt.typecast(tt.slice(embed, [0, 0, first, 0], [1, 1, min(first+each, embed.shape[-2]), self.hidden]), tt.float32)
            x = tt.multiply(tt.multiply(x, tt.rsqrt(tt.add(tt.mean(tt.multiply(x, x), dim=3, keepdim=True), eps))), scale)
            parts.append(tt.to_layout(tt.linear(x, matrix, dtype=tt.bfloat16, compute_kernel_config=exact), tt.ROW_MAJOR_LAYOUT))
        cards.idle()
        return tt.concat(parts, 2) if len(parts) > 1 else parts[0]

    def step(self, s, rows):
        return self._start(self._normed(s, rows, before=True), rows)

    def last(self, rows):
        return self._start(self._normed(None, rows, before=True), rows)

    def again(self, s, rows):
        return self._start(self._normed(s, rows, before=False), rows)

    def chunk(self, room, y, after, rows):
        """room: gated_chunk.Room, the streams before the last part of the trunk, and what they take of its result y. All for the own rows of
        every card (Cards.share). after: uint32 [1, rows], those of all. Returns a room and what its streams have to take: pass_on() of
        gated_chunk.py does that and reads them. The read must have no inject, for what they take here is for all chunks."""
        tt, p, mine = self.cards.tt, Launch(self.cards), room.streams.shape[2]
        tall, tiles = mine//32, STREAMS*self.parts
        workers = spread(p, min(tall, len(p.all)))
        some = {core: (i*tall//len(workers), (i+1)*tall//len(workers)) for i, core in enumerate(workers)}
        n, last = (tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((1, 1, *shape)), tt.bfloat16, tt.TILE_LAYOUT, buffer_type=tt.BufferType.DRAM),
                                                self.cards.mesh) for shape in ((STREAMS*mine, self.hidden), (STREAMS*64, self.hidden)))
        form = next(name for name, theirs in FORMATS.items() if y.dtype == getattr(tt, theirs))
        for index, format, pages, size in ((0, 'bf16', 2*8*STREAMS, 0), (1, form, 2*8, 0), (2, 'fp32', 2*256, 16), (3, 'fp32', tiles//32, 0),
                                           (4, 'uint32', 1, 2048), (16, 'bf16', tiles, 0), (17, 'fp32', 1, 0), (18, 'bf16', 2*8*STREAMS, 0)):
            p.buffer(index, workers, format, pages, size)
        size, number = dict(parts=self.parts, tall=tall), self.cards.number
        p.move('nn_entry_chunk_read', workers, args=some.get, common=[t.buffer_address() for t in (room.streams, y, room.take, self.of_chunk)], **size)
        p.move('nn_entry_chunk_save', workers, 1, args=some.get, common=[t.buffer_address() for t in (n, last, rows.table, number)], **size)
        p.compute('nn_entry_chunk', workers, args=lambda i: [some[i][1]-some[i][0]], fidelity='HiFi3', full=True, exact=(17,),
                  eps=np.float32(self.eps).view('<u4'), **size)
        p.run(room.streams, y, room.take, self.of_chunk, rows.table, number, last, n)

        last, p = self.cards.sum(last), Launch(self.cards)
        cores = range(self.parts)
        p.buffer(0, cores, 'uint32', 1, page=STREAMS*(2*2048+(STEP+1)*64))
        p.move('nn_entry_keep', cores, common=[t.buffer_address() for t in (rows.table, self.ring, last)], parts=self.parts)
        p.run(last, rows.table, self.ring)
        # Every stream takes all of the tokens: a row of the tile says so for each, as in kernels/nn_gated_chunk.hpp
        if mine not in self.all:
            self.all[mine] = self.cards.put(np.broadcast_to(np.arange(32) % 4 == 0, (1, 1, mine, 32)).astype('f'), tt.float32)
        streams = tt.reshape(self.matrix.chunk(n), (1, STREAMS, mine, self.hidden))
        return replace(room, streams=streams, take=self.all[mine]), self.tokens.chunk(after, own=True)

    def _streams(self, rows):
        """Room for streams, as GatedStreams.begin() makes it."""
        tt, flat = self.cards.tt, line(self.cards, self.hidden, rows.tile)
        tall = tt.ShardSpec(flat.shard_spec.grid, ((STREAMS+1)*rows.tile, 32), tt.ShardOrientation.ROW_MAJOR)
        return tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((1, 1, (STREAMS+1)*rows.tile, self.hidden)), tt.float32, tt.TILE_LAYOUT,
                                                          tt.MemoryConfig(flat.memory_layout, tt.BufferType.L1, tall), tt.Tile((rows.tile, 32))),
                                            self.cards.mesh)

    def _normed(self, s, rows, before):
        """n of these rows, or of those before them: lines with tiles of 32 rows. One has all streams, if it can."""
        tt, cards, cores = self.cards.tt, self.cards, range(self.parts)
        lines = [tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((1, 1, 32, self.hidden)), tt.bfloat16, tt.TILE_LAYOUT,
                                                            line(cards, self.hidden, 32)), cards.mesh) for _ in range(1 if rows.tile == 8 else STREAMS)]
        p = Launch(cards)
        if s is not None:
            p.shard(0, s)
            p.buffer(1, cores, 'fp32', 1, tile=(16, 32))
            for i, x in enumerate(lines):
                p.buffer(16+i, cores, 'bf16', 1) if before else p.shard(16+i, x)
        p.buffer(2, cores, 'uint32', 1, page=rows.most*STREAMS*64)
        size = dict(height=rows.tile, rows=rows.most, parts=self.parts, before=before, alone=s is None, **{k: rows.at[k] for k in ('position', 'slot', 'first')})
        p.move('nn_entry_io', cores, common=[t.buffer_address() for t in (rows.table, self.scale, self.ring, *lines)], **size)
        if s is not None:
            p.compute('nn_entry_compute', cores, full=True, exact=(0, 1), height=rows.tile)
        p.run(*([] if s is None else [s]), rows.table, self.scale, self.ring, *lines)
        return lines

    def _start(self, lines, rows):
        p, t = Launch(self.cards), self._streams(rows)
        sums, tokens = [self.matrix.step(x) for x in lines], self.tokens.step(rows)
        for i, y in enumerate(sums):
            p.shard(4+i, y)
        p.shard(3, tokens), p.shard(16, t)
        p.compute('nn_entry_start', range(self.parts), full=True, height=rows.tile)
        p.run(*sums, tokens, t)
        return t
