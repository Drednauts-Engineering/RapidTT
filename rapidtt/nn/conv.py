"""The convolutions of DFlash-2 before and behind a part of a layer: over a row and the one before it in its run.

    conv = Conv(cards, weights, 'draft.0.mixer_conv')
    change = conv.change(z)                     # z: the line that goes into the part
    y = part(conv.step(z, change, 0, rows))
    y = conv.step(y, change, 1, rows)           # y has to be the sum over the cards

    out[r] = (base[0]+change[r, 0]) * x[r] + (base[1]+change[r, 1]) * x[r-1]                # the first row of a run has no x[r-1]

of every number of a row by itself. `base` are the weights NAME.base [4, hidden], two rows for each side of the part. The changes are z times
the matrix NAME.kernel [hidden, 4 x groups]: 16 numbers beside each other have the same.
"""
import numpy as np

from .launch import Launch
from .matrix import Block, Matrix
from .rows import line

GROUP = 16


class Conv:
    def __init__(self, cards, weights, name):
        base, (hidden, changes) = f'{name}.base', weights.shape(f'{name}.kernel')
        self.cards, self.groups = cards, hidden//GROUP
        if self.groups % GROUP or changes != 4*self.groups:
            raise ValueError(f'{name}.kernel is {hidden} x {changes}')
        self.kernel = Matrix(cards, weights, Block(f'{name}.kernel', None))
        # On the core of a column, all rows for it: [cores, 4, tiles, 32] in BF16, two of them in a word.
        tt, shard = cards.tt, line(cards, hidden).shard_spec
        rows = weights.values(base)
        cores = shard.grid.num_cores()
        words = (np.ascontiguousarray(rows, '<f4').view('<u4') >> 16).astype('<u2').reshape(4, cores, -1).transpose(1, 0, 2).reshape(cores, -1)
        spread = tt.ShardSpec(shard.grid, (1, words.shape[1]//2), tt.ShardOrientation.ROW_MAJOR)
        self.base = cards.put(np.ascontiguousarray(words).view('<u4'), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT,
                              memory=tt.MemoryConfig(tt.TensorMemoryLayout.HEIGHT_SHARDED, tt.BufferType.L1, spread))

    def change(self, z):
        """A line with what z adds to the kernels of its rows, on both sides."""
        return self.kernel.step(z)

    def step(self, x, change, side, rows):
        """side: 0 before the part, 1 behind it. rows: rows.Rows, which says where a run begins."""
        tt, cards, tall = self.cards.tt, self.cards, x.shape[-2]
        memory = x.memory_config()
        each, cores = memory.shard_spec.shape[1]//32, range(memory.shard_spec.grid.num_cores())
        y = tt.allocate_tensor_on_device(tt.TensorSpec(x.shape, tt.bfloat16, tt.TILE_LAYOUT, memory, tt.Tile((tall, 32))), cards.mesh)
        p, tile = Launch(cards), (32, 32) if tall == 32 else (16, 16)       # two faces of 8 rows as one of 16
        for index, tensor in (0, x), (16, y):
            p.shard(index, tensor)
            p.buffers[-1].format_descriptors = [tt.CBFormatDescriptor(index, tensor.dtype, 64*tall, tt.TileDescriptor(*tile))]
        for index, pages in (1, each), (2, 2), (3, 1):
            p.buffer(index, cores, 'bf16', pages, tile=tile)
        shape = dict(rows=tall, each=each)
        p.move('nn_conv_io', cores, common=[rows.table.buffer_address(), x.buffer_address(), change.buffer_address()], most=rows.most,
               at=2*side*self.groups, groups=self.groups, each_in=change.memory_config().shard_spec.shape[1]//32, **shape)
        p.compute('nn_conv_compute', cores, common=[self.base.buffer_address()+side*2*each*64], full=True, **shape)
        p.run(x, change, rows.table, self.base, y)
        return y
