"""The keys and values that the layers of a draft model have of the text. The rows of a step give them, those that stay and those that are taken
back: whoever comes to the same position later writes over them.

    context = Context(cards, layers, eps, factors, at)      # layers: the attention.Attention of every layer, which reads them
    context.step(x, rows, angles)                           # x: a line with the keys and values of all layers, as the projections give them

The keys are normed, multiplied by their factors and turned like those of the drafts. One program does it for all layers: a core has a KV head.
"""
import numpy as np

from .launch import Launch


class Context:
    def __init__(self, cards, layers, eps, factors, at):
        """factors: [layers, dim], of the numbers of a key. at: for each layer the first tile columns of its keys and values in the line."""
        self.cards, self.layers, self.eps, self.at = cards, layers, eps, at
        self.cores = len(layers)*layers[0].kv
        if self.cores > cards.grid.x*cards.grid.y:
            raise ValueError(f'{self.cores} KV heads need as many cores')
        rows = np.zeros((len(layers), 1, 32, factors.shape[1]), 'f')
        rows[:, 0] = factors[:, None]
        self.factors = cards.put(rows, cards.tt.bfloat16)

    def step(self, x, rows, angles):
        """angles: attention.Angles, which has found those of the step."""
        p, tile, cores = Launch(self.cards), (32, 32) if rows.tile == 32 else (16, 16), range(self.cores)
        for index, format, pages in ((0, 'bf16', 4), (1, 'bf16', 4), (2, 'bf16', 4), (3, 'fp32', 4), (4, 'fp32', 4), (16, 'bfp8', 8)):
            p.buffer(index, cores, format, pages, tile=tile)
        p.buffer(5, cores, 'uint32', 1, page=512)
        caches = [t for a in self.layers for t in (a.keys, a.values)]
        common = [rows.table.buffer_address(), x.buffer_address()]
        for a, at in zip(self.layers, self.at):
            common += [*at, a.keys.buffer_address(), a.values.buffer_address()]
        shape = dict(rows=rows.tile, kv=self.layers[0].kv)
        p.move('nn_context_move', cores, 0, common=common, most=rows.most, window=self.layers[0].shape.window,
               each=x.memory_config().shard_spec.shape[1]//32, **shape)
        p.move('nn_context_read', cores, 1, common=[t.buffer_address() for t in (rows.table, angles.tensor, self.factors)], most=rows.most, **shape)
        p.compute('nn_context_compute', cores, common=[self.eps], full=True, exact=(3, 4), **shape)
        p.run(x, rows.table, angles.tensor, self.factors, *caches)
