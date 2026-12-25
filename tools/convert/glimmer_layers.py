"""A layer of Muse Glimmer 1.5 for moments.py, which says what its parts are for. rapidtt/nets/glimmer.py has the formulas.

A text is not longer than the window of any layer, so all layers have the same attention, but for the RoPE.
"""
import numpy as np

from .moments import ROWS, Layers, rows_of


class Glimmer(Layers):
    def __init__(self, cards, weights, model, ids, ends, counts):
        super().__init__(cards, weights, ids, ends, counts)
        self.model, self.depth, dims = model, model.depth, model.layers[0].mixer.head_dim
        rope, = {layer.mixer.rope for layer in model.layers if layer.mixer.rope}
        angles = [np.tile(np.outer(g.position, rope.theta**-(np.arange(0, dims, 2)/dims)), 2).astype('f') for g in self.groups]
        self.turns = [(self.put(np.cos(a)), self.put(np.sin(a))) for a in angles]

    def reads(self, l):
        if l == self.depth:
            return {'head': 'head'}
        parts = {'mixer.q': 'mixer', 'mixer.k': 'mixer', 'mixer.v': 'mixer', 'mixer.gate': 'mixer', 'mixer.out': 'out',
                 'ffn.gate': 'ffn', 'ffn.up': 'ffn', 'ffn.down': 'down'}
        return {f'layers.{l}.{name}': part for name, part in parts.items()}

    def begin(self, i):
        g = self.groups[i]
        x = rows_of(self.weights, 'embed', g.tokens)
        x[len(g.rows):] = 0
        return self.put(x)

    def layer(self, l):
        tt, eps = self.tt, self.model.norm_eps
        if l == self.depth:
            last, = self.scales('norm')

            def finish(i, x, see):
                x = self.rms(x, eps, last)
                see('head', x)
                return x
            return finish
        layer, at, norms = self.model.layers[l], f'layers.{l}.', self.scales(f'layers.{l}.norms')
        m, post = layer.mixer, layer.residual.post_eps
        project = self.matrix(*(at+'mixer.'+name for name in ('q', 'k', 'v', 'gate')))
        out, up, down = self.matrix(at+'mixer.out'), self.matrix(at+'ffn.gate', at+'ffn.up'), self.matrix(at+'ffn.down')
        q, kv, inner = m.heads*m.head_dim, m.kv_heads*m.head_dim, layer.ffn.inner
        config = tt.SDPAProgramConfig(compute_with_storage_grid_size=self.cards.grid, q_chunk_size=128, k_chunk_size=256,
                                      exp_approx_mode=False)

        def part(x, first, end):
            return tt.slice(x, [0, 0, 0, first], [1, 1, ROWS, end])

        def step(i, x, see):
            y = self.rms(x, eps, norms[0])
            see('mixer', y)
            y = self.product(y, project)
            *a, v = tt.experimental.nlp_create_qkv_heads(part(y, 0, q), part(y, q, q+2*kv), num_heads=m.heads, num_kv_heads=m.kv_heads,
                                                         transpose_k_heads=False)
            a = [self.rms(h, eps) for h in a]
            if m.rope:
                a = [tt.experimental.rotary_embedding_hf(h, *self.turns[i], is_decode_mode=False, compute_kernel_config=self.exact)
                     for h in a]
            a = tt.transformer.scaled_dot_product_attention(
                *map(self.half, (*a, v)), is_causal=True, cu_window_seqlens=self.groups[i].cuts, scale=m.norm.queries/m.head_dim**.5,
                program_config=config, compute_kernel_config=self.exact)
            a = tt.multiply(tt.typecast(tt.experimental.nlp_concat_heads(a), tt.float32), tt.sigmoid(part(y, q+2*kv, 2*q+2*kv)))
            see('out', a)
            x = tt.add(x, self.rms(self.product(a, out), post, norms[1]))
            y = self.rms(x, eps, norms[2])
            see('ffn', y)
            y = self.product(y, up)
            y = tt.multiply(tt.silu(part(y, 0, inner)), part(y, inner, 2*inner))
            see('down', y)
            return tt.add(x, self.rms(self.product(y, down), post, norms[3]))
        return step
