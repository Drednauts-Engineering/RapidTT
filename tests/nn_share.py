"""What one of n cards has of a Mistral 5, as a small model for one card: some of the blocks, 1/n of the heads, of the inner values and of the
words. Its answers mean nothing. But its programs are those of a card of n, but for the sums over the cards, so one card shows whether they fit and
how long they take.

    spec, weights = share(model.load(path), Weights(folder), 4, [0, 3, 4, 5, 6])
"""
from dataclasses import replace

import numpy as np

from rapidtt.nn.weights import Part
from rapidtt.spec.model import LinearAttention, Mixture

OUTPUTS = 'mixer.q', 'mixer.k', 'mixer.v', 'mixer.z', 'mixer.a', 'mixer.b', 'shared.up', 'dense.up', 'head'
INPUTS = 'mixer.out', 'shared.down', 'dense.down', 'embed'          # of the embeddings the first words


def share(model, weights, n, blocks):
    def of(part):
        return part and replace(part, inner=part.inner//n)

    def ffn(part):
        return replace(part, expert=of(part.expert), shared=of(part.shared)) if isinstance(part, Mixture) else of(part)

    def mixer(part):
        return replace(part, heads=part.heads//n, **(dict(key_heads=part.key_heads//n) if isinstance(part, LinearAttention) else {}))

    def some(layers):
        return tuple(replace(layer, mixer=mixer(layer.mixer), ffn=ffn(layer.ffn)) for layer in layers)
    small = replace(model, vocab=model.vocab//n, layers=some(model.layers[i] for i in blocks), draft=replace(model.draft, layers=some(model.draft.layers)))
    return small, Share(model, weights, n, blocks)


class Share:
    """The form of rapidtt.nn.weights.Weights"""
    def __init__(self, model, weights, n, blocks):
        self.model, self.weights, self.n, self.blocks = model, weights, n, blocks

    def _name(self, name):
        """In the set, the layer, and what it is there."""
        if name.startswith('draft.layers.'):
            i, what = name.split('.', 3)[2:]
            return name, self.model.draft.layers[int(i)], what
        if not name.startswith('layers.'):
            return name, None, name
        _, i, what = name.split('.', 2)
        return f'layers.{self.blocks[int(i)]}.{what}', self.model.layers[self.blocks[int(i)]], what

    def format(self, name):
        return self.weights.format(self._name(name)[0])

    def inner(self, i, n):
        return i, n

    def shape(self, name):
        full, layer, what = self._name(name)
        inputs, outputs = self.weights.shape(full)
        if what in ('mlp.up', 'mlp.down'):
            own = layer.ffn.expert.inner//self.n
            return (inputs, own) if what == 'mlp.up' else (layer.ffn.experts*own, outputs)
        cut = what in ('mixer.taps', 'mixer.decay', 'mixer.norm') and isinstance(layer.mixer, LinearAttention)
        return inputs//self.n if what in INPUTS else inputs, outputs//self.n if what in OUTPUTS or cut else outputs

    def tiles(self, name):
        full, layer, what = self._name(name)
        tiles = self.weights.tiles(full)
        if what == 'mlp.down':
            tiles = tiles.reshape(layer.ffn.experts, -1, *tiles.shape[1:])[:, :layer.ffn.expert.inner//self.n//32]
            return tiles.reshape(-1, *tiles.shape[2:])
        inputs, outputs = (-(-x//32) for x in self.shape(name))
        return tiles[:inputs, :outputs]

    def values(self, name):
        full, layer, what = self._name(name)
        x = self.weights.values(full)
        if isinstance(getattr(layer, 'mixer', None), LinearAttention):
            if what == 'mixer.taps':                    # of the queries, the keys and the values, side by side
                a = layer.mixer
                ends = np.cumsum([a.key_heads*a.key_dim, a.key_heads*a.key_dim*a.updates, a.heads*a.value_dim*a.updates])
                return np.concatenate([part[:, :part.shape[1]//self.n] for part in np.split(x, ends[:-1], 1)], 1)
            if what in ('mixer.decay', 'mixer.norm'):
                return x[:, :x.shape[1]//self.n]
        return x

    def part(self, name, split=None, i=0, n=1):
        if n > 1:
            raise ValueError('this is for one card')
        shape, tiles = self.shape(name), np.ascontiguousarray(self.tiles(name))
        return Part(tuple(shape), tiles.reshape(-1))
