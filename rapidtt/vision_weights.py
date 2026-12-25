"""The weights of the encoder of images as the cards compute with them: the same names and the same order for every release.

A matrix is [inputs, outputs], as in nn/weights.py. Its bias, NAME.bias, and the scale of a norm are rows. What a release does not have
is not there. N counts the layers.

    embed       3*patch*patch -> dim        a patch is its red in reading order, its green and its blue, from -1 to 1
    table       table*table -> dim          the learned positions, row by row
    first       norm of the patches before the first layer
    N.norm1
    N.qk        dim -> 2*heads*head         a head of the queries, that head of the keys, the next of both
    N.v         dim -> heads*head
    N.out       heads*head -> dim
    N.norm2
    N.up        dim -> inner                swiglu: 2*inner, a tile of the gate and a tile of what it multiplies in turns
    N.down      inner -> dim
    last        norm behind the last layer
    join.0...   the matrices of the projection. A token is its patches in reading order, one behind the other

A head takes whole tiles, with zeros behind what the release has. The two numbers of a query or key that turn together are neighbours,
and the first half of these pairs turns with the row of the patch, the second with its column. The releases have the pairs in other
orders. The same order for queries and keys changes no product of the two. DeepSeek V4.1 keeps its own, where the two are half a head
apart.
"""
from dataclasses import dataclass
from functools import partial

import numpy as np

TILE = 32


def head(v):
    """Numbers of a head on the cards."""
    return -(-v.dim//v.heads//TILE)*TILE


@dataclass(frozen=True)
class Names:
    """Those of a release, without .weight and .bias."""
    embed: str
    layer: str                      # with {} for its number
    norm1: str
    qkv: tuple[str, ...]            # one matrix or three
    out: str
    norm2: str
    up: tuple[str, ...]             # with swiglu the gate comes first, in the same matrix or in one of its own
    down: str
    last: str
    join: tuple[str, ...]
    first: str | None = None
    table: str | None = None
    patch: tuple[int, ...] = (3,)   # what a patch has before its rows of pixels: an image is a film that shows the same picture twice, 2
    apart: bool = True              # the two numbers that turn together are half a head apart. False: they are neighbours
    columns_first: bool = False     # the first pairs turn with the column
    by_patch: bool = False          # the inputs of the projection are the patches one behind the other. Otherwise the first number of
                                    # every patch, the second...


RELEASES = dict(
    deepseek=Names('vision.patch_embed.proj', 'vision.blocks.{}.', 'norm1', ('attn.wqkv',), 'attn.wo', 'norm2', ('mlp.w1',), 'mlp.w2',
                   'vision.norm', ('aligner.w1', 'aligner.w2')),
    qwen=Names('model.visual.patch_embed.proj', 'model.visual.blocks.{}.', 'norm1', ('attn.qkv',), 'attn.proj', 'norm2',
               ('mlp.linear_fc1',), 'mlp.linear_fc2', 'model.visual.merger.norm',
               ('model.visual.merger.linear_fc1', 'model.visual.merger.linear_fc2'), table='model.visual.pos_embed', patch=(3, 2),
               by_patch=True),
    mistral=Names('vision_encoder.patch_conv', 'vision_encoder.transformer.layers.{}.', 'attention_norm',
                  ('attention.wq', 'attention.wk', 'attention.wv'), 'attention.wo', 'ffn_norm', ('feed_forward.w1', 'feed_forward.w3'),
                  'feed_forward.w2', 'pre_mm_projector_norm',
                  ('patch_merger.merging_layer', 'vision_language_adapter.w_in', 'vision_language_adapter.w_out'),
                  first='vision_encoder.ln_pre', apart=False),
    muse=Names('model.vision_tower.patch_embedder.patch_embedding', 'model.vision_tower.layers.{}.', 'norm1',
               ('attn.q_proj', 'attn.k_proj', 'attn.v_proj'), 'attn.proj', 'norm2', ('mlp.fc1',), 'mlp.fc2',
               'model.vision_tower.ln_post', ('model.vision_adapter.fc1', 'model.vision_adapter.fc2', 'model.vision_projection'),
               first='model.vision_tower.ln_pre', table='model.vision_tower.patch_embedder.position_embedding_table', patch=(2, 3),
               columns_first=True))


def tensors(v, release):
    """(name, values in FP32) of all, one after the other. v: the Vision. release(name): a tensor of the official weights in FP32.
    `name in release` says whether there is one."""
    names, size, r = RELEASES[v.scaling], v.dim//v.heads, v.merge**2
    pairs = np.arange(size).reshape(2, -1).T if names.apart else np.arange(size).reshape(-1, 2)
    if names.columns_first:
        pairs = np.roll(pairs, size//4, 0)
    turned, plain = np.arange(size) if v.scaling == 'deepseek' else pairs.ravel(), np.arange(size)

    def heads(order, first=0):
        """The numbers of every head in this order, [heads, head]. first: where they begin among the outputs."""
        none = 1 << 40                                      # a number that is not there: zero
        return np.pad(first+np.arange(v.heads)[:, None]*size+order, ((0, 0), (0, head(v)-size)), constant_values=none)

    def turns(n, width):
        """The numbers up to n: `width` of the first half, `width` of the second..."""
        return np.arange(n).reshape(2, -1, width).swapaxes(0, 1).ravel()

    def take(a, index):
        return a if index is None else np.concatenate([a, np.zeros_like(a[:1])])[np.minimum(index, len(a))]

    def matrix(name, *sources, outputs=None, inputs=None, change=None):
        w = np.concatenate([release(s+'.weight') for s in sources])
        w = (change(w) if change else w).reshape(len(w), -1)
        yield name, take(take(w, outputs).T, inputs)
        if sources[0]+'.bias' in release:
            yield name+'.bias', take(np.concatenate([release(s+'.bias') for s in sources]), outputs)[None]

    def norm(name, source):
        yield name, release(source+'.weight')[None]
        if source+'.bias' in release:
            yield name+'.bias', release(source+'.bias')[None]

    def one_picture(w):
        """Both frames of a patch show it."""
        w = w.reshape(len(w), *names.patch, -1)
        return w.sum(1+names.patch.index(2)) if 2 in names.patch else w

    yield from matrix('embed', names.embed, change=one_picture)
    if names.table:
        yield 'table', release(names.table+'.weight')
    if names.first:
        yield from norm('first', names.first)
    for i in range(v.layers):
        at, mine = names.layer.format(i), partial('{}.{}'.format, i)
        qkv = [at+n for n in names.qkv]
        yield from norm(mine('norm1'), at+names.norm1)
        yield from matrix(mine('qk'), *qkv, outputs=np.stack([heads(turned), heads(turned, v.dim)], 1).ravel())
        yield from matrix(mine('v'), *qkv, outputs=heads(plain, 2*v.dim).ravel())
        yield from matrix(mine('out'), at+names.out, inputs=heads(plain).ravel())
        yield from norm(mine('norm2'), at+names.norm2)
        yield from matrix(mine('up'), *(at+n for n in names.up), outputs=turns(2*v.inner, TILE) if v.activation == 'swiglu' else None)
        yield from matrix(mine('down'), at+names.down)
    yield from norm('last', names.last)
    for i, name in enumerate(names.join):
        by_patch = None if i or names.by_patch else np.arange(v.dim*r).reshape(v.dim, -1).T.ravel()
        yield from matrix(f'join.{i}', name, inputs=by_patch)


def is_matrix(name, values):
    """Whether it can be rounded to a block format. The rest is small, or takes the pixels as they are."""
    return len(values) > 1 and name not in ('embed', 'table')
