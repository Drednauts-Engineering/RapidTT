"""Muse Glimmer 1.5 as a set of converted weights, and in it DFlash-2, its draft model, which is a release of its own.

A matrix is [inputs, outputs], the heads in the order of the release. Where no format is given here, the level of precision has it:

    embed               [tokens, hidden] bf16       the rows of the release behind the RMS norm that the model gives them
    embed_rms           [1, tokens] fp32            what that norm divided them by: the draft model reads embed*embed_rms
    layers.L.norms      [4, hidden] bf16            scales of the norms before and behind the attention, before and behind the
                                                    feed-forward part. The release has them less 1
    layers.L.mixer.*    q, gate [hidden, heads x dim], k, v [hidden, kv heads x dim], out [heads x dim, hidden]
    layers.L.ffn.*      gate, up [hidden, inner], down [inner, hidden]
    norm                [1, hidden] bf16
    head                [hidden, tokens]
    draft.into          [taps x hidden, hidden]     reads the residuals of the model that the draft model taps, one behind the other
    draft.into_norm     [1, hidden] bf16            scale of the norm of the result
    draft.L.norms       [2, hidden] bf16            before the attention, before the feed-forward part
    draft.L.mixer.*     as above without the gate, and norms [2, dim] bf16: the scales for queries and for keys
    draft.L.ffn.*       as above
    draft.L.mixer_conv.*, draft.L.ffn_conv.*        the convolutions before and behind the attention, the feed-forward part
        kernel          [hidden, 4 x groups]        what the input adds to `base`, the same for all numbers of a group
        base            [4, hidden] bf16            before the part: of this row, of the one before it; behind the part: the same two
    draft.norm          [1, hidden] bf16
    draft.before        [tokens, rank] bf16         the walk through the candidates: of the token before, ...
    draft.after         [tokens, rank] bf16         ... of the one that may follow, ...
    draft.hidden        [hidden, rank] bf16         ... and of the row

The encoder of images is not in it.

calibrate() takes the second moments of the inputs of the matrices from texts, for the 4 bits of the level `standard`: on a card of this host if it has one
(moments.py), else on the CPU (glimmer_cpu.py).
"""
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from rapidtt.spec import CONFIG, model as models, precision

from . import calibration_inputs, texts as reading
from .fit import Moments
from .release import Converter, Release, fp32

RELEASES = '', '-dflash2'           # behind the name of the model
NEAREST = 'bfp8',                   # formats that are rounded to the nearest even where there are moments, as the sets so far were made
LENGTH = 2048                       # tokens of a text that stand together: the window of every layer is at least as long


def matrices(c, name, at, gated, file):
    """Of a layer. The two models name them alike."""
    for x in ('q', 'k', 'v', 'gate')[:3+gated]:
        c.matrix(f'{name}.mixer.{x}', f'{at}.self_attn.{x}_proj', file=file)
    c.matrix(name+'.mixer.out', at+'.self_attn.o_proj', file=file)
    for x in ('gate', 'up', 'down'):
        c.matrix(f'{name}.ffn.{x}', f'{at}.mlp.{x}_proj', file=file)


def body(c, model, layers):
    """The model without its draft model."""
    text, file, release = 'model.language_model.', 'ends', c.r
    table = release.raw(text+'embed_tokens.weight')
    rms = np.concatenate([np.sqrt(np.square(fp32(table[i:i+8192])).mean(-1, dtype='d')+model.norm_eps)
                          for i in range(0, len(table), 8192)]).astype('f')
    c.write('embed', table.shape, lambda rows: fp32(table[rows])/rms[rows, None], file, 'bf16')
    c.vectors('embed_rms', rms, format='fp32', file=file)
    c.norm('norm', text+'norm', file, 'bf16')
    c.matrix('head', 'lm_head', file=file)
    for i in layers:
        name, at, file = f'layers.{i}', f'{text}layers.{i}', f'layer-{i:02d}'
        c.vectors(name+'.norms', *(1+release(f'{at}.{x}_layernorm.weight') for x in (
            'input', 'post_attention', 'pre_feedforward', 'post_feedforward')), format='bf16', file=file)
        matrices(c, name, at, model.layers[i].mixer.gated, file)


def convert(out, formats, model, layers, moments, release, draft):
    """layers: which ones of the model. The rest of it and the draft model are always there."""
    body(Converter(release, out, formats, moments), model, layers)

    c, file = Converter(draft, out, formats, moments), 'draft'
    c.matrix('draft.into', 'fc', file=file)
    c.norm('draft.into_norm', 'hidden_norm', file, 'bf16')
    for i, layer in enumerate(model.draft.layers):
        name, at = f'draft.{i}', f'layers.{i}'
        c.vectors(name+'.norms', *(draft(f'{at}.{x}_layernorm.weight') for x in ('input', 'post_attention')), format='bf16', file=file)
        matrices(c, name, at, layer.mixer.gated, file)
        c.vectors(name+'.mixer.norms', *(draft(f'{at}.self_attn.{x}_norm.weight') for x in 'qk'), format='bf16', file=file)
        for mine, theirs in dict(mixer='attention', ffn='mlp').items():
            c.matrix(f'{name}.{mine}_conv.kernel', f'{at}.{theirs}_conv.kernel_projection', file=file)
            c.vectors(f'{name}.{mine}_conv.base', *np.concatenate(draft(f'{at}.{theirs}_conv.base_kernel')), format='bf16', file=file)
    c.norm('draft.norm', 'norm', file, 'bf16')
    for mine, theirs in dict(before='predecessor', after='successor').items():
        c.table('draft.'+mine, f'candidate_selector.{theirs}_codebook', file, 'bf16')
    c.matrix('draft.hidden', 'candidate_selector.hidden_projection', format='bf16', file=file)


# ---- calibration ---------------------------------------------------------------------------------------------------------
def fits(formats):
    """Whether the level has matrices that are rounded for texts."""
    return any(formats.of(f'layers.0.{x}') not in NEAREST for x in ('mixer.q', 'mixer.out', 'ffn.up', 'ffn.down'))


def widest(model):
    """Inputs of the matrix that has most of them among those that are fitted."""
    return model.layers[0].ffn.inner


def tokenizer(release):
    from rapidtt.formats.glimmer import Tokenizer
    return Tokenizer(release.folder)


def counted(chunks):
    """What every row counts: 0 if an earlier text begins with all up to it, as with the same system prompt, else 1."""
    begun, out = set(), []
    for chunk in chunks:
        key, new = 0, np.ones(len(chunk), 'f')
        for i, token in enumerate(chunk[:512]):
            key = hash((key, int(token)))
            new[i] = key not in begun
            begun.add(key)
        out.append(new)
    return np.concatenate(out)


def has_card():
    """Whether this machine has a card, and this Python the TT-NN to use it."""
    return find_spec('ttnn') is not None and any(Path('/dev/tenstorrent').glob('[0-9]*'))


def calibrate(release, cache, texts=None, model=None, card=None):
    """The moments of the inputs of the matrices in cache/moments, as fit.Moments. texts: (kind, text), None: the standard ones. It goes on where an
    earlier call with the same texts stopped. card: take one (None: if there is one)."""
    model = model or models.load(CONFIG/'models/muse-glimmer-1.5.json')
    encode = tokenizer(release).encode
    chunks, record = calibration_inputs.inputs(reading.standard() if texts is None else texts, lambda t: encode(t, add_bos=True), LENGTH, 1 << 40)
    ids, ends = np.concatenate([np.asarray(c) for c in chunks]), np.cumsum([len(c) for c in chunks])
    counts, cache = counted(chunks), Path(cache)
    about = dict(texts=record, rows=int(counts.sum()), weights='official', rows_weighted='all of the same size')
    if has_card() if card is None else card:
        on_card(release, cache, model, ids, ends, counts, about)
    else:
        from . import glimmer_cpu
        glimmer_cpu.collect(glimmer_cpu.Glimmer(release, model), cache/'moments', about|dict(device='cpu'), ids, ends, counts,
                            say=lambda line: print(line, flush=True))
    return Moments(cache/'moments')


def on_card(release, cache, model, ids, ends, counts, about):
    """moments.py on one card, from a set of the model in BFP8 that is made in cache/high first."""
    from rapidtt.nn.cards import Cards
    from rapidtt.nn.weights import Weights

    from . import glimmer_layers, moments
    from .resume import Resumable
    high = cache/'high'
    if not (high/'index.json').exists():
        formats = precision.load(CONFIG/'precision/muse-glimmer-1.5/high.json', None)
        out = Resumable(high, dict(model='muse-glimmer-1.5', level='high', releases=release.revision), formats.definition)
        body(Converter(release, out, formats, {}), model, range(model.depth))
        out.close()
    cards = Cards()
    try:
        layers = glimmer_layers.Glimmer(cards, Weights(high), model, ids, ends, counts)
        moments.collect(layers, cache/'moments', about|dict(device='card', weights='high'), minutes=1e9)
    finally:
        cards.close()
