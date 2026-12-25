"""Qwen4-35B-A3B as a set of converted weights, and the table of its n-grams, which is the same for every set.

A set has the names that the parts of rapidtt/nn read, and every matrix as [inputs, outputs]:

    embed                   [tokens, hidden]
    layers.L.mixer_read.*   how a part reads the residual streams: norm [1, streams x hidden], down [streams x hidden, rank],
                                up [rank, streams x hidden], and inject [streams x hidden, streams] for what it writes to them.
                                down and inject have the scale of the norm and 1/streams in them (nn/gated.py)
    layers.L.mixer.*        of a linear attention what nn/delta.py names, of a sparse one what nn/lookup.py does
    layers.L.moe_read.*     as mixer_read
    layers.L.moe.router     [hidden, experts+1]: the last output, through a sigmoid, is the weight of the shared expert
    layers.L.experts.*      up [experts x hidden, 2 x inner], the gate first and then up; down [experts x inner, hidden]
    layers.L.shared.*       up [hidden, 2 x inner], down [inner, hidden]
    layers.L.ngram.*        key [n-grams, streams x hidden], value [n-grams, hidden], the scales key_norm, query_norm, conv_norm
                                [1, streams x hidden], taps [taps, streams x hidden], the oldest token first
    read.*                  norm, down, up: what the head reads
    head                    [hidden, tokens]
    draft.*                 the draft layer (MTP): embed_norm [1, hidden], hidden_norm [1, streams x hidden], embed and hidden
                                [hidden, hidden], layers.0.* like those of a layer, read.*, and head, its own copy of the head in fewer bits

The scales of the norms are what the norm multiplies with. The release stores them less 1, but for that of the linear attention.

The table is one file, ngrams.bin, with a row of 136 bytes for each of the release: the exponents of its 8 groups of 16 numbers and
then the 128 numbers in a byte each, both as in a tile in BFP8. ngrams.json says how many rows there are.

calibrate() takes what every layer gives its experts from texts, on the CPU (tests/reference/qwen4_moments.py), for the 4 bits of the experts of the level
`standard`. Everything else is rounded to the nearest.
"""
import json
import os
from pathlib import Path
import shutil

import numpy as np

from rapidtt.nn.weights import SET_LAYOUT, TILE
from rapidtt.spec import CONFIG, model as models

from . import calibration_inputs, texts as reading, tiles, turned
from .release import AT_ONCE, Converter, Release, fp32

RELEASES = '',                      # behind the name of the model
NEAREST = 'bfp8',
LENGTH = 2048                       # tokens of a text that stand together, as in the texts of the sets so far
TOP = 'model.language_model.'
SHARD = TOP+'layers.{}.ple.ple_embedding.ngram_embedding.shard_{}.weight'


class Tensors:
    """The weights of a release under the names of a set, in FP32 and without any rounding."""
    def __init__(self, release):
        self.r, self.shapes, self.made, self.stacks = release, {}, {}, {}
        self.depth = 1+max(int(name[len(TOP):].split('.')[1]) for name in release.where if name.startswith(TOP+'layers.'))
        self.put('embed', release.where[TOP+'embed_tokens.weight'][2],
                 lambda first, end: self.r.raw(TOP+'embed_tokens.weight')[first:end])
        for l in range(self.depth):
            self.layer(f'layers.{l}', f'{TOP}layers.{l}.')
        self.streams('read', TOP+'hyper_connection_mixer')
        self.matrix('head', 'lm_head')
        self.norm('draft.embed_norm', 'mtp.pre_fc_norm_embedding'), self.norm('draft.hidden_norm', 'mtp.pre_fc_norm_hidden')
        self.matrix('draft.embed', 'mtp.fc_embedding'), self.matrix('draft.hidden', 'mtp.fc_hidden')
        self.layer('draft.layers.0', 'mtp.layers.0.')
        self.streams('draft.read', 'mtp.hyper_connection_mixer')
        self.matrix('draft.head', 'lm_head')

    def __iter__(self):
        return iter(self.shapes)

    def __contains__(self, name):
        return name in self.shapes

    def __call__(self, name, first=0, end=None):
        """The weight, or only its inputs from `first` to `end`."""
        return fp32(self.made[name](first, self.shapes[name][0] if end is None else end))

    def expert(self, name, i):
        """The inputs of expert i, of up or down."""
        n = self.stacks[name]
        return self(name, i*n, (i+1)*n)

    # ---- where the weights come from
    def put(self, name, shape, make):
        self.shapes[name], self.made[name] = tuple(shape), make

    def matrix(self, name, *sources, scale=None):
        """Matrices with the same inputs, side by side. A source is a tensor, or part of its outputs: (tensor, first, end). scale: a
        factor for every input."""
        parts = [(s, 0, None) if isinstance(s, str) else s for s in sources]
        cut = [self.r.raw(s+'.weight')[a:b] for s, a, b in parts]

        def make(first, end):
            x = np.concatenate([c[:, first:end] for c in cut]) if len(cut) > 1 else cut[0][:, first:end]
            return x.T if scale is None else fp32(x.T)*scale[first:end, None]
        self.put(name, (cut[0].shape[1], sum(len(c) for c in cut)), make)

    def stack(self, name, source):
        """One matrix for every expert, below each other."""
        x = self.r.raw(source)
        n, outputs, inputs = x.shape

        def make(first, end):
            if first//inputs == (end-1)//inputs:
                return x[first//inputs, :, first%inputs:(end-1)%inputs+1].T
            return x.swapaxes(1, 2).reshape(n*inputs, outputs)[first:end]
        self.put(name, (n*inputs, outputs), make)
        self.stacks[name] = inputs

    def vectors(self, name, make):
        x = np.atleast_2d(make())
        self.put(name, x.shape, lambda first, end: x[first:end])

    def norm(self, name, source):
        self.vectors(name, lambda: 1+self.r(source+'.weight'))

    def taps(self, name, source):
        self.vectors(name, lambda: self.r(source+'.weight')[:, 0].T)

    def streams(self, name, source):
        self.norm(name+'.norm', source+'.hc_norm')
        norm = self(name+'.norm')[0]
        scale = norm*self.shapes['embed'][1]/len(norm)
        self.matrix(name+'.down', source+'.input_mix_weight_down', scale=scale), self.matrix(name+'.up', source+'.input_mix_weight_up')
        if source+'.block_inject_weight.weight' in self.r:
            self.matrix(name+'.inject', source+'.block_inject_weight', scale=scale)

    def layer(self, name, at):
        if at+'ple.key_proj.weight' in self.r:
            for part in 'key', 'value':
                self.matrix(f'{name}.ngram.{part}', f'{at}ple.{part}_proj')
            for part in 'key', 'query', 'conv':
                self.norm(f'{name}.ngram.{part}_norm', f'{at}ple.norm_{part}')
            self.taps(name+'.ngram.taps', at+'ple.conv1d')
        self.streams(name+'.mixer_read', at+'attn_hyper_connection')
        if at+'linear_attn.A_log' in self.r:
            self.linear(name+'.mixer', at+'linear_attn.')
        else:
            self.sparse(name+'.mixer', at+'self_attn.')
        self.streams(name+'.moe_read', at+'mlp_hyper_connection')
        self.matrix(name+'.moe.router', at+'mlp.gate', at+'mlp.shared_expert_gate')
        self.stack(name+'.experts.up', at+'mlp.experts.gate_up_proj'), self.stack(name+'.experts.down', at+'mlp.experts.down_proj')
        self.matrix(name+'.shared.up', at+'mlp.shared_expert.gate_proj', at+'mlp.shared_expert.up_proj')
        self.matrix(name+'.shared.down', at+'mlp.shared_expert.down_proj')

    def linear(self, name, at):
        qkv, v = self.r.where[at+'in_proj_qkv.weight'][2][0], self.r.where[at+'in_proj_z.weight'][2][0]
        q = (qkv-v)//2
        for part, first, end in ('q', 0, q), ('k', q, 2*q), ('v', 2*q, qkv):
            self.matrix(f'{name}.{part}', (at+'in_proj_qkv', first, end))
        for part in 'zab':
            self.matrix(f'{name}.{part}', f'{at}in_proj_{part}')
        self.matrix(name+'.out', at+'out_proj'), self.taps(name+'.taps', at+'conv1d')
        self.vectors(name+'.decay', lambda: np.stack([self.r(at+'A_log'), self.r(at+'dt_bias')]))
        self.vectors(name+'.norm', lambda: np.tile(self.r(at+'norm.weight'), self.r.where[at+'A_log'][2][0]))

    def sparse(self, name, at):
        kv, dim = self.r.where[at+'k_proj.weight'][2][0], self.r.where[at+'k_norm.weight'][2][0]
        self.matrix(name+'.q', at+'q_proj'), self.matrix(name+'.out', at+'o_proj')
        self.matrix(name+'.kv', *((f'{at}{part}_proj', i, i+dim) for i in range(0, kv, dim) for part in 'kv'))
        both, key = (self.r.where[f'{at}indexer.{x}.weight'][2][0] for x in ('index_qk_proj', 'k_layernorm'))
        for part, first, end in ('iq', 0, both-key), ('ik', both-key, both):
            self.matrix(f'{name}.{part}', (at+'indexer.index_qk_proj', first, end))
        for mine, theirs in dict(q_norm='q_norm', k_norm='k_norm', iq_norm='indexer.q_layernorm', ik_norm='indexer.k_layernorm').items():
            self.norm(f'{name}.{mine}', at+theirs)


def file_of(name):
    """The file of a weight in its set: one for the experts of a layer, one for the rest of it."""
    draft = name.startswith('draft.')
    if not draft and not name.startswith('layers.'):
        return 'ends'
    return ('draft' if draft else f'layer-{int(name.split(".")[1]):02d}')+('-experts' if '.experts.' in name else '')


def convert(out, formats, model, layers, moments, release):
    """layers: only these, but always what is before and behind them."""
    c, tensors = Converter(release, out, formats, moments), Tensors(release)
    for name in tensors:
        if not name.startswith('layers.') or int(name.split('.')[1]) in layers:
            shape, format = tensors.shapes[name], c.format(name)
            if getattr(moments, 'whole', False) and name in moments:       # they read the weights themselves (Experts)
                if not out.has(name, shape, format):
                    out.add_tiles(name, moments[name](None, format), shape, format, file_of(name))
                continue
            c.write(name, shape, lambda rows: tensors(name, rows.start, rows.stop), file_of(name),
                    step=tensors.stacks.get(name))                          # an expert at a time
    turned.write(c, release.raw('lm_head.weight').T)


# ---- calibration ---------------------------------------------------------------------------------------------------------
def fits(formats):
    """Whether the level has matrices that are rounded for texts."""
    return formats.of('layers.0.experts.up') not in NEAREST


def widest(model):
    """Inputs of the matrix that has most of them among those that are fitted: an expert."""
    return model.hidden


def tokenizer(release):
    from rapidtt.formats.qwen4 import Tokenizer
    return Tokenizer(release.folder)


class Experts:
    """What rounds the experts of the layers, as fit.Moments rounds other matrices. up and down of a layer are rounded together, one process for each of
    OMP_NUM_THREADS."""
    whole = True                        # it takes all of a matrix at once, and reads the weights itself

    def __init__(self, release, folder, about, model):
        from tests.reference.qwen4 import Exact
        self.weights, self.folder, self.about, self.model, self.done = Exact(release), Path(folder), about, model, {}

    def __contains__(self, name):
        part = name.split('.')
        return len(part) == 4 and part[0] == 'layers' and part[2] == 'experts' and (self.folder/f'x-{int(part[1]):02d}.npy').exists()

    def moment(self, name):
        """The second moment of what the head reads, for turned.py. An earlier calibration has none."""
        path = self.folder/f'{name}.npy'
        return np.load(path, 'r') if name == 'head' and path.exists() else None

    def __getitem__(self, name):
        from tests.reference import qwen4_moments as reference
        _, l, _, which = name.split('.')

        def make(_, format):
            assert format == 'bfp4', format
            if int(l) not in self.done:
                s = reference.shapes(self.model, self.model.layers[int(l)])[1]
                self.done = {int(l): reference.rounded(self.weights, s, int(l), [self.folder])}       # the next layer does not need this one
            return self.done[int(l)][which == 'down']
        return make


def calibrate(release, cache, texts=None, model=None):
    """What every layer gives its experts, in cache/inputs, as an Experts. texts: (kind, text), None: the standard ones. It goes on where an earlier
    call with the same texts stopped."""
    from tests.reference import qwen4_moments as reference
    model = model or models.load(CONFIG/'models/qwen4-35b-a3b.json')
    chunks, record = calibration_inputs.inputs(reading.standard() if texts is None else texts, tokenizer(release).encode, LENGTH, 1 << 40)
    cache = Path(cache)
    inputs, about = cache/'inputs', dict(texts=record, rows=record['rows'], weights='official', device='cpu')
    if not (inputs/f'x-{model.depth-1:02d}.npy').exists():
        cache.mkdir(parents=True, exist_ok=True)
        (cache/'texts.json').write_text(json.dumps(dict(seqs=[list(map(int, c)) for c in chunks], names=[d['kind'] for d in record['documents']])))
        reference.inputs(release.folder, cache/'texts.json', inputs, cache/'state', model)
        shutil.rmtree(cache/'state')
        os.remove(cache/'texts.json')
    return Experts(release, inputs, about, model)


# ---- the table of the n-grams ------------------------------------------------------------------------------------------
def pack_rows(x):
    """Rows [rows, width] in BFP8: the exponents of the groups of 16 numbers, then a byte for every number."""
    rows, width = x.shape
    down, across = -(-rows//TILE), -(-width//TILE)
    t = tiles.pack(np.pad(fp32(x), ((0, down*TILE-rows), (0, across*TILE-width))), 'bfp8').reshape(down, across, -1)
    # a tile is four faces of 16 x 16, a face has a group in every row
    exponents = t[..., :64].reshape(down, across, 2, 2, 16).transpose(0, 2, 4, 1, 3).reshape(down*TILE, -1)
    codes = t[..., 64:].reshape(down, across, 2, 2, 16, 16).transpose(0, 2, 4, 1, 3, 5).reshape(down*TILE, -1)
    return np.concatenate([exponents[:rows, :width//16], codes[:rows, :width]], 1)


def write_table(folder, shards, about):
    """ngrams.bin and ngrams.json. shards: the rows, [rows, width] each."""
    rows, width = sum(map(len, shards)), shards[0].shape[1]
    each, step, path = width//16+width, AT_ONCE//width, Path(folder)/'ngrams.bin'
    with open(path, 'wb') as f:
        f.truncate(rows*each)

    def write(shard, first, at):
        made = pack_rows(shard[first:first+step])
        with open(path, 'r+b') as f:
            f.seek((at+first)*each)
            f.write(made.data)
    begin = np.cumsum([0, *map(len, shards)])
    jobs = [(shard, first, at) for shard, at in zip(shards, begin) for first in range(0, len(shard), step)]
    list(tiles.workers().map(write, *zip(*jobs)))
    path.with_suffix('.json').write_text(json.dumps(dict(layout=SET_LAYOUT, definition=1, about=about, rows=rows, width=width, format='bfp8')))


def ngrams(out, release):
    """The table, in a new directory."""
    out.mkdir(parents=True)
    layer = next(int(name[len(TOP):].split('.')[1]) for name in release.where if name.endswith('ngram_embedding.shard_0.weight'))
    shards = []
    while (name := SHARD.format(layer, len(shards))) in release:
        shards.append(release.raw(name))
    write_table(out, shards, dict(model=release.revision[0], revision=release.revision[1]))
