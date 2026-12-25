"""Mistral 5 Nano and Flash as a set of converted weights.

The release counts mixers and feed-forwards alike: its layers.5 and layers.6 are block 3 here, which is a layer for all others. A set
has the names that the parts of rapidtt/nn read, and every matrix as [inputs, outputs]:

    embed                   [tokens, hidden]
    layers.B.mixer.*        of a linear attention what nn/delta.py names, of a sparse one what nn/lookup.py does
    layers.B.mlp.*          the experts, as nn/moe.py names them. They read into(hidden to latent), and what they give goes through
                            norm [1, latent] and outof(latent to hidden)
    layers.B.shared.*       up, down: the expert that every row uses
    layers.B.dense.*        up, down: the feed-forward of a block without experts
    layers.B.mixer_norm, layers.B.mlp_norm, layers.B.ffn_norm   [1, hidden] the scales of the RMS norms before the mixer, before the
                            experts and their router, and before the shared expert or the dense feed-forward
    layers.B.streams        [7, streams] in FP32. Rows: how much of each residual stream the mixer reads, the experts, the shared expert or
                            dense feed-forward; how much of itself a stream keeps, and how much of the output it gets, at the write of
                            the mixer; the same two at the write of the feed-forward. Zeros for a part that the block does not have
    read                    [1, streams], norm [1, hidden], head [hidden, tokens]
    head.few                the head once more, in fewer bits, unless it has so few itself: head looks again at the words that this one likes best
                            (Head.copy of nn/head.py), so a step reads half as much and chooses the same
    head.turn, first, rest  a copy that reads a third, for turned inputs, if the set is calibrated: turned.py. A step takes it, not head.few, if it is there
    draft.*                 the draft block (MTP): token_norm and token, hidden_norm and hidden: the norms and the matrices of what its residual
                            starts with; layers.0.*, a block without streams; norm; and head [hidden, tokens/2], the model's own for the first
                            half of the tokens. They are numbered in the order in which tekken merged them, nearly that of their frequency, so
                            a draft loses hardly any proposal, and each one reads all of its head. The embedding is that of the model

With a share (i, n) a set has only the i-th of n parts of the inner values of every expert, for the cards of one of n hosts. If many inner values do nothing, live.npz
says which (live.py). For compact Flash, often.npz tells which of the remaining rows of Down to keep on a card.
"""
import json
import mmap
import re

import numpy as np

from rapidtt.nn.weights import Live

from . import live, often, release, tiles, turned

RELEASES = '',                      # behind the name of the model
# MXFP4: a byte has the codes of two inputs, the even one in the low bits. Both are looked up at once.
_E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], 'f')
_PAIRS = np.stack((_E2M1[np.arange(256) & 15], _E2M1[np.arange(256) >> 4]), -1).copy().view(np.complex64)[:, 0]


def mxfp4(codes, exponents):
    """codes [outputs, inputs/2], and an exponent for 32 inputs of an output: FP32 [outputs, inputs]."""
    values = np.take(_PAIRS, codes).view('f').reshape(*exponents.shape, 32)
    values *= np.exp2(exponents.astype('f')-127)[..., None]
    return values.reshape(len(codes), -1)


class Release(release.Release):
    """The weights of the trunk of Nano are BF16 as well: the release rounds them to FP8 when it loads them, BFP8 is closer."""
    def __init__(self, folder):
        super().__init__(folder)
        self.params = json.loads((self.folder/'params.json').read_text())

    def forget(self):
        """Between blocks, drop the file-backed pages of this release from the resident set."""
        for file in {a._mmap for a, _, _ in self.where.values()}:
            file.madvise(mmap.MADV_DONTNEED)

    def codes(self, at, expert, matrix):
        """w1 or w2 of an expert as it is stored: bytes [outputs, inputs/2] and exponents [outputs, inputs/32]."""
        name = f'{at}experts.{expert}.{matrix}.weight'
        return self.raw(name), self.raw(name+'_scale')

    def expert(self, at, expert):
        """w1 [inner, latent] and w2 [latent, inner]."""
        return [mxfp4(*self.codes(at, expert, w)) for w in ('w1', 'w2')]


def blocks(params):
    """For every block (its mixer M or *, its feed-forward E, - or '', the prefix of the mixer and the experts, that of the dense one)."""
    return [(m[0][0], m[0][1:], f'layers.{m.start()}.', f'layers.{m.start()+1}.')
            for m in re.finditer(r'[M*][-E]?', params['hybrid_layer_pattern'])]


def experts(params):
    """{the experts of a layer as a set names them: where the release has them}, of all layers with experts"""
    return {f'layers.{i}.mlp': at for i, (_, feed, at, _) in enumerate(blocks(params)) if feed == 'E'} | {'draft.layers.0.mlp': 'mtp_layers.0.'}


def calibrate(release, cache, texts=None):
    """Torch and the CPU reference are needed only for the Up in two bits."""
    from .mistral5_up import fit
    return fit(release, cache, texts)


def sigmoid(x):
    return 1/(1+np.exp(-x.astype(np.float64)))


class Converter(release.Converter):
    def __init__(self, release, out, formats, moments=(), share=(0, 1), up=None):
        super().__init__(release, out, formats, moments)
        self.blocks, self.share, self.up, self.packed = blocks(release.params), share, up, {}  # packed: Down in mxfp4 -> where the release has it

    def add(self, name, x, file):
        """x: [inputs, outputs]"""
        self.write(name, x.shape, lambda rows: x[rows], file)

    def linear(self, name, at, file):
        for mine, theirs in dict(q='wq', k='wk', v='wv', z='wo_gate', out='wo').items():
            self.matrix(f'{name}.{mine}', at+theirs, file=file)
        self.matrix(name+'.a', at+'w_decay', file=file)
        self.matrix(name+'.b', at+'w_beta', file=file)
        self.vectors(name+'.taps', *np.concatenate([self.r(f'{at}{x}_conv1d.weight') for x in 'qkv']).T, file=file)
        self.vectors(name+'.decay', self.r(at+'decay.A_log'), self.r(at+'decay.dt_bias'), file=file)
        self.norm(name+'.norm', at+'o_norm', file)

    def sparse(self, name, at, file):
        self.matrix(name+'.q', at+'wq', file=file)
        self.matrix(name+'.kv', at+'wk', at+'wv', file=file)
        self.matrix(name+'.out', at+'wo', file=file)
        for mine, theirs in dict(iq='wq_b', ik='wk', share='weights_proj').items():
            self.matrix(f'{name}.{mine}', f'{at}indexer.{theirs}', file=file)
        for mine, theirs in dict(iq_norm='q_input_norm', ik_norm='k_norm').items():
            self.vectors(f'{name}.{mine}', *(self.r(f'{at}indexer.{theirs}.{x}') for x in ('weight', 'bias')), file=file)

    def moe(self, name, at, file):
        self.matrix(name+'.router', at+'gate', file=file)
        self.vectors(name+'.bias', self.r(at+'router_biases'), file=file)
        self.matrix(name+'.into', at+'routed_expert_down_proj', file=file)
        self.matrix(name+'.outof', at+'routed_expert_up_proj', file=file)
        self.norm(name+'.norm', at+'routed_expert_norm', file)
        m, (part, parts) = self.r.params['moe'], self.share
        n, latent, inner = m['num_experts'], m['expert_latent_dim'], m['expert_hidden_dim']//parts
        if self.format(name+'.down') == 'mxfp4':
            self.packed[name] = at
        for mine, w, axis, inputs, outputs in ('up', 'w1', 0, latent, inner), ('down', 'w2', 1, inner, latent):
            format = self.format(f'{name}.{mine}')

            if format == 'bfp2_t':
                def fitted(rows):
                    # One expert, in the transposed tile layout of all hosts together. Split on output tiles, not bytes.
                    size = tiles.TILE_BYTES['bfp2_t']
                    data = np.memmap(self.up/f'{at}bin', 'u1', 'r').reshape(n*latent//32, inner*parts//32, size)
                    return np.ascontiguousarray(np.split(data[rows.start//32:rows.stop//32], parts, 1)[part])
                self.place(name+'.up', (n*latent, inner), fitted, file+'-up', format, latent)
                continue

            def made(rows):                                         # those of one expert. As stored they are [outputs, inputs]
                codes, exponents = (np.split(x, parts, axis)[part] for x in self.r.codes(at, rows.start//inputs, w))
                return tiles.mxfp4(codes, exponents) if format == 'mxfp4' else tiles.pack(mxfp4(codes, exponents).T, format)
            self.place(f'{name}.{mine}', (n*inputs, outputs), made, file+'-experts', format, inputs)

    def feed(self, name, at, file):
        self.matrix(name+'.up', at+'w1', file=file)
        self.matrix(name+'.down', at+'w2', file=file)

    def block(self, i):
        mixer, feed, at, dense = self.blocks[i]
        r, name, file, shares = self.r, f'layers.{i}', f'block-{i:02d}', np.zeros((7, 3))
        forget = r.params['residual']['wide_residual']['retention']['max_forget']

        def write(at):
            return 1-forget*sigmoid(-r(at+'writer.discount.retention_logit')), 2*sigmoid(r(at+'writer.write_logit'))
        self.norm(name+'.mixer_norm', at+'attention_norm', file)
        (self.linear if mixer == 'M' else self.sparse)(name+'.mixer', at+'attention.', file)
        shares[0], shares[3:5] = sigmoid(r(at+'attention_connection.reader.read_logit')), write(at+'attention_connection.')
        if feed:
            f = at if feed == 'E' else dense
            self.norm(name+'.ffn_norm', f+'ffn_norm', file)
            shares[2], shares[5:] = sigmoid(r(f+'ffn_connection.reader.read_logit')), write(f+'ffn_connection.')
            if feed == 'E':
                shares[1] = sigmoid(r(f+'shortcut_moe_reader.read_logit'))
                self.norm(name+'.mlp_norm', f+'shortcut_moe_pre_norm', file)
                self.moe(name+'.mlp', f, file), self.feed(name+'.shared', f+'shared_experts.', file)
            else:
                self.feed(name+'.dense', f+'ffn.ffn.', file)
        self.vectors(name+'.streams', *shares, file=file)

    def draft(self):
        at, file = 'mtp_layers.0.', 'draft'
        for mine, theirs in dict(token_norm='mtp_norm_e', hidden_norm='mtp_norm_h', norm='mtp_norm').items():
            self.norm('draft.'+mine, theirs, file)
        name = 'draft.layers.0'
        for mine, theirs in dict(mixer_norm='attention_norm', ffn_norm='ffn_norm', mlp_norm='shortcut_moe_pre_norm').items():
            if at+theirs+'.weight' in self.r:       # Flash has no shortcut in the draft block
                self.norm(f'{name}.{mine}', at+theirs, file)
        for mine, x in zip(('token', 'hidden'), np.split(self.r('mtp_linear.weight'), 2, axis=1)):
            self.add('draft.'+mine, x.T, file)
        self.sparse(name+'.mixer', at+'attention.', file)
        self.moe(name+'.mlp', at, file), self.feed(name+'.shared', at+'shared_experts.', file)
        head = self.r.raw('output.weight')
        self.add('draft.head', release.fp32(head[:len(head)//2]).T, file)

    def run(self, layers):
        self.table('embed', 'tok_embeddings.weight', 'ends')
        self.matrix('head', 'output', file='ends')
        if self.format('head') != self.format('head.few'):
            self.matrix('head.few', 'output', file='head-few')
        turned.write(self, self.r.raw('output.weight').T)
        self.norm('norm', 'norm', 'ends')
        self.vectors('read', sigmoid(self.r('wide_residual_readout.read_logit')), file='ends')
        if self.up:
            self.out.keep()
        for i in layers:
            self.block(i)
            if self.up:
                self.r.forget()
                self.out.keep()
        self.draft()
        if self.up:
            self.out.keep()


def convert(out, formats, model, layers, moments, release, share=(0, 1), up=None):
    """layers: which blocks. What is before and behind them and the draft block are always there."""
    made = Converter(release, out, formats, moments, share, up)
    made.run(layers)
    if not made.packed:
        return
    shape, shares = live.shape_of(release.params, share[1]), share[1]
    rows = up and often.collect(release.params)
    path = out.folder/'live.npz'
    if out.beside and (out.beside/'live.npz').exists():
        path = out.beside/'live.npz'
    elif not out.beside or rows:
        def finished(text, **_):
            out.say(text)
            if up:
                release.forget()
        if found := live.make(release, made.packed, shape, shares, say=finished):
            np.savez(path, **found)
    if rows:
        def counts(name):
            return np.load(up/f'{made.packed[name]}on.npy')
        # Both hosts need marks in the order in which live places their rows. Only live can be shared with another format.
        if path.exists():
            with np.load(path) as arrays:
                marks = often.make(counts, made.packed, shape, shares, Live(arrays), 'bfp2_t')
        else:
            marks = often.make(counts, made.packed, shape, shares, up='bfp2_t')
        np.savez_compressed(out.folder/'often.npz', **marks)
