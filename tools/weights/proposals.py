"""Record DSpark on positions in the calibration texts, as draft.py reads it. No generated answers are needed:
a seed is a token of the text; none at or after it enters the window of the proposal."""
import numpy as np

from rapidtt.spec import MODEL
from rapidtt.v41 import reference_experts
from rapidtt.v41.draft_weights import DraftWeights
from rapidtt.v41.reference_attention import rms

from .card import free
from .forward import A, D, ROWS, Block, expert, gram, mix, narrow, rotate, widen

POSITIONS = 12000
NAMES = dict(attn_q_a='attn.wq_a', attn_q_b='attn.wq_b', attn_q_a_norm='attn.q_norm', attn_kv='attn.wkv',
             attn_kv_a_norm='attn.kv_norm', attn_output_a='attn.wo_a', attn_output_b='attn.wo_b',
             ffn_gate_shexp='ffn.shared_experts.w1', ffn_up_shexp='ffn.shared_experts.w3', ffn_down_shexp='ffn.shared_experts.w2')


def seeds(sizes):
    """Positions in their own text, and indices in all rows of the tokens that start a draft block."""
    positions = np.concatenate([np.arange(n) for n in sizes])
    valid = np.flatnonzero(positions)
    if not len(valid):
        raise ValueError('a draft needs at least one text of two or more tokens')
    if len(valid) > POSITIONS:
        valid = np.sort(np.random.default_rng(1214).choice(valid, POSITIONS, replace=False))
    return positions, valid


def spans(n, size=ROWS):
    for i in range(0, n, size):
        yield slice(i, min(i+size, n))


def conditioning(folder, n, card, weights):
    """main_proj of the three means saved just before the attention of the last target layers."""
    taps = [np.load(folder/f'tap-{l}.npy', 'r') for l in D.taps]
    scale = weights('mtp.0.main_norm.weight')
    main = np.empty((n, MODEL.hidden), '<u2')
    w = card.put(weights('mtp.0.main_proj.weight').T, bf16=True)
    for r in spans(n):
        y = card.linear(widen(np.concatenate([x[r] for x in taps], 1)), w)
        main[r] = narrow(rms(y, scale))
    free(w)
    return main


class Draft(Block):
    def __init__(self, card, weights, layer):
        self.prefix = f'mtp.{layer}.'
        values = {}

        def read(name):
            if name not in values:
                k = name.removesuffix('.weight')
                if k == 'attn_sinks':
                    k = 'attn.attn_sink'
                elif not k.startswith('hc_'):
                    k = NAMES.get(k, k)+'.weight'
                values[name] = weights(self.prefix+k)
            return values[name]
        super().__init__(card, read, draft=True)

    def keys(self, main, positions):
        out = np.empty((len(main), A.kv_dim), 'f')
        for r in spans(len(main)):
            kv = rms(self.linear('attn_kv.weight', widen(main[r])), self.read('attn_kv_a_norm.weight'))
            out[r] = rotate(kv, positions[r], False)
        return out

    def rows(self, h, pre, keys, positions, starts):
        pos = positions[starts]

        def attend(x, q, fresh, sink):
            out = np.empty_like(q)
            for i, (p, start) in enumerate(zip(pos, starts)):
                r = slice(i*D.block, (i+1)*D.block)
                all_keys = np.concatenate([keys[start-min(p, A.window):start], fresh[r]])
                out[r] = mix(q[r], all_keys, np.ones((D.block, len(all_keys)), bool), sink)
            return out
        turns = (pos[:, None]+np.arange(D.block)).ravel()
        return self.attend(h, pre, turns, attend)


def layer(card, weights, l, main, positions, starts, h, pre, folder):
    block = Draft(card, weights, l)
    keys = block.keys(main, positions)
    act, y, post = np.empty_like(h[:, 0]), np.empty_like(h[:, 0]), np.empty_like(pre)
    for batch in spans(len(starts), ROWS//D.block):
        r = slice(batch.start*D.block, batch.stop*D.block)
        h[r], pre[r], post[r], act[r], y[r] = block.rows(h[r], pre[r], keys, positions, starts[batch])
    block.close()
    np.savez(folder/f'dense_L{l}.npz', **block.grams)
    prefix = block.prefix+'ffn.'
    score = np.sqrt(np.logaddexp(0, act @ weights(prefix+'gate.weight').T))
    best = np.argsort(-(score+weights(prefix+'gate.bias')), kind='stable')[:, :D.layers[l].ffn.top_k]
    raw = np.take_along_axis(score, best, 1)
    shares = raw/raw.sum(1, keepdims=True)*D.layers[l].ffn.scale
    bits = np.empty(act.shape, '<u2')
    for r in spans(len(act)):
        bits[r] = narrow(act[r])
    np.save(folder/f'act{l}.npy', bits)
    np.save(folder/f'idx{l}.npy', best.astype('u1'))
    np.save(folder/f'w{l}.npy', shares)
    for e in np.unique(best):
        rows, slots = np.nonzero(best == e)
        matrices = (weights(prefix+f'experts.{e}.w{k}.weight') for k in (1, 3, 2))
        y[rows] += expert(card, act[rows], shares[rows, slots], *matrices)
    for r in spans(len(act)):
        h[r] += post[r, :, None]*y[r, None]
        if not np.isfinite(h[r]).all():
            raise ValueError(f'nonfinite residual in draft layer {l}')


def record(card, store, tokens, sizes, folder):
    positions, starts = seeds(sizes)
    np.save(folder/'held.npy', np.zeros(len(starts), bool))    # only training rows in this recording
    draft = DraftWeights(store)
    try:
        w = draft.tensor
        main = conditioning(folder, len(tokens), card, w)
        ids = np.full((len(starts), D.block), D.noise_token)
        ids[:, 0] = tokens[starts]
        h = np.repeat(widen(store._whole('token_embd.weight')[ids.ravel()])[:, None], MODEL.hc.streams, axis=1)
        pre = np.zeros(h.shape[:2], 'f')
        pre[:, 0] = 1
        for l in range(len(D.layers)):
            layer(card, w, l, main, positions, starts, h, pre, folder)
            print(f'draft: recorded layer {l}', flush=True)
        scale = w(f'mtp.{len(D.layers)-1}.norm.weight')
        markov = w(f'mtp.{len(D.layers)-1}.markov_head.embed.weight')[tokens[starts]]
        x = np.empty_like(h[:, 0])
        for r in spans(len(h)):
            x[r] = rms((pre[r, None] @ h[r])[:, 0], scale)
        np.savez(folder/'dense_head.npz', head=gram(card, x), markov=gram(card, markov))
    finally:
        draft.close()
