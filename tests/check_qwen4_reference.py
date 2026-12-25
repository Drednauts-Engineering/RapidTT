"""Compare tests/qwen4_reference.py with the official code (transformers, qwen4_moe) on small random models. Needs PyTorch:

    pip install numpy torch transformers
    python -m tests.check_qwen4_reference
"""
import numpy as np
import torch
from transformers import Qwen4MoeConfig
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

from rapidtt.nn import delta, lookup, moe
from tests import qwen4_reference as ours

torch.manual_seed(1)
torch.set_default_dtype(torch.float32)


def config(**kw):
    text = dict(hidden_size=64, num_hidden_layers=4, layer_types=['linear_attention', 'linear_attention', 'linear_attention', 'full_attention'],
                hc_count=4, hc_lowrank=32, head_dim=32, num_attention_heads=4, num_key_value_heads=2, indexer_n_heads=4, indexer_kv_heads=1,
                indexer_head_dim=16, indexer_budget=16, indexer_compress_ratio=4, linear_num_key_heads=4, linear_num_value_heads=8,
                linear_key_head_dim=16, linear_value_head_dim=16, moe_intermediate_size=32, shared_expert_intermediate_size=32,
                num_experts=16, num_experts_per_tok=4, ple_layer_ids=[2], ple_embed_dim=64, heads_per_ngram=8, ngram_vocab_size_base=50,
                make_ngram_vocab_size_divisible_by=8, split_ngram_parts=1, vocab_size=128, eos_token_id=0, bos_token_id=0, pad_token_id=None,
                output_gate_type='sigmoid', rope_parameters=dict(rope_type='default', rope_theta=1e4, partial_rotary_factor=.5,
                                                               mrope_section=[3, 3, 2], mrope_interleaved=True))
    c = Qwen4MoeConfig(text_config={**text, **kw}).text_config
    c._attn_implementation = 'eager'
    return c


def a(t):
    return t.detach().double().numpy()


def fill(module):
    for p in module.parameters():
        p.data = torch.randn_like(p)*(.3 if p.ndim == 1 else 1/p.shape[-1]**.5)
    return module.eval()


def near(name, got, want, limit=2e-5):
    off = np.abs(got-want).max()/np.abs(want).max()
    print(f'{name:28s} {off:.1e}')
    assert off < limit, name


def mixer(c):
    """The weights of the experts and the router [inputs, outputs]."""
    m = fill(hf.Qwen4MoeTextSparseMoeBlock(c))
    m.experts.gate_up_proj.data *= 6
    s = moe.Shape(hidden=c.hidden_size, experts=c.num_experts, chosen=c.num_experts_per_tok, inner=c.moe_intermediate_size)
    share = m.shared_expert
    return m, s, dict(router=a(m.gate.weight).T, up=a(m.experts.gate_up_proj).swapaxes(1, 2), down=a(m.experts.down_proj).swapaxes(1, 2),
                      shared_gate=a(m.shared_expert_gate.weight).T, shared_down=a(share.down_proj.weight).T,
                      shared_up=np.concatenate([a(share.gate_proj.weight), a(share.up_proj.weight)]).T)


@torch.no_grad()
def main():
    c, rows = config(), 45
    x = torch.randn(1, rows, c.hidden_size)

    g = fill(hf.Qwen4MoeTextGatedResidual(c))
    h = torch.randn(1, rows, 4*c.hidden_size)
    norm = 1+a(g.hc_norm.weight)
    w = dict(norm=norm, down=a(g.input_mix_weight_down.weight).T*norm[:, None]/4, up=a(g.input_mix_weight_up.weight).T,
             inject=a(g.block_inject_weight.weight).T*norm[:, None]/4)
    y, _, take = g(h)
    got, mine = ours.read(a(h[0]).reshape(rows, 4, -1), w)
    near('read', got, a(y[0]))
    near('inject', mine, a(take[0]))

    d = fill(hf.Qwen4MoeTextGatedDeltaNet(c, 0))
    d.A_log.data, d.dt_bias.data = torch.log(torch.rand(8)*4+.01), torch.randn(8)-3
    s = delta.Shape(hidden=c.hidden_size, heads=4, fans=2, key=16, value=16)
    w = dict(taps=a(d.conv1d.weight)[:, 0].T, decay=np.stack([a(d.A_log), a(d.dt_bias)]), norm=np.tile(a(d.norm.weight), 8),
             out=a(d.out_proj.weight).T)
    w['in'] = np.concatenate([a(m.weight) for m in (d.in_proj_qkv, d.in_proj_z, d.in_proj_a, d.in_proj_b)]).T
    state, parts = ours.fresh_delta(s), np.split(a(x[0]), [7, 8, 30])
    got = np.concatenate([ours.delta(s, p, w, state) for p in parts])
    near('linear attention', got, a(d(x)[0]))

    e = fill(hf.Qwen4MoeTextAttention(c, 3))
    s = lookup.Shape(hidden=c.hidden_size, heads=4, kv=2, dim=32, index_heads=4, index_dim=16, every=4, budget=16, gate=True, norm=True,
                     rope=16, theta=1e4, sections=(3, 3, 2))
    kv = np.stack([a(m.weight).reshape(2, 32, -1) for m in (e.k_proj, e.v_proj)], 1).reshape(128, -1).T
    w = dict(q=a(e.q_proj.weight).T, kv=kv, out=a(e.o_proj.weight).T,
             **dict(zip(('iq', 'ik'), np.split(a(e.indexer.index_qk_proj.weight).T, [64], 1))), q_norm=1+a(e.q_norm.weight), k_norm=1+a(e.k_norm.weight),
             iq_norm=1+a(e.indexer.q_layernorm.weight), ik_norm=1+a(e.indexer.k_layernorm.weight))
    turn = hf.Qwen4MoeTextRotaryEmbedding(c)
    for name, at in (('sparse attention', np.arange(rows)), ('sparse attention, image', np.sort(np.random.default_rng(1).integers(0, 40, (rows, 3)), 0))):
        three = torch.tensor(np.broadcast_to(at[:, None] if at.ndim == 1 else at, (rows, 3)).T[:, None].copy())
        y, _ = e(x, turn(x, three), attention_mask=torch.arange(rows+1))
        state, at = ours.fresh_lookup(s), np.split(at, [7, 8, 30])
        got = np.concatenate([ours.lookup(s, p, w, state, i)[0] for p, i in zip(parts, at)])
        near(name, got, a(y[0]))

    m, s, w = mixer(c)
    near('experts', ours.mixture(s, a(x[0]), w), a(m(x)[0]))

    p = fill(hf.Qwen4MoeTextPLELayer(c, 1, 0))
    ids = torch.randint(1, 128, (1, rows))
    ids[0, 20] = 0
    w = dict(key=a(p.key_proj.weight).T, value=a(p.value_proj.weight).T, key_norm=1+a(p.norm_key.weight), query_norm=1+a(p.norm_query.weight),
             conv_norm=1+a(p.norm_conv.weight), taps=a(p.conv1d.weight)[:, 0].T)
    past, out, table = np.zeros((9, 4*c.hidden_size)), [], a(p.ple_embedding(ids, None)[0])
    for i in np.split(np.arange(rows), [7, 8, 30]):
        got, past = ours.ngrams(a(h[0]).reshape(rows, 4, -1)[i], table[i], w, past)
        out.append(got)
    near('n-grams', np.concatenate(out).reshape(rows, -1), a(p(h, ids, None)[0]))


if __name__ == '__main__':
    main()
