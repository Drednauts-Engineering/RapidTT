"""The drafts of Muse Glimmer 1.5 (DFlash-2) in PyTorch on the CPU: what the cards must compute. To be read, not to be fast.

A block is the token that the target has chosen last, the anchor, and the mask token 15 times, at 16 positions in a row. Five layers
compute its rows, all at once: each of them sees the whole block. The text before the block they see as keys and values that are not
theirs. These are made from the residual of the target, by its position alone. By the head of the target every row but the first
gives 16 candidates for the token at its position, and a walk from the anchor on takes one of each, by how well it follows the last.

Written from qwen3_dflash.py and qwen3_dflash2.py of vLLM (Apache-2.0, Copyright contributors to the vLLM project). What goes in is as
DFlashTokenCandidateGenerator of transformers has it: the residual AFTER the layers in target_layer_ids, the embeddings of the target
WITHOUT the norm that it puts on them, and a window of 2,048 positions before a row. The logits of the candidates are what the head
gives, WITHOUT the scale and the softcap of the target: the release names none, and with them far fewer drafts are right. Everything
is computed in FP32.
"""
import torch
from torch.nn.functional import silu

from .glimmer import AT, look, rms, rotate


class Config:
    """The numbers of a config.json."""
    def __init__(self, t):
        d = t['dflash_config']
        self.dim, self.head, self.layers, self.eps = t['hidden_size'], t['head_dim'], t['num_hidden_layers'], t['rms_norm_eps']
        self.theta, self.window = t['rope_parameters']['rope_theta'], t['sliding_window']
        self.block, self.mask, self.taps = d['block_size'], d['mask_token_id'], d['target_layer_ids']
        self.group, self.candidates = d['conv_group_size'], d['selector_top_k']
        for value, only in ((t['hidden_act'], 'silu'), (t['attention_bias'], False), (t['is_causal'], False), (d['conv_kernel_size'], 2),
                            (t['rope_parameters']['rope_type'], 'default'), (set(t['layer_types']), {'sliding_attention'})):
            if value != only:
                raise ValueError(f'{value}, not {only}')


class Drafter:
    def __init__(self, weights, target, note=lambda layer, name, value: None):
        """weights: the Release of the drafter, target: the glimmer.Model it drafts for. note(layer, name, value) is told of every layer,
        for all rows of all blocks: x, what goes into it; q and k, normalized and rotated; v; mixed and ffn, what the two parts add to x."""
        self.w, self.c, self.target, self.note = weights, weights.config, target, note

    def linear(self, name, x):
        return x @ self.w(name+'.weight').T

    def norm(self, name, x):
        return rms(x, self.c.eps)*self.w(name+'.weight')

    def heads(self, i, name, x):
        return self.linear(f'layers.{i}.self_attn.{name}_proj', x).unflatten(1, (-1, self.c.head))

    # ---- the text: needed once for every position, and never changed
    def context(self, residuals, first=0):
        """residuals: those of the target after the layers c.taps, each [rows, dim], at the positions from `first` on. For every layer
        the keys, normalized and rotated, and the values: [rows, KV heads, head]."""
        x, out = self.norm('hidden_norm', self.linear('fc', torch.cat(list(residuals), -1))), []
        for i in range(self.c.layers):
            k = self.norm(f'layers.{i}.self_attn.k_norm', self.heads(i, 'k', x))
            out.append((rotate(k, first, self.c.theta), self.heads(i, 'v', x)))
        return out

    # ---- the blocks
    def embed(self, tokens):
        return self.target.w.raw(AT+'embed_tokens.weight')[tokens].float()

    def convolutions(self, name, x, size):
        """Those before and behind a part whose input is x. Each adds to a row, times one kernel, the row before it in the block, times
        another. A kernel is a base and what x says, the same for `group` numbers next to each other."""
        base = self.w(name+'.base_kernel')                                              # [before or behind, this or last row, dim]
        change = self.linear(name+'.kernel_projection', x).view(-1, 2, 2, self.c.dim//self.c.group).repeat_interleave(self.c.group, -1)

        def convolution(side, y):
            last = y.roll(1, 0)
            last[::size] = 0
            return (base[side, 0]+change[:, side, 0])*y+(base[side, 1]+change[:, side, 1])*last
        return (lambda y: convolution(0, y)), (lambda y: convolution(1, y))

    def attend(self, i, x, positions, contexts, size):
        c = self.c
        q, k, v = (self.heads(i, name, x) for name in 'qkv')
        q, k = (self.norm(f'layers.{i}.self_attn.{name}_norm', y) for name, y in (('q', q), ('k', k)))
        out = torch.empty_like(q)
        for b, (first, context) in enumerate(zip(positions, contexts)):
            rows, seen = slice(b*size, (b+1)*size), slice(max(0, first-c.window), first)
            q[rows], k[rows] = rotate(q[rows], first, c.theta), rotate(k[rows], first, c.theta)
            behind = torch.arange(first, first+size)[:, None]-torch.arange(seen.start, first+size)
            out[rows] = look(q[rows], *(torch.cat([past[seen], own[rows]]) for past, own in zip(context[i], (k, v))), behind > c.window)
        for name, value in (('q', q), ('k', k), ('v', v)):
            self.note(i, name, value)
        return self.linear(f'layers.{i}.self_attn.o_proj', out.flatten(1))

    def feed(self, at, x):
        return self.linear(at+'down_proj', silu(self.linear(at+'gate_proj', x))*self.linear(at+'up_proj', x))

    def rows(self, anchors, positions, contexts, size=None):
        """The rows of some blocks after the last norm, [blocks, size, dim]. anchors: of each the token that follows its text, positions:
        the length of this text, contexts: what context() gave for it, in as many rows or more."""
        size = size or self.c.block
        x = self.embed(torch.tensor([[anchor]+[self.c.mask]*(size-1) for anchor in anchors]).flatten())
        for i in range(self.c.layers):
            self.note(i, 'x', x)
            y = self.norm(f'layers.{i}.input_layernorm', x)
            before, behind = self.convolutions(f'layers.{i}.attention_conv', y, size)
            mixed = behind(self.attend(i, before(y), positions, contexts, size))
            x = x+mixed
            y = self.norm(f'layers.{i}.post_attention_layernorm', x)
            before, behind = self.convolutions(f'layers.{i}.mlp_conv', y, size)
            ffn = behind(self.feed(f'layers.{i}.mlp.', before(y)))
            x = x+ffn
            self.note(i, 'mixed', mixed), self.note(i, 'ffn', ffn)
        return self.norm('norm', x).unflatten(0, (-1, size))

    # ---- the tokens
    def walk(self, anchors, x, tokens, logits):
        """[blocks, rows]: from the first row on the candidate for which logit + sum(before[the last one]*gate*after[candidate]) is largest.
        x, tokens, logits: of the rows behind the anchor."""
        before, after = (self.w.raw(f'candidate_selector.{name}_codebook') for name in ('predecessor', 'successor'))
        gate, last, out = self.linear('candidate_selector.hidden_projection', x), torch.as_tensor(anchors), []
        for row in range(x.shape[1]):
            pair = torch.einsum('br,bcr->bc', before[last].float()*gate[:, row], after[tokens[:, row]].float())
            last = tokens[:, row].gather(1, (logits[:, row]+pair).argmax(-1, keepdim=True))[:, 0]
            out.append(last)
        return torch.stack(out, 1)

    def __call__(self, anchors, positions, contexts, size=None):
        """The drafts: for every block the size-1 tokens that follow its anchor."""
        x = self.rows(anchors, positions, contexts, size)[:, 1:]
        return self.walk(anchors, x, *self.target.best(x, self.c.candidates))
