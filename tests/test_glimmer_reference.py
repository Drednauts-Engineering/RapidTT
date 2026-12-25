"""The reference of Muse Glimmer 1.5 (tests/reference/glimmer.py) computes what the official model computes, part by part, and the
same whether rows come together, in parts or beside other sequences. The texts are longer than the window. And so does that of its
drafts (glimmer_dflash.py), as far as transformers has them."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

try:
    import torch
    from safetensors.torch import save_file
    from transformers import (GenerationConfig, MuseGlimmerAssistantConfig, MuseGlimmerAssistantModel, MuseGlimmerConfig,
                              MuseGlimmerForConditionalGeneration)
    from transformers.generation.candidate_generator import DFlashTokenCandidateGenerator
    from transformers.models.muse_glimmer import modeling_muse_glimmer as official
except ImportError:
    torch = None

ROWS = 50


@unittest.skipIf(torch is None, 'PyTorch, and transformers with Muse Glimmer')
class Small(unittest.TestCase):
    """Four layers with random weights, three of them with a window of 8 rows. Written and read as the release is, in BF16."""
    @classmethod
    def setUpClass(cls):
        from tests.reference import glimmer
        cls.enterClassContext(torch.no_grad())
        cls.enterClassContext(mock.patch.object(glimmer, 'BLOCK', 16))
        folder = cls.enterClassContext(tempfile.TemporaryDirectory())
        torch.manual_seed(0)
        text = dict(vocab_size=256, hidden_size=64, intermediate_size=192, num_hidden_layers=4, num_attention_heads=4, head_dim=32,
                    sliding_window=8, rope_parameters={'rope_type': 'default', 'rope_theta': 100.}, bos_token_id=0, eos_token_id=1)
        vision = dict(hidden_size=32, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2)
        model = MuseGlimmerForConditionalGeneration(MuseGlimmerConfig(text_config=text, vision_config=vision, out_hidden_size=128,
                                                                      projector_hidden_size=32))
        for p in model.parameters():
            if p.ndim == 1:
                p += .3*torch.randn_like(p)             # the weights of the norms, 0 or 1 so far
        model.lm_head.weight *= 400                     # so that the softcap counts
        model.bfloat16().save_pretrained(folder)
        cls.official = MuseGlimmerForConditionalGeneration.from_pretrained(folder, dtype=torch.float32, attn_implementation='eager')
        cls.release, cls.Model, cls.Sequence = glimmer.Release(folder), glimmer.Model, glimmer.Sequence
        cls.ids = torch.randint(0, 256, (2, ROWS))

    def near(self, got, want):
        """Up to rounding: eager attention and SDPA of the official model are 2e-6 apart."""
        self.assertEqual(got.shape, want.shape)
        self.assertLess((got-want).norm()/want.norm(), 1e-5)

    def test_official(self):
        want, got, attention = {}, {}, official.eager_attention_forward

        def attend(module, q, k, v, *args, **kwargs):
            want.update({(module.layer_idx, name): x.transpose(1, 2).flatten(0, 1) for name, x in (('q', q), ('k', k), ('v', v))})
            return attention(module, q, k, v, *args, **kwargs)
        for i, layer in enumerate(self.official.model.language_model.layers):
            self.addCleanup(layer.register_forward_pre_hook(lambda module, x, i=i: want.update({(i, 'x'): x[0].flatten(0, 1)})).remove)
            for name, module in (('gate', layer.self_attn.gate_proj), ('mixed', layer.self_attn.o_proj), ('ffn', layer.mlp)):
                self.addCleanup(module.register_forward_hook(lambda module, x, y, at=(i, name): want.update({at: y.flatten(0, 1)})).remove)
        with mock.patch.object(official, 'eager_attention_forward', attend):
            logits = self.official(input_ids=self.ids).logits.flatten(0, 1)
        model = self.Model(self.release, lambda layer, name, value: got.update({(layer, name): value.clone()}))
        self.near(model.logits(model([self.Sequence(model.c) for _ in self.ids], self.ids)), logits)
        self.assertEqual(got.keys(), {(i, name) for i in range(4) for name in ('x', 'q', 'k', 'v', 'gate', 'mixed', 'ffn')})
        for at in want:
            with self.subTest(at):
                self.near(got[at], want[at])

    def test_parts(self):
        model = self.Model(self.release)
        whole = model([self.Sequence(model.c) for _ in self.ids], self.ids).unflatten(0, (2, ROWS))
        apart, fed = [self.Sequence(model.c) for _ in self.ids], [0, 0]
        for chunk in ((7, 30), (1, 3), (42, 0), (0, 17)):
            got = model(apart, [row[a:a+n] for row, a, n in zip(self.ids, fed, chunk)])
            self.near(got, torch.cat([row[a:a+n] for row, a, n in zip(whole, fed, chunk)]))
            fed = [a+n for a, n in zip(fed, chunk)]
        apart[0].cut(30)                                # the drafts after it are rejected
        self.near(model(apart[:1], [self.ids[0, 30:]]), whole[0, 30:])

    def test_drafts(self):
        """DFlash-2 whose convolutions do nothing is DFlash, which transformers has: what the head of the target makes of its rows."""
        from tests.reference.glimmer_dflash import Config, Drafter
        numbers = dict(hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
                       sliding_window=8, rope_parameters={'rope_type': 'default', 'rope_theta': 100.}, rms_norm_eps=1e-5, hidden_act='silu')
        block = dict(block_size=6, mask_token_id=255, target_layer_ids=[0, 2])
        theirs, state = MuseGlimmerAssistantModel(MuseGlimmerAssistantConfig(**numbers, **block)).eval(), {}
        for name, p in theirs.named_parameters():
            p += .3*torch.randn_like(p) if p.ndim == 1 else .1*torch.randn_like(p)
            state[name.replace('encoder.fc', 'fc').replace('encoder.output_norm_enc', 'hidden_norm')] = p.clone()
        for i in range(3):
            for part in 'attention_conv', 'mlp_conv':
                state[f'layers.{i}.{part}.base_kernel'] = torch.tensor([1., 0]).view(1, 2, 1).repeat(2, 1, 64)
                state[f'layers.{i}.{part}.kernel_projection.weight'] = torch.zeros(4*4, 64)
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        save_file(state, folder/'model.safetensors')
        block.update(conv_kernel_size=2, conv_group_size=16, selector_top_k=16)
        (folder/'config.json').write_text(json.dumps(dict(numbers, layer_types=['sliding_attention']*3, attention_bias=False,
                                                          is_causal=False, dflash_config=block)))
        # They draft behind 20 rows of the text, and again when 3 more have been accepted. Ours has the residuals of all rows.
        ids, generator = self.ids[:1], DFlashTokenCandidateGenerator(theirs, self.official.get_input_embeddings(), self.official.lm_head,
                                                                     GenerationConfig(max_length=1000, do_sample=False))
        residuals, cache = {}, None
        model = self.Model(self.release, lambda layer, name, value: residuals.update({layer-1: value.clone()} if name == 'x' else {}))
        model([self.Sequence(model.c)], ids)
        ours = Drafter(type(self.release)(folder, Config), model)
        context = ours.context([residuals[i] for i in block['target_layer_ids']])
        for start, rows, known in (0, 20, 20), (20, 6, 23):
            out = self.official(input_ids=ids[:, start:start+rows], cache=cache, use_cache=True,
                                output_hidden_states=generator.model_kwargs_overrides['output_hidden_states'])
            cache = out.cache
            cache.activate_past_recording()
            _, logits = generator.get_candidates(ids[:, :known+1], dict(position_ids=torch.arange(known+1)[None], attention_mask=None), out,
                                                 is_first_iteration=False, n_last_matches=known-start-1)
            x = ours.rows(ids[0, known:known+1].tolist(), [known], [context])
            self.near(x[0, 1:] @ self.release('lm_head.weight').T, logits[0])


if __name__ == '__main__':
    unittest.main()
