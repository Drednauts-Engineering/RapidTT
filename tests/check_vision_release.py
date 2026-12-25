"""Compare Reference of tests/vision_reference.py with the official code: small encoders with random weights in FP32 and in BF16, and the
encoders of the releases in FP32, of which the weights are given. Needs PyTorch, torchvision and Transformers, and the source of vLLM, as it is and as
Mistral has it for its models:

    pip install numpy pillow torch torchvision transformers
    git clone https://github.com/vllm-project/vllm && export RAPIDTT_VLLM=$PWD/vllm                                         # compared with 5bf5220
    git clone https://github.com/mistral/Mistral5-NemoChonk-Preview && export RAPIDTT_VLLM_MISTRAL=$PWD/Mistral5-NemoChonk-Preview      # and 16916ca
    export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
    python -m tests.check_vision_release [--write] [qwen4-35b-a3b=WEIGHTS.npz ...]

--write: what the official code answers to the small ones becomes tests/fixtures/vision_answers.npz, for tests/test_vision_reference.py.
The files with weights have them in BF16 (uint16) under their official names. A whole encoder takes some minutes, and that of Muse Glimmer
10.4 GB of memory.
"""
import argparse
from dataclasses import fields
import gc
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace as NS

import numpy as np
from PIL import Image
import torch
from torch import nn

from rapidtt.images import bf16
from rapidtt.spec import CONFIG
from tests import small_vllm
from tests.test_vision_reference import ANSWERS, description, off, picture, small
from tests.vision_reference import Reference, cells, shapes, widen

VLLM, MISTRAL = (Path(os.environ.get(name, folder)) for name, folder in (('RAPIDTT_VLLM', 'vllm'), ('RAPIDTT_VLLM_MISTRAL', 'Mistral5-NemoChonk-Preview')))


def settings(name):
    return json.loads((CONFIG/f'models/{name}.json').read_text())


# ---- the official code: from the weights to run(pixels), which returns the rows of the model, the rows of the encoder before the first
# layer and after every one, and the numbers of their patches ---------------------------------------------------------------
def qwen(v, hidden, release, kind):
    """Transformers. Its processor, too, except for the resizing."""
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from transformers.models.qwen4_moe import modeling_qwen4_moe as code
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeVisionConfig
    config = Qwen4MoeVisionConfig(**settings('qwen4-35b-a3b')['vision_config'] | dict(
        depth=v.layers, hidden_size=v.dim, num_heads=v.heads, intermediate_size=v.inner, num_position_embeddings=v.table**2, out_hidden_size=hidden))
    with torch.device('meta'):
        model = code.Qwen4MoeVisionModel(config)
    model.rotary_emb = code.Qwen4MoeVisionRotaryEmbedding(config)
    model.load_state_dict({n.removeprefix('model.visual.'): release(n) for n in shapes(v, hidden)}, assign=True)
    p = settings('qwen4-35b-a3b/processor')
    processor = Qwen2VLImageProcessor(do_resize=False, **{k: p[k] for k in ('patch_size', 'temporal_patch_size', 'merge_size', 'image_mean', 'image_std')})

    def run(pixels):
        x = processor(Image.fromarray(pixels), return_tensors='pt')
        out = model(x.pixel_values.bfloat16().to(kind), x.image_grid_thw, output_hidden_states=True)
        return out.pooler_output, out.hidden_states, cells(*x.image_grid_thw[0, 1:].tolist(), v.merge).ravel()
    return run


def mistral(v, hidden, release, kind):
    """pixtral.py of vLLM, without the model of the text."""
    code = small_vllm.load(MISTRAL/'vllm/model_executor/models/pixtral.py')
    p = settings('mistral-5-nano')
    given = p['vision_encoder'] | dict(num_hidden_layers=v.layers, hidden_size=v.dim, num_attention_heads=v.heads, intermediate_size=v.inner)
    args = code.VisionEncoderArgs(**{f.name: given[f.name] for f in fields(code.VisionEncoderArgs)})
    model = code.PixtralForConditionalGeneration.__new__(code.PixtralForConditionalGeneration)
    nn.Module.__init__(model)
    model.vision_args, model.vision_encoder = args, code.VisionTransformer(args)
    model.pre_mm_projector_norm = code.RMSNorm(args.hidden_size, eps=p['norm_eps'])
    model.patch_merger = code.PatchMerger(args.hidden_size, args.spatial_merge_size)
    model.vision_language_adapter = code.VisionLanguageAdapter(args, hidden)
    model.vision_language_adapter.gelu.approximate = 'tanh' if given['projector_gelu_tanh_approximate'] else 'none'  # as mistral_large5 does
    left = []
    model.language_model = NS(load_weights=left.extend)
    model.load_weights((n, release(n)) for n in shapes(v, hidden))
    assert not left and not any(p.isnan().any() for p in model.parameters())
    states = []
    for part in (model.vision_encoder.ln_pre, *model.vision_encoder.transformer.layers):
        part.register_forward_hook(lambda part, x, y: states.append(y[0]))

    def run(pixels):
        states.clear()
        out, = model._process_image_input(dict(images=[torch.from_numpy(widen(pixels)).permute(2, 0, 1).to(kind)]))
        return out, states, np.arange(len(states[0]))
    return run


def film(v, pixels):
    """The processor of Muse Glimmer, except for the resizing: its patches, and [[1, rows, columns]]."""
    from transformers.models.muse_glimmer.image_processing_muse_glimmer import MuseGlimmerImageProcessor
    p = settings('muse-glimmer-1.5/processor')['image_processor']
    processor = MuseGlimmerImageProcessor(**{k: x for k, x in p.items() if k != 'image_processor_type'} | dict(do_resize=False))
    x = processor(Image.fromarray(pixels), return_tensors='pt')
    return x.pixel_values.bfloat16(), x.image_grid_thw


def muse_settings(v, hidden):
    c = settings('muse-glimmer-1.5')
    c['vision_config'].update(
        num_hidden_layers=v.layers, hidden_size=v.dim, num_attention_heads=v.heads, intermediate_size=v.inner, pos_emb_height=v.table,
        pos_emb_width=v.table, max_position_embeddings=v.table**2,
        layer_types=['full_attention' if i in v.whole else 'window_attention' for i in range(v.layers)])
    c['text_config'].update(hidden_size=hidden)
    return c | dict(out_hidden_size=v.dim*v.merge**2, projector_hidden_size=v.projection[0][0])


def muse(v, hidden, release, kind):
    """Transformers, but with the table of positions turned: 5.28 ignores use_ij_pos_encoding and reads its columns as rows."""
    from transformers import MuseGlimmerConfig
    from transformers.models.muse_glimmer import modeling_muse_glimmer as code
    from transformers.vision_utils import get_vision_interpolation_indices_and_weights, get_vision_window_index
    config = MuseGlimmerConfig(**muse_settings(v, hidden))
    with torch.device('meta'):
        model = code.MuseGlimmerModel(config)
    model.vision_tower.rotary_emb = code.MuseGlimmerVisionRotaryEmbedding(config.vision_config)
    missing, unknown = model.load_state_dict({n.removeprefix('model.'): release(n) for n in shapes(v, hidden)}, strict=False, assign=True)
    assert not unknown and all(n.startswith('language_model.') for n in missing)

    def run(pixels):
        x, grid = film(v, pixels)
        index, share = get_vision_interpolation_indices_and_weights(grid, v.table, 'bilinear', align_corners=False, padding='zeros')
        out = model.get_image_features(x.to(kind), grid, interp_indices=index, interp_weights=share, output_hidden_states=True,
                                       tie_last_hidden_states=False)
        return out.pooler_output[0], out.hidden_states, get_vision_window_index(grid, 1, v.window*v.patch, v.patch)[0].numpy()
    return run


def muse_vllm(v, hidden, release, kind):
    """muse_glimmer.py of vLLM, which reads use_ij_pos_encoding, without the model of the text."""
    code = small_vllm.load(VLLM/'vllm/model_executor/models/muse_glimmer.py')
    c = muse_settings(v, hidden)
    config = NS(**c | dict(vision_config=NS(**c['vision_config']), text_config=NS(**c['text_config'])))
    model = code.MuseGlimmerForCausalLM.__new__(code.MuseGlimmerForCausalLM)
    nn.Module.__init__(model)
    model.text_config, model.vision_encoder = config.text_config, code.MuseGlimmerVisionEncoder(config)
    model.vision_adapter = code.MuseGlimmerVisionAdapter(config)
    model.vision_projection = nn.Linear(config.projector_hidden_size, hidden, bias=False)
    loaded = model.load_weights((n, release(n)) for n in shapes(v, hidden))
    assert loaded == {n for n, _ in model.named_parameters()}
    states = []
    for part in model.vision_encoder.transformer:
        part.register_forward_pre_hook(lambda part, x: states.append(x[0][0]))
        part.register_forward_hook(lambda part, x, y: states.append(y[0]))

    def run(pixels):
        states.clear()
        x, grid = film(v, pixels)
        out, = model._encode_pixel_values(x.to(kind), grid)
        order, _ = model.vision_encoder._get_sparse_permutation(*grid[0, 1:].tolist())
        return out, [*states[::2], states[-1]], order
    return run


KINDS = dict(qwen=[qwen], mistral=[mistral], muse=[muse, muse_vllm])


def official(code, v, hidden, release, kind=torch.float32):
    """run() of one of the above in this format, with arrays in FP32."""
    before = torch.get_default_dtype()
    torch.set_default_dtype(kind)
    try:
        run = code(v, hidden, lambda name: torch.from_numpy(release(name)).to(kind), kind)
    finally:
        torch.set_default_dtype(before)

    @torch.no_grad()
    def answer(pixels):
        out, states, order = run(pixels)
        return out.float().numpy(), [x.float().numpy() for x in states], order
    return answer


# ---- the comparison ----------------------------------------------------------------------------------------------------
class Stored:
    """The weights in a file, from the disk as they are used."""
    def __init__(self, path):
        self.file = np.load(path)

    def __contains__(self, name):
        return name in self.file

    def __call__(self, name):
        return widen(self.file[name])


def check_small(answers):
    for kind, codes in KINDS.items():
        v, hidden, release, grids = small(kind)
        reference, in_bf16 = Reference(release, v, rounded=False), Reference(release, v)
        for code in codes:
            runs = [official(code, v, hidden, release, k) for k in (torch.float32, torch.bfloat16)]
            for rows, columns in grids:
                pixels = picture(v, rows, columns)
                (exact, states, order), (rounded, _, _) = (run(pixels) for run in runs)
                apart = off(reference(pixels), exact), off(in_bf16(pixels), rounded), off(rounded, exact)
                each = [off(got, want) for got, want in zip(reference.states(pixels, order), states, strict=True)]
                print(f'{code.__name__} {rows}x{columns}: FP32 {apart[0]:.1e}, after every layer {max(each):.1e}; BF16 {apart[1]:.1e}, which is '
                      f'{apart[2]:.1e} from FP32', flush=True)
                assert apart[0] < 1e-5 and max(each) < 1e-5 and apart[1] < 1e-2
                name = f'{kind} {rows}x{columns}'
                answers.setdefault(name, exact), answers.setdefault(name+' bf16', bf16(rounded))


def check_release(name, path):
    v, release = description(name), Stored(path)
    hidden = v.projection[-1][0]
    want = shapes(v, hidden)
    assert {n: a.shape for n, a in release.file.items()} == want, set(release.file.files) ^ set(want)
    reference = Reference(release, v, rounded=False)
    images = [picture(v, *grid) for grid in ((14, 20), (40, 70))]
    ours = []
    for pixels in images:
        start = time.monotonic()
        ours.append(reference(pixels))
        print(f'{name}: {reference.grid(pixels)} in {time.monotonic()-start:.0f} s', flush=True)
    for code in KINDS[v.scaling]:
        run = official(code, v, hidden, release)
        for pixels, got in zip(images, ours):
            start = time.monotonic()
            apart = off(got, run(pixels)[0])
            print(f'{code.__name__} {reference.grid(pixels)}: FP32 {apart:.1e}, in {time.monotonic()-start:.0f} s', flush=True)
            assert apart < 1e-4
        del run
        gc.collect()                # before the next one takes as much


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--write', action='store_true')
    p.add_argument('weights', nargs='*', help='NAME=FILE, NAME as in config/models')
    a, answers = p.parse_args(), {}
    check_small(answers)
    if a.write:
        np.savez_compressed(ANSWERS, **answers)
    for item in a.weights:
        check_release(*item.split('=', 1))


if __name__ == '__main__':
    main()
