"""Compare images.py and image_input.py with the official code of Qwen4, Mistral 5 and Muse Glimmer 1.5: the grids of all sizes() of
tests/test_images.py, and the pixels and the tokens of all files() of tests/test_srv_image_input.py. Takes a minute, and needs PyTorch,
torchvision, Transformers and mistral_common, the releases (docs/spec.md, 4), and the source of vLLM:

    pip install numpy pillow torch torchvision transformers mistral-common
    git clone https://github.com/vllm-project/vllm && export RAPIDTT_VLLM=$PWD/vllm         # compared with 5bf5220
    python -m tests.check_image_release [--write]

--write: digests of what the official code makes become tests/fixtures/images.json, for the tests in these two files.

A file takes the way that it takes in vLLM, which all three releases recommend: vLLM opens it, turns it as its EXIF data say and puts white
behind what is transparent, and the processor of the release does the rest. Transformers itself, given a URL, turns the picture, too, but
drops the transparency and shows the colours that lie under it.
"""
import argparse
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from transformers import AutoImageProcessor, AutoProcessor
from transformers.models.muse_glimmer import image_processing_muse_glimmer
from transformers.models.qwen2_vl import image_processing_qwen2_vl
from mistral_common.protocol.instruct.chunk import ImageChunk
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from rapidtt import images
from rapidtt.image_input import ImageError, released, scale
from rapidtt.images import Grid, plan
from rapidtt.spec import MACHINE
from tests.test_images import ANSWERS, active, digest, grids, sizes
from tests.test_srv_image_input import LEVELS, files
from tests.vision_reference import cells

LOADER = Path(os.environ.get('RAPIDTT_VLLM', 'vllm'))/'vllm/multimodal/image.py'


def opened():
    """What ImageMediaIO of vLLM does with the bytes of a file. The version of vLLM for Mistral 5 has the same functions."""
    spec = importlib.util.spec_from_file_location('vllm_multimodal_image', LOADER)
    code = importlib.util.module_from_spec(spec)
    parts = {'vllm.logger': MagicMock(), 'vllm.utils.import_utils': MagicMock(has_torchcodec_image_decoding=lambda: False)}
    with patch.dict(sys.modules, parts):
        spec.loader.exec_module(code)
    return lambda content: code.convert_image_mode(code.normalize_image(code.open_image(io.BytesIO(content))), 'RGB')


# ---- the official code: plan(width, height), and make(image) -> the pixels [3, height, width] and the tokens in the prompt ----------------
def joined(patches, rows, columns):
    """The pixels of patches [rows*columns, 3, side, side] in reading order."""
    side = patches.shape[-1]
    return patches.reshape(rows, columns, 3, side, side).permute(2, 0, 3, 1, 4).reshape(3, rows*side, columns*side)


def qwen4(release, v):
    p = AutoImageProcessor.from_pretrained(release)

    def plan(width, height):
        size = image_processing_qwen2_vl.smart_resize(height, width, p.patch_size*p.merge_size, p.size.shortest_edge, p.size.longest_edge)
        return Grid(*(n//p.patch_size for n in size))

    def make(image):
        """The patches come cell by cell, and every colour of one twice: an image is a film of two frames. The tokens are those of
        processing_qwen4.py, replace_image_token()."""
        out = p(images=[image], return_tensors='pt')
        _, *grid = out.image_grid_thw[0].tolist()
        frames = out.pixel_values.reshape(-1, 3, 2, p.patch_size, p.patch_size)
        assert torch.equal(frames[:, :, 0], frames[:, :, 1])
        patches = torch.empty_like(frames[:, :, 0])
        patches[torch.from_numpy(cells(*grid, p.merge_size).ravel())] = frames[:, :, 0]
        return joined(patches, *grid), [v.token]*(len(patches)//p.merge_size**2)
    return plan, make


def mistral5(release, v):
    encoder = MistralTokenizer.from_file(f'{release}/tekken.json').instruct_tokenizer.image_encoder

    def plan(width, height):
        columns, rows = encoder._image_to_num_tokens(NS(size=(width, height)))
        return Grid(rows*v.merge, columns*v.merge)

    def make(image):
        out = encoder(ImageChunk(image=image))
        return torch.from_numpy(np.ascontiguousarray(out.image)), out.tokens
    return plan, make


def muse_glimmer(release, v):
    whole = AutoProcessor.from_pretrained(release)
    p = whole.image_processor

    def plan(width, height):
        size = image_processing_muse_glimmer.smart_resize(height, width, p.patch_size*p.merge_size, p.max_image_tokens)
        return Grid(*(n//p.patch_size for n in size))

    def make(image):
        """Here a patch comes twice as a whole."""
        out = whole(images=[image], text=whole.image_token, return_tensors='pt')
        _, *grid = out.image_grid_thw[0].tolist()
        frames = out.pixel_values.reshape(-1, 2, 3, p.patch_size, p.patch_size)
        assert torch.equal(frames[:, 0], frames[:, 1])
        begin, *tokens = out.input_ids[0].tolist()
        assert begin == whole.tokenizer.bos_token_id
        return joined(frames[:, 0], *grid), tokens
    return plan, make


RELEASES = {'qwen4-35b-a3b': qwen4, 'mistral-5-nano': mistral5, 'muse-glimmer-1.5': muse_glimmer}       # Flash has the tekken.json of Nano


def attempt(refusal, f, *args):
    """None: f refuses them."""
    try:
        return f(*args)
    except refusal:
        return None


def check(name, code, image):
    """Digests of the official answers for a release, when the code here gives the same."""
    with active(name) as v:
        official_plan, make = code(MACHINE.releases[name], v)
        want, found = grids(official_plan), grids(plan)
        for size, a, b in zip(sizes(), want.tolist(), found.tolist()):
            assert a == b, f'{name} plans {a} patches for {size}, not {b}'
        answers = {}
        for what, content in files().items():
            theirs, ours = attempt(ValueError, make, image(content)), attempt(ImageError, scale, content)
            if theirs is None or ours is None:
                assert theirs is ours, f'{name}: only one of the two refuses {what}'
                answers[what] = None
                continue
            (pixels, tokens), (grid, ours) = theirs, ours
            bits = pixels.to(torch.bfloat16).permute(1, 2, 0).contiguous().view(torch.uint16).numpy()       # what its encoder begins with
            ours = ours if ours.dtype == np.uint16 else LEVELS[ours]
            assert bits.shape == ours.shape, f'{name} makes {bits.shape} of {what}, not {ours.shape}'
            assert (bits == ours).all(), f'{name} makes {(bits != ours).any(-1).mean():.2%} of the pixels of {what} in another way'
            assert tokens == released(grid.ids(images.FIRST)), f'{name} has other tokens for {what}'
            answers[what] = f'{grid.rows}x{grid.columns} {digest(bits)}'
        refused = ', '.join(what for what, answer in answers.items() if answer is None)
        print(f'{name}: the same for {len(want):,} sizes and {len(answers)} files. Refused: {refused or "none"}', flush=True)
        return dict(grids=digest(want), files=answers)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--write', action='store_true')
    a, image = p.parse_args(), opened()
    answers = {name: check(name, code, image) for name, code in RELEASES.items()}
    if a.write:
        ANSWERS.write_text(json.dumps(answers, indent=1)+'\n')


if __name__ == '__main__':
    main()
