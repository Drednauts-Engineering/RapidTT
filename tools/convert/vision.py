"""The encoder of images of a release as a set of converted weights: what rapidtt/vision_weights.py lists, with `vision.` before every name,
but what comes before its layers, and their matrices, as rapidtt/nn/patches.py uses them: vision.start, vision.N.front and vision.N.back, a row
of tiles.

    python -m tools.convert.vision RELEASE OUT [IMAGE...]

RELEASE is the directory of the release, or a link to it, named like the model in config/models/. OUT is the folder vision-N beside the sets of the model, with the N
that rapidtt/nn/patches.py calls ORDER (rapidtt/nn/weights.py), which there is for each precision. The encoder is the same for all of them: its matrices
are in BFP8, as the kernels of the layers want them, and norms, biases and `start` in BF16. DeepSeek V4.1 needs no set: its engine makes the same of the
official weights when it starts.

IMAGE: files with photos, pages and drawings, 8,000 patches or more of all together. With them the weights of the matrices LOFI get five significant bits,
and the FPU needs one phase for a product instead of two. They are rounded so that the errors of a matrix make up for each other in what these images multiply
it with (fit.py). The set says which matrices, and which images it has seen. `down` has the most inputs: it takes 20,000 patches and most of the time to
find out what they do together, and is worth less than the others.

    python -m tools.convert.vision --lofi front,out,up,down RELEASE OUT IMAGE..."""
import argparse
from functools import cached_property, partial
from hashlib import sha256
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from rapidtt import images
from rapidtt.nn import patches
from rapidtt.nn.weights import TILE, Writer
from rapidtt.spec import CONFIG, model
from rapidtt.vision_weights import is_matrix, tensors
from tools.weights.ldlq import threads

from . import tiles
from .fit import Fit
from .release import Release

SIDE = 16                           # patches of picture()
LOFI = 'front', 'out', 'up'         # what gets weights of five bits, if there are images: of LOFI in rapidtt/nn/patches.py
ENOUGH = 2                          # patches that all images together have for each input of a matrix at least
DAMP = .01                          # of fit.py. One number of x is a giant, and the mean of the squares is mostly its own
APART = .8                          # So much of what two inputs do together counts. With this the errors in other images are the least: with two patches for
                                    # an input those of `down` in Qwen4 are 1.43 % instead of 1.53 %, and 1.66 % if every weight is rounded for itself


def picture(v):
    """Smooth shapes with some noise, as every release takes an image: BF16 bits of numbers from -1 to 1."""
    rng, n = np.random.default_rng(0), SIDE*v.patch
    y, x = np.mgrid[:n, :n]/100
    waves = [np.sin(a*x+b*y+c)*d for a, b, c, d in rng.uniform(-3, 3, (12, 4))]
    shapes = np.stack([sum(waves[i::3]) for i in range(3)], -1)/3+rng.normal(0, .03, (n, n, 3))
    return (shapes.clip(-1, 1).astype('<f4').view('<u4') >> 16).astype('<u2')


def pixels(v, file):
    """What the encoder gets of a file."""
    from rapidtt import image_input                     # it needs Pillow, which the hosts of the cards do not have
    with patch.object(images, 'VISION', v), patch.object(image_input, 'VISION', v):
        return image_input.scale(Path(file).read_bytes())[1]


def bfp8(x):
    """What the packer of a card leaves of these rows."""
    padded = np.pad(x, [(0, -n % TILE) for n in x.shape])
    return patches.LARGER*tiles.unpack(tiles.pack(padded, patches.FORMAT), patches.FORMAT, padded.shape)[:len(x), :x.shape[1]]


def five(weights, format):
    """pack() for LoFi, in which the FPU takes the first five bits of a weight."""
    return tiles.pack(patches.near(weights, 5), format)


class Seen:
    """What some images multiply a matrix with, on the cards and exactly: the second moment of its inputs, and their means."""
    def __init__(self, centered):
        self.centered, self.rows, self.h, self.have, self.exact = centered, 0, 0., 0., 0.

    def add(self, have, exact):
        have = np.ascontiguousarray(have, 'f')
        with threads(int(os.environ.get('OMP_NUM_THREADS', os.cpu_count()))):
            self.h = self.h+have.T @ have
        self.rows, self.have, self.exact = self.rows+len(have), self.have+have.sum(0, dtype='d'), self.exact+exact.sum(0, dtype='d')

    def moment(self, inputs=slice(None)):
        """Of these inputs. A bias makes up for what their mean does."""
        have = self.have/self.rows
        h = (self.h/self.rows-(np.outer(have, have) if self.centered else 0))[inputs][:, inputs].astype('f')
        alone = np.diagonal(h).copy()
        h *= APART
        h[np.diag_indices_from(h)] = alone
        return h

    @cached_property
    def fit(self):
        return Fit(self.moment(), DAMP)

    def tiles(self, scale, w, bias, copies=None):
        """For patches.columns(). scale: how much w is larger than the matrix of the release. copies: inputs, and those that get the same."""
        have, exact = self.have/self.rows, self.exact/self.rows
        if copies:
            of, to = copies
            inputs = np.arange(len(w))
            inputs[to] = of
            fit, have, exact = Fit(self.moment(inputs), DAMP), have[inputs], exact[inputs]
        else:
            fit = self.fit
        made = fit(w, patches.FORMAT, 5)
        if bias is not None:
            bias = bias+(exact @ w/scale-have @ tiles.unpack(made, patches.FORMAT, w.shape)).astype('f')
        return made, bias


class Images:
    """What some images give in the encoder, exactly, layer by layer as its weights come (patches.prepare)."""
    def __init__(self, v, some=(), lofi=()):
        """some: pixels. With none, picture() says what there is behind the layers. lofi: which matrices are rounded for them, to five bits. The others are
        rounded to the nearest."""
        self.v, self.pixels, self.lofi = v, [*some] or [picture(v)], lofi

    def start(self, w):
        from tests.vision_reference import Converted
        self.encoder, self.all = e, _ = Converted(w, self.v), []
        for pixels in self.pixels:
            grid = e.grid(pixels)
            order, windows = e.order(*grid), e.windows(*grid)
            self.all.append(SimpleNamespace(x=e.start(pixels)[order], turns=[t[order] for t in e.angles(*grid)],
                                            windows=None if windows is None else windows[order]))
        few, most = sum(len(one.x) for one in self.all), self.v.inner if 'down' in self.lofi else self.v.dim
        if self.lofi and few < ENOUGH*most:
            raise ValueError(f'the images have {few} patches, and a matrix has {most} inputs')

    def normed(self, x):
        """What comes to a matrix behind a norm: the FPU cuts x off, and what comes out is divided."""
        size = np.sqrt((x.var(-1, keepdims=True) if self.v.norm == 'layer' else np.square(x).mean(-1, keepdims=True))+self.v.eps)
        return patches.taken(x)/size, x/size

    def layer(self, i, w):
        """The images go through layer i, whose weights are these. Returns what rounds its matrices for them, or nothing."""
        v, e, lofi, seen = self.v, self.encoder, self.lofi, {name: Seen(self.v.norm == 'layer') for name in patches.LOFI}
        e.w = w
        for one in self.all:
            x, h = one.x, e.norm(f'{i}.norm1', one.x)
            a = e.attend(*(e.turn(t, one.turns) for t in e.qk(i, h)), e.values(i, h), None if i in v.whole else one.windows)
            if 'front' in lofi:
                seen['front'].add(*self.normed(x))
            if 'out' in lofi:
                seen['out'].add(bfp8(a), a)
            x = x+e.linear(f'{i}.out', a)
            u = e.activate(e.linear(f'{i}.up', e.norm(f'{i}.norm2', x)), v.activation)
            if 'up' in lofi:
                seen['up'].add(*self.normed(x))
            if 'down' in lofi:
                seen['down'].add(bfp8(u), u)
            one.x = x+e.linear(f'{i}.down', u)
        return {name: dict(pack=five, fit=partial(seen[of].tiles, scale)) for name, of, scale in (
            ('qk', 'front', patches.CUT), ('v', 'front', patches.CUT), ('up', 'up', patches.CUT), ('out', 'out', 1/patches.LARGER),
            ('down', 'down', 1/patches.LARGER)) if of in lofi}

    def end(self):
        return patches.Exit.of(self.v).seen(np.concatenate([one.x for one in self.all]))


def convert(folder, v, release, about, files=(), lofi=LOFI):
    """folder: of the set. v: the Vision of the model. about: as for Writer. files: of images. lofi: what is rounded for them."""
    more = dict(lofi=[*lofi], images={Path(file).name: sha256(Path(file).read_bytes()).hexdigest() for file in files}) if files else {}
    out = Writer(folder, dict(about, order=patches.ORDER, **more))
    for name, x in patches.prepare(v, tensors(v, release), Images(v, [pixels(v, file) for file in files], lofi if files else ()), tiles.pack):
        if x.dtype == np.uint8:
            shape, format = (TILE, TILE*len(x)), patches.FINE if name == 'start' else patches.FORMAT
        else:
            shape, format = x.shape, patches.FORMAT if is_matrix(name, x) else 'bf16'
            x = tiles.pack(np.pad(x, [(0, -n % TILE) for n in shape]), format)
        out.add_tiles('vision.'+name, x, shape, format, 'vision')
    out.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('release', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('images', type=Path, nargs='*')
    p.add_argument('--lofi', default=','.join(LOFI))
    a = p.parse_args()
    tiles.own_library()
    release = Release(a.release)
    convert(a.out, model.load(CONFIG/f'models/{Path(os.path.abspath(a.release)).name}.json').vision, release,
            dict(model=release.revision[0], revision=release.revision[1], rounding='ldlq' if a.images else 'nearest'), a.images, a.lofi.split(','))


if __name__ == '__main__':
    main()
