"""Which inner values of the experts of a set do something: `live` of rapidtt/nn/weights.py.

    python -m tools.convert.live MODEL --out live.npz [--release DIR] [--shares 2]

A sixth of those of Mistral 5 Flash do nothing: their column of `down` is 0 in the release. In the layers 7 and 9 it is three quarters. Nobody has to keep them, or to
bring them from the RAM of a host. python -m tools.convert puts the file into a set whose experts are in mxfp4, if that is worth it, and this makes it for a set that is there
already: it goes into the folder of every level of the model, on every host. It says how many units (nn/moe.py) each expert takes then, and for the experts of `shares`
hosts which inner value stands where. native/live.cpp says what that does to `down`."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from ctypes import c_double, c_int64, c_void_p
import os
from pathlib import Path
import time

import numpy as np

from rapidtt.nn import moe
from rapidtt.nn.weights import TILE
from rapidtt.ops import backend
from rapidtt.spec import MACHINE

from . import tiles
from .tiles import alone

LEAST = 8                           # units of an expert: he can be computed in so many slices (kernels/nn_experts_units.hpp), and each has some
WORTH = .05                         # of all units: if fewer can go there is no file, and every value stays as it is. In Mistral 5 Nano it would be .016


def order(down, units, columns):
    """down: the tiles of an expert, [inner, width, bytes]. Which of its inner values stands where in so many units, and the error of down, as a part of the sum of
    its squares."""
    f = backend().rapid_nn_order
    f.restype, f.argtypes = c_double, (c_void_p, c_int64, c_int64, c_int64, c_void_p)
    slots = np.empty(units*columns*TILE, '<u2')
    error = f(down.ctypes.data, down.shape[0]*TILE, down.shape[1]*TILE, len(slots)//16, slots.ctypes.data)
    if error < 0:
        raise ValueError(f'an expert with inner values that have no room in {units} units')
    return slots, error


def make(release, names, shape, shares, say=print):
    """names: the name of the experts of each layer in the set -> where they are in the release. shape: the moe.Shape of a host. Returns the arrays of the file, or
    None if it is not worth it."""
    columns, inner = shape.columns, shape.inner
    out, whole = dict(shares=np.array(shares), whole=np.array(inner//TILE//columns)), inner//TILE//columns
    if whole <= LEAST:
        return None

    def one(at, e):
        halves = []
        for share in range(shares):
            codes, exponents = (np.split(x, shares, 1)[share] for x in release.codes(at, e, 'w2'))
            halves.append(tiles.mxfp4(codes, exponents).reshape(inner//TILE, -1, moe.TILE_BYTES['mxfp4']))
        # What the two movers of a card hand over is the same number of units on all hosts
        live = [np.bitwise_or.reduce(np.asarray(codes), 0) for codes in np.split(release.codes(at, e, 'w2')[0], shares, 1)]
        count = max(int(np.count_nonzero(x & 7)+np.count_nonzero(x & 0x70)) for x in live)
        units = min(whole, max(LEAST, -(-count//(columns*TILE))))
        if units == whole:
            return units, None, 0.
        slots, errors = zip(*(order(half, units, columns) for half in halves))
        return units, slots, float(np.mean(errors))
    with ThreadPoolExecutor(int(os.environ.get('OMP_NUM_THREADS', os.cpu_count())), initializer=alone) as pool:
        for name, at in names.items():
            begin = time.monotonic()
            units, slots, errors = zip(*pool.map(lambda e: one(at, e), range(shape.experts)))
            out[f'{name}.units'] = np.array(units, np.uint8)
            some = [s for s in slots if s]
            for share in range(shares):
                out[f'{name}.slots.{share}'] = np.concatenate([s[share] for s in some]) if some else np.empty(0, '<u2')
            say(f'{name}: {np.mean(units)/whole:.3f} of the units are left, {len(some)} experts have fewer. The error of down is '
                f'{np.mean([x for x, s in zip(errors, slots) if s] or [0]):.1e} of them. {time.monotonic()-begin:.0f} s', flush=True)
    left = np.mean([out[f'{name}.units'] for name in names])/whole
    return out if left <= 1-WORTH else None


def shape_of(params, shares):
    """The moe.Shape of the experts that a host has. params: params.json of a release of Mistral 5"""
    m = params['moe']
    return moe.Shape(params['dim'], m['num_experts'], m['num_experts_per_tok'], m['expert_hidden_dim']//shares, m['expert_latent_dim'], False, 'relu2')


def main(args=None):
    from . import mistral5
    p = argparse.ArgumentParser(prog='python -m tools.convert.live', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('model', metavar='MODEL')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--release', type=Path, metavar='DIR')
    p.add_argument('--shares', type=int, default=1, help='hosts that have the experts between them')
    a = p.parse_args(args)
    release = mistral5.Release(a.release or MACHINE.releases[a.model])
    if made := make(release, mistral5.experts(release.params), shape_of(release.params, a.shares), a.shares):
        np.savez(a.out, **made)
    else:
        print(f'It is not worth it: less than {WORTH} of the units would go')


if __name__ == '__main__':
    main()
