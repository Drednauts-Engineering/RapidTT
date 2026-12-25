"""Which rows of `down` of the experts of a set a step needs most often: `often` of rapidtt/nn/weights.py.

    python -m tools.convert.often MODEL LEVEL COUNTS --out often.npz [--release DIR] [--live live.npz] [--shares 2]

relu makes most inner values of an expert of Mistral 5 zero, for every row other ones, but some of them hardly ever. A card on which the experts do not all fit keeps the rows of `down` for
a part of the inner values of every unit, and its cores read the others in the RAM of the host when they need them. How large that part is depends on the format that LEVEL, a profile of
config/precision/MODEL, has for `up`: KEPT of nn/moe.py. COUNTS: a folder with a file counts-BB.npz for every block with experts, and counts-draft.npz: on [experts, inner], in how many rows of a
workload the inner value was not 0 (tests/reference/mistral5_often.py). live: live.npz of the set, if it has one, for it says which inner value stands where (tools/convert/live.py). shares: hosts
that have the experts between them. The file goes into the folder of every level of the model whose `up` has this format, on every host."""
import argparse
from pathlib import Path

import numpy as np

from rapidtt.nn import moe
from rapidtt.nn.weights import Live
from rapidtt.spec import CONFIG, MACHINE, precision

from .live import shape_of


def collect(params):
    """Flash only. Nano runs faster without the table, even on a single card."""
    return params['moe']['expert_latent_dim'] == 1536


def marks(counts, slots, shape, kept):
    """counts: of the inner values of an expert that a host has. slots: which of them stands where in his units, 0xffff: nobody. Returns the bits [units, inner values of a unit/8] of
    those that come first, `kept` of every unit."""
    of = np.where(slots == 0xffff, -1, np.append(counts, 0).astype(np.int64)[np.minimum(slots, len(counts))]).reshape(-1, shape.columns*moe.TILE)
    first = np.zeros(of.shape, bool)
    np.put_along_axis(first, np.argsort(-of, 1, kind='stable')[:, :kept], True, 1)
    return np.packbits(first, -1, 'little')


def make(count, names, shape, shares, live=None, up='mxfp4'):
    """count(name): the counts [experts, inner] of a layer. names: of the experts of each layer in the set. shape: the moe.Shape of a host. up: the format of that matrix"""
    whole, out = shape.inner//moe.TILE//shape.columns, dict(shares=np.array(shares))
    if live and live.shares != shares:
        raise ValueError(f'live.npz is for {live.shares} hosts, not for {shares}')
    for name in names:
        counts = np.split(count(name), shares, 1)
        out[f'{name}.units'] = live.units(name) if live else np.full(shape.experts, whole, np.uint8)
        for share in range(shares):
            slots, every = live.slots(name, share) if live else {}, np.arange(shape.inner)
            out[f'{name}.often.{share}'] = np.concatenate([marks(counts[share][e], slots.get(e, every), shape, moe.kept(shape, up)) for e in range(shape.experts)])
    return out


def main(args=None):
    from . import mistral5
    p = argparse.ArgumentParser(prog='python -m tools.convert.often', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('model', metavar='MODEL')
    p.add_argument('level', metavar='LEVEL')
    p.add_argument('counts', type=Path, metavar='COUNTS')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--release', type=Path, metavar='DIR')
    p.add_argument('--live', type=Path)
    p.add_argument('--shares', type=int, default=1)
    a = p.parse_args(args)
    release = mistral5.Release(a.release or MACHINE.releases[a.model])
    names, level = mistral5.experts(release.params), precision.load(CONFIG/f'precision/{a.model}/{a.level}.json', None)
    up, = {level.of(f'{name}.up') for name in names}

    def count(name):
        block = name.split('.')[1]                      # layers.B.mlp
        with np.load(a.counts/('counts-draft.npz' if name.startswith('draft') else f'counts-{block:>02}.npz')) as f:
            return f['on']
    shape = shape_of(release.params, a.shares)
    np.savez_compressed(a.out, **make(count, names, shape, a.shares, Live(np.load(a.live)) if a.live else None, up))
    print(f'{a.out}: {a.out.stat().st_size/1e6:.1f} MB. With `up` in {up} a card has {moe.kept(shape, up)} of the {32*shape.columns} rows of a unit')


if __name__ == '__main__':
    main()
