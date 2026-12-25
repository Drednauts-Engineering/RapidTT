"""Compare a converted set with the release, weight by weight (tools/convert/qwen4.py):

    python -m tests.check_qwen4_weights RELEASE SET [--layers 0-3]
    python -m tests.check_qwen4_weights RELEASE TABLE --ngrams
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from rapidtt.nn.weights import BITS, TILE, Weights, unpack
from tools.convert import qwen4 as convert
from tools.convert.release import Release, fp32


def off(want, got, format):
    """The sum of the squares of the errors and that of the numbers, and the largest error in units of what the format may lose: in BFP a
    step of the exponent of the largest number in a group of 16, in BF16 half a step of the number itself, in FP32 nothing."""
    group, bits = (16, BITS[format]-2) if format in BITS else (1, 8)
    want, got = (np.pad(x, ((0, 0), (0, -x.shape[1] % group))).reshape(-1, group) for x in (want, got))
    error, step = np.abs(got-want), np.ldexp(1., np.frexp(np.abs(want).max(1))[1]-1-bits)
    if format == 'fp32':
        step = np.zeros_like(step)
    return np.array([np.square(error, dtype='d').sum(), np.square(want, dtype='d').sum(), (error.max(1)/(step+1e-45)).max()])


def piece(tensors, weights, name, first, end):
    format, shape = weights.format(name), weights.shape(name)
    got = unpack(weights.tiles(name)[first//TILE:-(-end//TILE)].reshape(-1, weights.tiles(name).shape[-1]), format,
                 (end-first, shape[1]))
    return off(tensors(name, first, end), got, format)


def check(release, folder, layers=None, threads=8, note=print):
    """Every weight of a set, or of some layers. Prints the relative error of each kind, and fails if a number is off by more than its
    format explains."""
    tensors, weights, table = convert.Tensors(release), Weights(folder), {}
    names = [n for n in weights.tensors if layers is None or n.startswith('layers.') and int(n.split('.')[1]) in layers]
    assert layers is not None or len(weights.about['layers']) < tensors.depth or set(names) == set(tensors), 'other names'
    with ThreadPoolExecutor(threads) as pool:
        jobs = {}
        for name in names:
            shape = weights.shape(name)
            assert shape == tensors.shapes[name], name
            step = tensors.stacks.get(name) or max(TILE, (1 << 23)//shape[1]//TILE*TILE)
            jobs[name] = [pool.submit(piece, tensors, weights, name, i, min(i+step, shape[0])) for i in range(0, shape[0], step)]
        for name, parts in jobs.items():
            parts = np.array([p.result() for p in parts])
            kind = name.split('.', 2)[2] if name.startswith('layers.') else name
            table.setdefault((weights.format(name), kind), []).append([*parts[:, :2].sum(0), parts[:, 2].max()])
    for (format, kind), rows in sorted(table.items()):
        rows = np.array(rows)
        error = np.sqrt(rows[:, 0]/rows[:, 1])
        note(f'{format} {kind:28s} {len(rows):3d} weights: '+('equal' if not error.any() else f'relative error {error.mean():.4f}, '
             f'at most {error.max():.4f}; worst number {rows[:, 2].max():.2f} of what the format may lose'))
        assert rows[:, 2].max() <= 1.0001, kind
        # What the release has in BF16 stays as it is, but for the scale of the norm that is multiplied into `inject`.
        assert format in BITS or kind.endswith('inject') or not error.any(), kind


def check_ngrams(release, folder, threads=8, note=print):
    about = json.loads((Path(folder)/'ngrams.json').read_text())
    rows, width = about['rows'], about['width']
    table = np.memmap(Path(folder)/'ngrams.bin', 'u1', 'r').reshape(rows, width//16+width)
    numbers = {int(n.split('_')[-1].split('.')[0]): n for n in release.where if '.ngram_embedding.shard_' in n}
    shards = [release.raw(numbers[i]) for i in range(len(numbers))]
    assert sum(map(len, shards)) == rows

    def part(shard, first, at):
        want, made = fp32(shard[first:first+65536]), table[at+first:at+min(first+65536, len(shard))]
        code = made[:, width//16:].reshape(len(made), -1, 16)
        got = np.ldexp(np.where(code & 128, -1, 1)*(code & 127)/64, made[:, :width//16, None].astype(int)-127).reshape(want.shape)
        return off(want, got.astype('f'), 'bfp8')
    with ThreadPoolExecutor(threads) as pool:
        starts = np.cumsum([0, *map(len, shards)])
        jobs = [pool.submit(part, s, i, at) for s, at in zip(shards, starts) for i in range(0, len(s), 65536)]
        got = np.array([job.result() for job in jobs])
    error = np.sqrt(got[:, 0].sum()/got[:, 1].sum())
    note(f'{rows} rows of the n-grams: relative error {error:.4f}, worst number {got[:, 2].max():.2f} of what the format may lose')
    assert got[:, 2].max() <= 1.0001


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('release', type=Path)
    p.add_argument('folder', type=Path)
    p.add_argument('--layers')
    p.add_argument('--ngrams', action='store_true')
    p.add_argument('--threads', type=int, default=6)
    a = p.parse_args()
    if a.ngrams:
        return check_ngrams(Release(a.release), a.folder, a.threads)
    first, last = map(int, a.layers.split('-')) if a.layers else (None, None)
    check(Release(a.release), a.folder, a.layers and range(first, last+1), a.threads)


if __name__ == '__main__':
    main()
