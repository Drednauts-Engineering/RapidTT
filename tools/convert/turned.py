"""The head once more, for inputs that are turned first: what `Turned` of rapidtt/nn/head.py reads to find the words that can be the best ones. The head itself then decides between them, as before.

    python -m tools.convert.turned SET MOMENT.npy           adds it to a set that is there: a file more, nothing else changes

A logit depends on a few directions of the inputs much more than on the others: in the texts of the calibration the first 64 of the 3,072 of Mistral 5 Nano make 86 % of its variance, and the first 512 of them
95 %. So the inputs are turned until these come first, by the eigenvectors of their second moment, in the order of what they add to the logits. Then the matrix for the first UPPER inputs gets four bits, that for the
others two, and the errors of these matter little, whatever the text is about: nothing is left out. Leaving out the last directions loses the right word in 2 to 8 % of the rows, and two bits without a turn in .2 %.

    head.turn [inputs, inputs]      BFP8. The turned inputs are x @ turn
    head.first [UPPER, words]       BFP4: turn.T @ head, its first rows
    head.rest [others, words]       BFP2: the others

A set without them works as it did: the programs of before 12/25 do not know them, and those of today take `head.few` then, or `draft.head`.
"""
import json
import os
from pathlib import Path
import sys

if __name__ == '__main__':                              # before NumPy is there, as for fit.py
    os.environ.setdefault('OPENBLAS_CORETYPE', 'Haswell')
import numpy as np

from rapidtt.nn.weights import ALIGN, TILE, TILE_BYTES, Weights
from tools.weights.ldlq import threads

from . import tiles
from .release import fp32

UPPER = 512
NAMES = 'head.turn', 'head.first', 'head.rest'
FORMATS = dict(zip(NAMES, ('bfp8', 'bfp4', 'bfp2')))
FILE = 'head-turned'
SAMPLE = 32768                                          # words that say how much a direction adds to the logits


def second(rows):
    """The second moment of the inputs [rows, inputs]. A row counts as if all were of the same size, as in moments.py."""
    out = 0
    for first in range(0, len(rows), 4096):
        x = np.asarray(rows[first:first+4096], 'f')
        out = out+(x/(np.square(x).mean(1, keepdims=True)+1e-12)).T @ x
    return (out+out.T)/2


def turn(moment, head):
    """The tiles of head.turn. moment: that of the inputs. head: [inputs, words], as Release.raw() has it, or in FP32"""
    values, vectors = np.linalg.eigh(np.asarray(moment, 'd'))
    some = np.random.default_rng(1).permutation(head.shape[1])[:SAMPLE]
    counts = np.clip(values, 0, None)*np.square(vectors.T.astype('f') @ fp32(np.asarray(head[:, np.sort(some)]))).mean(1)
    return tiles.pack(np.ascontiguousarray(vectors[:, np.argsort(-counts, kind='stable')], 'f'), 'bfp8')


def make(moment, head):
    """(name, shape, format, tiles of so many of its rows) of the three matrices: these are made when they are asked for, by several threads."""
    inputs, words = head.shape
    first = turn(moment, head)
    turned = tiles.unpack(first, 'bfp8', (inputs, inputs))              # as the cards have it
    yield NAMES[0], (inputs, inputs), FORMATS[NAMES[0]], lambda rows: first.reshape(inputs//TILE, -1, first.shape[-1])[rows.start//TILE:-(-rows.stop//TILE)].reshape(-1, first.shape[-1])
    for name, start, end in (NAMES[1], 0, UPPER), (NAMES[2], UPPER, inputs):
        yield name, (end-start, words), FORMATS[name], lambda rows, start=start, name=name: tiles.pack(times(turned[:, start+rows.start:start+rows.stop], head), FORMATS[name])


def times(some, head):
    """some.T @ head in parts, for head can be in BF16"""
    return np.concatenate([some.T @ fp32(np.asarray(head[:, first:first+(1 << 15)])) for first in range(0, head.shape[1], 1 << 15)], 1)


def write(converter, head, file=FILE):
    """The three matrices of a new set, if the set beside it has them, or if its calibration knows the moment of what the head reads. converter: a release.Converter. head: [inputs, words]"""
    moment, shapes = getattr(converter.moments, 'moment', lambda name: None)('head'), ((len(head), len(head)), (UPPER, head.shape[1]), (len(head)-UPPER, head.shape[1]))
    if all(converter.out.has(name, shape, FORMATS[name]) for name, shape in zip(NAMES, shapes)) or moment is None or len(head) <= UPPER:
        return
    with threads(1):
        for name, shape, format, some in make(moment, head):
            converter.place(name, shape, some, file, format, 4*TILE)


def add(folder, moment):
    """Into a set that is there. Its other files and the other tensors of its index stay as they are."""
    folder, weights = Path(folder), Weights(folder)
    if any(name in weights.tensors for name in NAMES):
        raise ValueError(f'{folder} has {", ".join(NAMES)} already')
    shape = weights.shape('head')
    head = tiles.unpack(weights.tiles('head').reshape(-1, TILE_BYTES[weights.format('head')]), weights.format('head'), shape)
    index, offset, part = json.loads((folder/'index.json').read_text()), 0, folder/f'{FILE}.part'
    with open(part, 'wb') as f, threads(1):
        for name, (down, across), format, some in make(moment, head):
            offset = -(-f.tell()//ALIGN)*ALIGN
            f.seek(offset)
            for made in tiles.workers().map(some, [slice(i, min(i+4*TILE, down)) for i in range(0, down, 4*TILE)]):
                f.write(made.data)
            index['tensors'][name] = dict(shape=[down, across], format=format, file=FILE, offset=offset)
    os.replace(part, folder/f'{FILE}.bin')
    new = folder/'index.new'
    new.write_text(json.dumps(index))
    os.replace(new, folder/'index.json')


if __name__ == '__main__':
    tiles.own_library()
    add(sys.argv[1], np.load(sys.argv[2]))
