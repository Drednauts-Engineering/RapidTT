"""Makes a set of converted weights from another one that has more bits: the same tensors, the matrices in the formats of another level.

    python -m tools.convert.again FROM ... OUT --level standard [--moments DIR] [--minutes 4]

A tensor that FROM has in the format of the level is copied, and if there are more sets, from the first one that has it so. All others are
made from the first set. A matrix that has a second moment of its inputs in DIR (moments.py) is rounded for it (fit.py), another one to the
nearest. From BFP8 to BFP4 the error is that from the release and 1/256 of it more.

It makes one file of the set after the other, and begins none that could last longer than --minutes from now, but always one. Then, or if it
was stopped, the same command goes on behind the last complete file. It ends with 0 when the set is complete, and with 75 when it has to go
on.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

if __name__ == '__main__':          # before NumPy is there, as in __main__.py
    os.environ.setdefault('OPENBLAS_CORETYPE', 'Haswell')

import numpy as np

from rapidtt.nn.weights import BITS, TILE, TILE_BYTES, Weights, Writer, check_versions
from rapidtt.spec import CONFIG, precision

from . import fit, tiles
from .fit import OUTPUTS, Moments, workers


class Values:
    """A matrix of a set for fit.py, which wants some outputs at a time, or whole rows of tiles as a matrix of their own."""
    def __init__(self, tiles, format):
        """tiles [down, across, bytes]"""
        self.tiles, self.format, self.shape = tiles, format, (len(tiles)*TILE, tiles.shape[1]*TILE)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, at):
        if isinstance(at, slice):
            return Values(self.tiles[at.start//TILE:at.stop//TILE], self.format)
        part = np.ascontiguousarray(self.tiles[:, at[1].start//TILE:-(-at[1].stop//TILE)])
        return tiles.unpack(part.reshape(-1, part.shape[-1]), self.format, (len(self), part.shape[1]*TILE))


def nearest(w, format):
    """The tiles of Values in another format."""
    def some(first):
        part = w[:, slice(first, first+OUTPUTS)]
        return tiles.pack(part, format).reshape(len(part)//TILE, -1, TILE_BYTES[format])
    parts = np.concatenate(list(workers().map(some, range(0, w.shape[1], OUTPUTS))), 1)
    return parts.reshape(-1, parts.shape[-1])


class Making(Writer):
    """A set that gets one complete file after the other. index.part.json says which ones it has."""
    def __init__(self, folder, about, definition=1):
        self.part = Path(folder)/'index.part.json'
        if self.part.exists():
            self.folder, self.index = Path(folder), json.loads(self.part.read_text())
            check_versions(self.part, self.index, definition)
            if self.index['about'] != json.loads(json.dumps(about)):
                raise ValueError(f'{folder} was begun in another way')
            for path in self.folder.glob('*.bin'):
                if path.stem not in self.files():
                    path.unlink()
        else:
            super().__init__(folder, about, definition)
            self.keep()

    def files(self):
        return {t['file'] for t in self.index['tensors'].values()}

    def keep(self):
        new = self.part.with_suffix('.new')
        new.write_text(json.dumps(self.index))
        os.replace(new, self.part)

    def close(self):
        super().close()
        self.part.unlink()


def convert(sources, out, formats, moments, about, minutes=1e9):
    """sources: Weights, the one with the most bits first. formats: a precision profile. moments: fit.Moments, or {}. True when the set is
    complete."""
    start, slowest, source = time.monotonic(), 0, sources[0]
    want = {name: formats.of(name) if t['format'] in BITS else t['format'] for name, t in source.tensors.items()}
    ready = {name: s for s in reversed(sources) for name in want if s.format(name) == want[name]}
    names = want.keys()-ready.keys()                    # to be rounded
    if any(want[name] == 'bfp2_t' for name in names):
        raise ValueError('Mistral 5 compact needs the release to calibrate its experts: use python -m tools.convert')
    how = dict(rounding='nearest') if names else {}
    if moments:
        without = [x for x in source.tensors if x in names and x not in moments]
        how = dict(rounding='fitted', damping=fit.DAMP, moments=moments.about, nearest=without)
    made = Making(out, sources[-1].about | about | dict(formats=formats.value) | how, formats.definition)
    for file in dict.fromkeys(t['file'] for t in source.tensors.values()):
        now = time.monotonic()
        if file in made.files():
            continue
        if slowest and now-start+1.5*slowest > 60*minutes:
            return False
        for name, t in source.tensors.items():
            if t['file'] != file:
                continue
            if name in ready:
                new = ready[name].tiles(name)
                new = new.reshape(-1, new.shape[-1])
            else:
                new = (moments[name] if name in moments else nearest)(Values(source.tiles(name), t['format']), want[name])
            made.add_tiles(name, new, source.shape(name), want[name], file)
        made.keep()
        slowest = max(slowest, time.monotonic()-now)
        print(f'{time.monotonic()-start:6.1f} s  {file}', flush=True)
    made.close()
    return True


def main(args=None):
    p = argparse.ArgumentParser(prog='python -m tools.convert.again', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('sources', type=Path, metavar='FROM', nargs='+')
    p.add_argument('out', type=Path, metavar='OUT')
    p.add_argument('--level', default='standard')
    p.add_argument('--moments', type=Path, metavar='DIR')
    p.add_argument('--minutes', type=float, default=1e9)
    a = p.parse_args(args)
    sources = [Weights(folder) for folder in a.sources]
    formats = precision.load(CONFIG/f'precision/{sources[0].about["model"]}/{a.level}.json', None)
    moments = Moments(a.moments) if a.moments else {}
    if not convert(sources, a.out, formats, moments, dict(level=a.level, source=' and '.join(f.name for f in a.sources)),
                   a.minutes):
        print(f'{a.out} is not complete yet: the same command goes on')
        sys.exit(75)


if __name__ == '__main__':
    main()
