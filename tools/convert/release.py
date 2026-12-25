"""What the converters of all models share: the tensors of an official release, and how they get into a set (rapidtt/nn/weights.py)."""
import json
from pathlib import Path
import time

import numpy as np

from rapidtt.nn.weights import BITS, TILE, TILE_BYTES, Writer, check_versions

from . import tiles

AT_ONCE = 1 << 25                   # values of a matrix that each thread has in memory: 128 MB in FP32


def fp32(x):
    """What Release.raw() gives, in FP32. BF16 is the upper half of it."""
    if x.dtype != np.uint16:
        return np.asarray(x, 'f')
    x = x.astype('<u4')
    x <<= 16
    return x.view('f')


class Packed:
    """A matrix [outputs, inputs] that a release has in 4 bits: in FP32, and only the part that is asked for."""
    dtype = np.dtype('f')

    def __init__(self, codes, group, worth):
        """codes: bytes [outputs, inputs/2], the even input in the low bits. worth(codes, outputs, groups): their values, for some outputs, and
        for inputs each of which belongs to one of the groups of so many."""
        self.codes, self.group, self.worth, self.shape = codes, group, worth, (len(codes), 2*codes.shape[1])

    def __len__(self):
        return len(self.codes)

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self[:], dtype)

    def __getitem__(self, at):
        outputs, inputs = at if isinstance(at, tuple) else (at, slice(None))
        i = np.arange(self.shape[1])[inputs]
        c = self.codes[outputs][:, i[0]//2:i[-1]//2+1]
        c = np.stack([c & 15, c >> 4], -1).reshape(len(c), -1)[:, i[0] % 2:][:, :len(i)]
        return self.worth(c, outputs, i//self.group)


# What a code of FP4 (E2M1) and a byte of FP8 (E4M3) are worth
_E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], 'f')
_E4M3 = np.array([(-1)**(b >> 7)*((b & 7)/8+(b >> 3 & 15 > 0))*2.**(max(b >> 3 & 15, 1)-7) for b in range(256)], 'f')


def revision(folder):
    """[the repository, the commit], as far as the directory of a release says it: in a file REVISION with these two words, or in what `hf download` leaves
    there, which knows the commit alone."""
    if (folder/'REVISION').exists():
        return (folder/'REVISION').read_text().split()
    commits = {path.read_text().split()[0] for path in (folder/'.cache/huggingface/download').glob('*.metadata')}
    return [folder.resolve().name, commits.pop() if len(commits) == 1 else 'unknown']


class Release:
    """The tensors of a release in safetensors, from the disk as they are used."""
    KINDS = {'U8': 'u1', 'BF16': '<u2', 'F16': '<f2', 'F32': '<f4', 'I64': '<i8', 'F8_E4M3': 'u1'}

    def __init__(self, folder):
        self.folder = Path(folder)
        self.revision = revision(self.folder)
        self.where = {}
        for path in sorted(self.folder.glob('*.safetensors')):
            data = np.memmap(path, 'u1', 'r')
            start = 8+int(data[:8].view('<u8')[0])
            for name, t in json.loads(bytes(data[8:start])).items():
                if name != '__metadata__':
                    first, end = t['data_offsets']
                    self.where[name] = data[start+first:start+end], t['dtype'], t['shape']

    def __contains__(self, name):
        return name in self.where

    def raw(self, name):
        """As it is stored, BF16 as integers. A matrix is [outputs, inputs]. One in 4 bits is Packed."""
        if name+'_packed' in self:      # INT4 with a scale and an offset for so many inputs of an output
            codes, scale, offset = (self.raw(name+x) for x in ('_packed', '_scale', '_offset'))
            return Packed(codes, 2*codes.shape[1]//scale.shape[1], lambda c, outputs, groups:
                          (c+offset[outputs][:, groups].astype('f'))*scale[outputs][:, groups].astype('f'))
        data, kind, shape = self.where[name]
        x = data.view(self.KINDS[kind]).reshape(shape)
        if name+'_scale_2' in self:     # NVFP4: a scale in FP8 for so many inputs of an output, and one for the matrix
            scale, whole = self.raw(name+'_scale'), float(self.raw(name+'_scale_2').reshape(-1)[0])
            return Packed(x, 2*x.shape[1]//scale.shape[1], lambda c, outputs, groups: _E2M1[c]*_E4M3[scale[outputs][:, groups]]*np.float32(whole))
        return x

    def __call__(self, name):
        return fp32(self.raw(name))


class Set(Writer):
    """A line tells when it begins with a file, and how much it is in the end. beside: the directory of another set of the same model, named like its level,
    of which only index.json has to be there. What that one has in the same format, as it was rounded there, belongs to this one as well and is not made
    again. The file `links` names what the directory of this set lacks: for hard links, beside the other one."""
    def __init__(self, folder, about, beside=None, definition=1, *, resume=False):
        self.files, self.start, self.beside, self.there = set(), time.monotonic(), beside, {}
        self.part = Path(folder)/'index.part.json' if resume else None
        if beside:
            other = json.loads((beside/'index.json').read_text())
            check_versions(beside/'index.json', other)          # its matrices are taken as they are
            self.there = other['tensors']
            self.beside_up = self.there.get('draft.layers.0.mlp.up', {}).get('format')
            about['beside'] = dict(level=beside.name, about=other['about'])
        if self.part and self.part.exists():
            self.folder, self.index = Path(folder), json.loads(self.part.read_text())
            check_versions(self.part, self.index, definition)
            if self.index['about'] != json.loads(json.dumps(about)):
                raise ValueError(f'{self.part}: this set was begun in another way')
            self.files = set(self.index.pop('made'))
            self.there.update(self.index['tensors'])
        else:
            super().__init__(folder, about, definition)
            if self.part:
                self.keep()

    def keep(self):
        path = self.part
        part = path.with_suffix('.new')
        part.write_text(json.dumps(self.index | dict(made=sorted(self.files))))
        part.replace(path)

    def has(self, name, shape, format):
        """Whether the other set has this matrix."""
        t = self.there.get(name)
        if not t or (t['shape'], t['format']) != ([*shape], format):
            return False
        self.index['tensors'][name] = t
        return True

    def say(self, what):
        print(f'{time.monotonic()-self.start:6.1f} s  {what}', flush=True)

    def room(self, name, shape, format, file='weights'):
        if self.beside:                                 # no name that a file of the other set has
            file = f'{self.index["about"]["level"]}-{file}'
        if file not in self.files:
            if self.part:                                   # restart this file from its first matrix, never write through a link
                (self.folder/f'{file}.bin').unlink(missing_ok=True)
            self.files.add(file)
            self.say(file)
        return super().room(name, shape, format, file)

    def close(self):
        super().close()
        self.say(f'{self.folder}: {sum(path.stat().st_size for path in self.folder.iterdir())/1e9:.1f} GB')
        if self.beside:
            others = {t['file']+'.bin' for t in self.index['tensors'].values() if t['file'] not in self.files}
            others |= {name for name in ('usage.npy', 'live.npz') if (self.beside/name).exists()}
            if (self.beside/'often.npz').exists() and not (self.folder/'often.npz').exists():
                if self.index['tensors'].get('draft.layers.0.mlp.up', {}).get('format') == self.beside_up:
                    others.add('often.npz')
            (self.folder/'links').write_text(''.join(f'../{self.beside.name}/{name}\n' for name in sorted(others)))
        if self.part:
            self.part.unlink()


class Converter:
    """Puts tensors of a release into a set. Without a format it is the one that the level of precision has for the name. Matrices that have
    one in `moments`, the second moment of their inputs (fit.py), are rounded for it, others to the nearest."""
    def __init__(self, release, out, formats, moments):
        self.r, self.out, self.format, self.moments = release, out, formats.of, moments

    def matrix(self, name, *sources, format=None, file):
        """The matrices of the release that share their inputs, side by side."""
        parts = [self.r.raw(s+'.weight') for s in sources]
        shape = parts[0].shape[1], sum(map(len, parts))
        self.write(name, shape, lambda rows: np.concatenate([p[:, rows] for p in parts]).T, file, format)

    def table(self, name, source, file, format=None):
        """What the release has with a row for every token, as it stands."""
        x = self.r.raw(source)
        self.write(name, x.shape, lambda rows: x[rows], file, format)

    def vectors(self, name, *rows, format=None, file):
        rows, format = np.stack(rows), format or self.format(name)
        if not self.out.has(name, rows.shape, format):
            self.out.add(name, rows, format, file)

    def norm(self, name, source, file, format=None):
        self.vectors(name, self.r(source+'.weight'), format=format, file=file)

    def write(self, name, shape, values, file, format=None, step=None):
        """A matrix of any size. values(rows) gives some of its rows, which are the inputs, in FP32 or as Release.raw() has them."""
        format = format or self.format(name)
        if self.out.has(name, shape, format):
            return
        if name in self.moments and format in BITS:         # nothing is lost in the others
            self.out.add_tiles(name, self.moments[name](values(slice(0, shape[0])), format), shape, format, file)
        else:
            step = step or max(AT_ONCE//shape[1]//TILE, 1)*TILE
            self.place(name, shape, lambda rows: tiles.pack(fp32(values(rows)), format), file, format, step)

    def place(self, name, shape, made, file, format, step):
        """made(rows): the tiles of so many rows, as tiles.pack() gives them. Each thread makes some and writes them where they belong."""
        if self.out.has(name, shape, format):
            return
        path, offset = self.out.room(name, shape, format, file)
        line = -(-shape[1]//TILE)*TILE_BYTES[format]                # bytes of a row of tiles

        def put(first):
            x = made(slice(first, min(first+step, shape[0])))
            with path.open('r+b') as f:
                f.seek(offset+first//TILE*line)
                f.write(x.data)
        list(tiles.workers().map(put, range(0, shape[0], step)))
