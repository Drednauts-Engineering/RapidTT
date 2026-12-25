"""Converted weights: matrices in tiles, the same files for any number of cards.

A set is a directory with index.json and the files that it names. A matrix is stored as a card multiplies with it, [inputs,
outputs], one tile behind the other, row by row, each as TT-Metal has a tile of its format on the host. So what one of n cards
needs of it is a rectangle of tiles. A vector is a matrix with one row.

index.json has two numbers beside what it says of the matrices, and a set without them has 1. A reader refuses a set with others: it
has to be made again.
  layout      how the files of a set are arranged and what its matrices are called: SET_LAYOUT here. It is counted up when a set that
              was made before cannot be read any more.
  definition  what the level of precision meant when the set was made: "definition" of config/precision/MODEL/LEVEL.json, 1 if the
              profile has none. It is counted up when a level of the same name stands for other weights. Sets that are no levels,
              those of the encoder of images and of the n-grams, have it too, and nobody asks them.
"""
import ctypes
from dataclasses import dataclass
import json
import os
from pathlib import Path

import numpy as np

TILE = 32
SET_LAYOUT = 1                      # see above
BITS = dict(bfp2=2, bfp2_t=2, bfp4=4, bfp8=8, mxfp4=4)
TILE_BYTES = dict(bfp2=320, bfp2_t=320, bfp4=576, bfp8=1088, bf16=2048, fp32=4096, mxfp4=576)
ALIGN = 4096                        # of a matrix in its file
# What a magnitude is worth in units, of which the exponent of its group is worth UNIT. In BFP that is the magnitude itself. The FP4 of the
# official releases (mxfp4) has 0, .5, 1, 1.5, 2, 3, 4 and 6 units. A tile of it, read as BFP4, is right except where the bits 0 and 2 of a
# magnitude are set: there it is 5.5 units too much, and kernels/nn_mxfp4.hpp puts it right with a second tile. So 7 is 1.5, and 5 is -.5: .5
# has the sign bit of a negative number. The groups are inputs of one output: so a tile in it is stored transposed. So is bfp2_t, for the same groups of inputs.
WORTH = {format: np.arange(1 << bits-1, dtype='f') for format, bits in BITS.items()}
WORTH['mxfp4'][[5, 7]] -= 5.5
UNIT = {format: 1 << bits-2 for format, bits in BITS.items()}


def tiles_of(a, turned=False):
    """[rows, columns] as [tiles, 64 groups, 16 values], zeros behind the end: a tile has four faces, a face 16 rows. turned: each tile
    is transposed."""
    down, across = (-(-n//TILE) for n in a.shape)
    a = np.pad(a, ((0, down*TILE-a.shape[0]), (0, across*TILE-a.shape[1])))
    a = a.reshape(down, 2, 16, across, 2, 16)
    return a.transpose((0, 3, 4, 1, 5, 2) if turned else (0, 3, 1, 4, 2, 5)).reshape(down*across, 64, 16)


def pack(a, format):
    """[rows, columns] in FP32 as tiles [tiles, bytes]. The 16 values of a group in BFP or MXFP4 share an exponent: that of the largest one,
    or the next, whichever is closer to them all."""
    t = tiles_of(np.asarray(a, 'f'), format in ('mxfp4', 'bfp2_t'))
    if format == 'fp32':
        return t.reshape(len(t), -1).view(np.uint8)
    if format == 'bf16':            # the nearest value, halves to the even one
        u = np.ascontiguousarray(t).view('<u4')
        return ((u+0x7fff+(u >> 16 & 1)) >> 16).astype('<u2').reshape(len(t), -1).view(np.uint8)
    bits, worth, unit = BITS[format], WORTH[format], UNIT[format]
    size, best, code, scale = np.abs(t), None, None, None
    exponent = np.frexp(size.max(-1, keepdims=True))[1]-1
    order = np.argsort(np.abs(worth))
    steps = np.abs(worth)[order]
    for e in (exponent, exponent+1):
        x = np.ldexp(size, -e)*unit
        m = np.searchsorted((steps[1:]+steps[:-1])/2, x) if format == 'mxfp4' else np.minimum(np.rint(x), len(worth)-1)
        off = np.square(np.ldexp((steps[m] if format == 'mxfp4' else m)/unit, e)-size).sum(-1, keepdims=True)
        if best is None:
            best, code, scale = off, m, e
        else:
            closer = off < best
            code, scale = np.where(closer, m, code), np.where(closer, e, scale)
    code = order[code.astype(np.uint8)].astype(np.uint8)
    code |= (((t < 0) ^ (worth[code] < 0)) & (code > 0)).astype(np.uint8) << bits-1         # there is no negative zero
    live = code.any(-1)
    scale = np.where(live, np.clip(scale[..., 0]+127, 0, 254), 0).astype(np.uint8)
    per = 8//bits
    code = code.reshape(len(t), -1, per)
    packed = np.zeros(code.shape[:2], np.uint8)
    for i in range(per):            # the first value in the low bits
        packed |= code[..., i] << i*bits
    return np.concatenate([scale, packed], 1)


def unpack(tiles, format, shape):
    """The values of pack() in FP32."""
    down, across = (-(-n//TILE) for n in shape)
    tiles = np.ascontiguousarray(tiles)
    if format == 'fp32':
        t = tiles.view('<f4')
    elif format == 'bf16':
        t = (tiles.view('<u2').astype('<u4') << 16).view('<f4')
    else:
        bits = BITS[format]
        codes = (tiles[:, 64:, None] >> np.arange(0, 8, bits, dtype=np.uint8) & (1 << bits)-1).reshape(len(tiles), 64, 16)
        top = 1 << bits-1
        t = np.where(codes & top, -1, 1)*np.ldexp(WORTH[format][codes % top]/UNIT[format], tiles[:, :64, None].astype(int)-127)
    t = t.reshape(down, across, 2, 2, 16, 16)
    t = t.transpose((0, 3, 5, 1, 2, 4) if format in ('mxfp4', 'bfp2_t') else (0, 2, 4, 1, 3, 5)).reshape(down*TILE, across*TILE)
    return t[:shape[0], :shape[1]].astype('f')


def check_versions(path, index, definition=None):
    """Refuses a set whose numbers (above) are not those that are wanted. path: of its index. definition: of the profile, None: it is
    no level."""
    for key, wanted in ('layout', SET_LAYOUT), ('definition', definition):
        if wanted is not None and (found := index.get(key, 1)) != wanted:
            whose = 'this program reads' if key == 'layout' else 'the level of precision is now'
            raise ValueError(f'{path} has {key} {found}, and {whose} {key} {wanted}: make the set again, or get one that fits (docs/spec.md, 3)')


class Writer:
    """Makes a set. about: what is worth knowing of it: the model, its revision, how it was rounded. definition: of the level, above."""
    def __init__(self, folder, about, definition=1):
        self.folder, self.index = Path(folder), dict(layout=SET_LAYOUT, definition=definition, about=about, tensors={})
        self.folder.mkdir(parents=True)

    def add(self, name, values, format, file='weights'):
        """values: [inputs, outputs] in FP32, or a vector. Rounded to the nearest."""
        values = np.atleast_2d(values)
        self.add_tiles(name, pack(values, format), values.shape, format, file)

    def add_tiles(self, name, tiles, shape, format, file='weights'):
        """What was rounded elsewhere, in the form of pack()."""
        down, across = (-(-n//TILE) for n in shape)
        if tiles.shape != (down*across, TILE_BYTES[format]):
            raise ValueError(f'{name}: {tiles.shape} are not the tiles of {shape} in {format}')
        path, offset = self.room(name, shape, format, file)
        with path.open('r+b') as f:
            f.seek(offset)
            f.write(np.ascontiguousarray(tiles).data)

    def room(self, name, shape, format, file='weights'):
        """Where the tiles of a matrix go, (path, offset), for whoever writes them later. That can be other processes."""
        if name in self.index['tensors']:
            raise ValueError(f'{name} is there twice')
        down, across = (-(-n//TILE) for n in shape)
        path = self.folder/f'{file}.bin'
        with path.open('ab') as f:
            offset = -(-f.tell()//ALIGN)*ALIGN
            f.truncate(offset+down*across*TILE_BYTES[format])
        self.index['tensors'][name] = dict(shape=[int(n) for n in shape], format=format, file=file, offset=offset)
        return path, offset

    def close(self):
        (self.folder/'index.json').write_text(json.dumps(self.index))


class Live:
    """Which inner values of the experts of a set do something, live.npz beside it (tools/convert/live.py). The others need no memory, and nobody has to bring them."""
    def __init__(self, arrays):
        """arrays: what np.load() gives for the file."""
        self.file, self.arrays, self.shares, self.first = arrays, {}, int(arrays['shares']), {}

    def _array(self, key):
        if key not in self.arrays:
            self.arrays[key] = self.file[key]           # now it comes from the disk
        return self.arrays[key]

    def units(self, name):
        """Of every expert (nn/moe.py), on a card of one of `shares` hosts: uint8 [experts]"""
        return self._array(f'{name}.units')

    def slots(self, name, share):
        """{expert: which of the inner values that this share has stands where in his units, 0xffff: nobody}, for those who have fewer than all."""
        units, slots = self.units(name).astype(int), self._array(f'{name}.slots.{share}')
        who = np.flatnonzero(units < int(self.file['whole']))
        each = len(slots)//max(int(units[who].sum()), 1)
        return dict(zip(who.tolist(), np.split(slots, np.cumsum(units[who])[:-1]*each))) if len(who) else {}


class Often:
    """Which inner values of the experts of a set are not 0 most often, often.npz beside it (tools/convert/often.py): a card can have only their rows of `down` (moe.rows_apart())."""
    def __init__(self, arrays):
        """arrays: what np.load() gives for the file."""
        self.file, self.shares, name = arrays, int(arrays['shares']), next(k for k in arrays if '.often.' in k)
        self.kept = int(np.unpackbits(arrays[name][:1]).sum())      # rows that it marks, of every unit as many

    def marks(self, name, share):
        """{expert: [his units, inner values of a unit/8], the lowest bit of a byte first}, for all experts, on a card of host `share` of `shares`"""
        units, bits = self.file[f'{name}.units'].astype(int), self.file[f'{name}.often.{share}']
        return dict(enumerate(np.split(bits, np.cumsum(units)[:-1])))


@dataclass(frozen=True)
class Part:
    shape: tuple
    tiles: np.ndarray               # bytes


class Weights:
    def __init__(self, folder, definition=None):
        """definition: that of the level of precision whose set this is, see check_versions()."""
        self.folder = Path(folder)
        index, (live, often) = json.loads((self.folder/'index.json').read_text()), (self.folder/f'{name}.npz' for name in ('live', 'often'))
        check_versions(self.folder/'index.json', index, definition)
        self.about, self.tensors, self.files = index['about'], index['tensors'], {}
        self.live, self.often = Live(np.load(live)) if live.exists() else None, Often(np.load(often)) if often.exists() else None

    def format(self, name):
        return self.tensors[name]['format']

    def shape(self, name):
        return tuple(self.tensors[name]['shape'])

    def size(self, name):
        """In bytes."""
        down, across = (-(-n//TILE) for n in self.shape(name))
        return down*across*TILE_BYTES[self.format(name)]

    def inner(self, i, n):
        """Which of how many parts of the inner values of the experts in this set are those of card i of n. A set can have the experts for the
        cards of one host alone: about says which share of them it is."""
        share, of = self.about.get('share', (0, 1))
        if n % of or i*of//n != share:
            raise ValueError(f'the experts for card {i} of {n} are not in share {share} of {of}')
        return i-share*n//of, n//of

    def tiles(self, name):
        """All tiles, [down, across, bytes], from the disk as they are used."""
        t = self.tensors[name]
        if t['file'] not in self.files:
            self.files[t['file']] = np.memmap(self.folder/f'{t["file"]}.bin', np.uint8, 'r')
        down, across = (-(-n//TILE) for n in t['shape'])
        size = down*across*TILE_BYTES[t['format']]
        return self.files[t['file']][t['offset']:t['offset']+size].reshape(down, across, -1)

    def forget(self, name):
        """Nobody will read the file of this tensor again: the memory that the system keeps it in can go to others."""
        file = self.tensors[name]['file']
        if self.files.pop(file, None) is not None:
            with open(self.folder/f'{file}.bin', 'rb') as f:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

    def values(self, name):
        """The numbers of a small matrix or of vectors, [rows, columns] in FP32."""
        tiles = self.tiles(name)
        return unpack(tiles.reshape(-1, tiles.shape[-1]), self.format(name), self.shape(name))

    def part(self, name, split=None, i=0, n=1):
        """What card i of n needs: everything, or the i-th of n equal parts of the inputs or outputs. They are whole tiles, so the last
        part can have zeros behind the end."""
        tiles, shape = self.tiles(name), list(self.shape(name))
        if split is not None and n > 1:
            axis = ('inputs', 'outputs').index(split)
            each = -(-tiles.shape[axis]//n)
            have = np.take(tiles, range(min(i*each, tiles.shape[axis]), min((i+1)*each, tiles.shape[axis])), axis) if axis else \
                tiles[i*each:(i+1)*each]
            lack = [(0, 0)]*3
            lack[axis] = 0, each-have.shape[axis]
            tiles, shape[axis] = np.pad(have, lack), each*TILE
        return Part(tuple(shape), np.ascontiguousarray(tiles).reshape(-1))


class Fewer(Weights):
    """A set of which some matrices in BFP8 get four bits when they are read: for a draft. Its proposals can be wrong, and the memory needs half as long for them."""
    def __init__(self, weights, names):
        vars(self).update(vars(weights))
        self.whole, self.names, self.made = weights, {n for n in names if n in weights.tensors and weights.format(n) == 'bfp8'}, {}

    def format(self, name):
        return 'bfp4' if name in self.names else self.whole.format(name)

    def tiles(self, name):
        if name not in self.names:
            return self.whole.tiles(name)
        if name not in self.made:
            tiles, size = self.whole.tiles(name), TILE_BYTES['bfp4']
            down, across, _ = tiles.shape
            x = unpack(tiles.reshape(-1, tiles.shape[-1]), 'bfp8', (down*TILE, across*TILE))
            self.made[name] = out = np.empty((down, across, size), np.uint8)
            from ..ops import backend
            f = backend().rapid_nn_pack                 # as pack(), but in milliseconds
            f.argtypes = ctypes.c_void_p, *[ctypes.c_int64]*4, ctypes.c_int, ctypes.c_void_p
            if f(x.ctypes.data, down, across, across*TILE, 1, 4, out.ctypes.data):
                raise ValueError(f'cannot pack {name}')
        return self.made[name]
