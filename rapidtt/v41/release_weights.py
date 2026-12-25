"""The dense weights: every tensor of the official release but the routed experts, and the n-gram table.

config/official.json (written by tools/weights) names their directory below the weights of the machine, and the archives in it: STORED
npz files of the official bytes with the SHA256 of every file and member. For each tensor it gives the shape, the type served and how
that comes about, always exactly:
  bf16      official BF16, zero-copy                       (kind 30)
  f32       official F32, zero-copy                        (kind 0)
  widen     BF16 -> F32                                    (kind 0)
  fp8       E4M3 x UE8M0 block scale -> BF16               (kind 30)
  product   F32(a) * F32(b)                                (kind 0; gate of the n-gram table = q_weight*k_weight)
Which format a matrix has on the cards is the matter of the precision profile. The n-gram table is a row file: 256 E4M3
bytes and then 8 UE8M0 block scales per row (264 B), 15 rows per 4 KiB page, first the table of one layer, then that of
the other. The draft model (draft_weights.py) comes from the shards of the release itself.
"""
import ast
from dataclasses import dataclass
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import struct
from threading import Lock
import zipfile

import numpy as np

from ..spec import MACHINE, MODEL, NGRAM
from .draft_weights import _E4M3FN, _UE8M0

CONFIG = Path(__file__).resolve().parents[2]/'config/official.json'
ROW = MODEL.ngram.dim
SCALES = ROW//32
ROW_BYTES = ROW + SCALES     # Engram row: 256 x E4M3 + 8 x UE8M0 block scales
PAGE = 4096
ROWS_PER_PAGE = PAGE//ROW_BYTES     # 15 rows per 4 KiB page (136 B pad): one page read per cold row
_DTYPES = {'<u2': np.dtype('<u2'), '<f4': np.dtype('<f4'), '|u1': np.dtype('u1')}


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple
    kind: int               # 0: FP32, 30: BF16, as librapidtt numbers them

    @property
    def size(self):
        return math.prod(self.shape)*{0: 4, 30: 2}[self.kind]


def row_offset(r):
    return r // ROWS_PER_PAGE * PAGE + r % ROWS_PER_PAGE * ROW_BYTES


def table_bytes(rows):
    return (rows + ROWS_PER_PAGE - 1) // ROWS_PER_PAGE * PAGE


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def file_sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


class Archive:
    """STORED npz opened as one read-only mapping; members are zero-copy arrays."""

    def __init__(self, place, entry):
        self.place, self.entry = place, entry
        self.lock = Lock()
        self.members = None

    def _open(self):
        path = self.place.file(self.entry['file'], self.entry['size'])
        need(file_sha256(path) == self.entry['sha256'], f'SHA256 mismatch for {path}')
        with path.open('rb') as f:
            self.map = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        members = {}
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                need(info.compress_type == zipfile.ZIP_STORED and info.filename.endswith('.npy'),
                     f'invalid member {info.filename} in {path}')
                name_len, extra_len = struct.unpack_from('<HH', self.map, info.header_offset + 26)
                start = info.header_offset + 30 + name_len + extra_len
                major = self.map[start + 6]
                hlen = (struct.unpack_from('<H', self.map, start + 8)[0] if major == 1
                        else struct.unpack_from('<I', self.map, start + 8)[0])
                hdr_end = start + (10 if major == 1 else 12) + hlen
                header = ast.literal_eval(bytes(self.map[start + (10 if major == 1 else 12):hdr_end]).decode('latin1'))
                need(not header['fortran_order'] and header['descr'] in _DTYPES, f'invalid npy {info.filename}')
                dtype, shape = _DTYPES[header['descr']], tuple(header['shape'])
                count = int(np.prod(shape)) if shape else 1
                need(hdr_end + count * dtype.itemsize == start + info.file_size, f'size {info.filename}')
                members[info.filename[:-4]] = np.frombuffer(self.map, dtype, count, hdr_end).reshape(shape)
        self.members = members

    def __getitem__(self, name):
        with self.lock:
            if self.members is None:
                self._open()
        return self.members[name]


def _fp8_rows(weight, scale, start, stop, block):
    """Exact BF16 bits of rows [start, stop) of an E4M3 matrix with UE8M0 (bh x bw) block scales."""
    bh, bw = block
    k = weight.shape[1]
    values = _E4M3FN[weight[start:stop]]
    s = _UE8M0[scale[start // bh:(stop + bh - 1) // bh]]
    s = np.repeat(s, bh, axis=0)[start % bh:start % bh + (stop - start)]
    values = (values.reshape(stop - start, k // bw, bw) * s[:, :, None]).reshape(stop - start, k)
    bits = values.view('<u4')
    need(np.isfinite(values).all() and not (bits & 0xffff).any(), 'nonfinite or inexact BF16 source')
    return (bits >> 16).astype('<u2')


def _layer(name):
    """Tensors of the whole model come before those of the layers."""
    return int(name.split('.')[1]) if name.startswith('blk.') else -1


class Store:
    def __init__(self, config=CONFIG):
        cfg = json.loads(Path(config).read_text())
        self.revision, self.repo = cfg['revision'], cfg['repo']
        self.place = MACHINE.place(cfg['directory'], f'"directory" of config/{Path(config).name}')
        self.archives = {k: Archive(self.place, v) for k, v in cfg['archives'].items()}
        self.specs = cfg['tensors']
        self.cache = {}
        self.lock = Lock()
        self.engram, self.draft = cfg.get('engram_table'), cfg.get('draft', ())     # the draft model: its shards
        # In this order the matrices get their addresses on the cards.
        self.tensors = {name: Tensor(name, tuple(self.specs[name]['shape']), self.specs[name]['kind'])
                        for name in sorted(self.specs, key=_layer)}
        if self.engram:
            self.tensors[self.engram['name']] = Tensor(self.engram['name'], (self.engram['rows'], ROW), 30)
        self.ngram = NGRAM      # which rows of the table a text looks up
        self._table = None

    def member(self, ref):
        archive, member = ref
        return self.archives[archive][member]

    def _whole(self, name):
        s = self.specs[name]
        op, src = s['op'], s['src']
        if op in ('bf16', 'f32'):
            return self.member(src[0])
        if op == 'widen':
            return (self.member(src[0]).astype('<u4') << 16).view('<f4')
        if op == 'product':
            a, b = (((self.member(r).astype('<u4') << 16).view('<f4')) for r in src)
            return a * b
        if op == 'fp8':
            w = self.member(src[0])
            return _fp8_rows(w, self.member(src[1]), 0, w.shape[0], tuple(s['block']))
        raise ValueError(f'unknown recipe {op}')

    def _rows(self, name, start, stop):
        s = self.specs[name]
        if s['op'] == 'fp8':
            return _fp8_rows(self.member(s['src'][0]), self.member(s['src'][1]), start, stop, tuple(s['block']))
        return self._whole(name)[start:stop]

    def read(self, name, index=None, transient=False):
        if self.engram and name == self.engram['name']:
            need(index is not None, 'whole Engram table reads are not supported')
            return memoryview(self.rows_bf16([index]).reshape(-1).view('u1'))
        s = self.specs[name]
        if index is not None:
            need(len(s['shape']) >= 2 and 0 <= index < s['shape'][0], f'{name} index {index} out of bounds')
            return memoryview(np.ascontiguousarray(self._rows(name, index, index + 1)).reshape(-1).view('u1'))
        if s['op'] in ('bf16', 'f32'):
            return memoryview(self._whole(name).reshape(-1).view('u1'))
        with self.lock:
            hit = self.cache.get(name)
        if hit is not None:
            return memoryview(hit)
        data = np.ascontiguousarray(self._whole(name)).reshape(-1).view('u1')
        if not transient:
            with self.lock:
                self.cache[name] = data
        return memoryview(data)

    def require(self, rank, draft=False):
        """Fail now if this host lacks a file that its rank reads. None: the only host reads all."""
        for entry in (*(a.entry for a in self.archives.values()), self.engram, *(self.draft if draft else ())):
            if rank is None or rank in entry['hosts']:
                self.place.file(entry['file'])

    # Engram rows (row file) ---------------------------------------------------------------
    def _fd(self):
        with self.lock:
            if self._table is None:
                fd = os.open(self.place.file(self.engram['file'], table_bytes(self.engram['rows'])), os.O_RDONLY)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
                self._table = fd
        return self._table

    def packed_rows(self, keys):
        fd = self._fd()
        out = bytearray(len(keys) * ROW_BYTES)
        view = memoryview(out)
        limit = self.engram['rows']
        for i, key in enumerate(keys):
            need(0 <= key < limit, f'Engram row {key} out of bounds')
            n = os.preadv(fd, [view[i * ROW_BYTES:(i + 1) * ROW_BYTES]], row_offset(key))
            need(n == ROW_BYTES, f'short Engram read at row {key}')
        return out

    @staticmethod
    def decode_rows(packed):
        raw = np.frombuffer(packed, np.uint8).reshape(-1, ROW_BYTES)
        values = _E4M3FN[raw[:, :ROW]].reshape(-1, SCALES, 32) * _UE8M0[raw[:, ROW:]][:, :, None]
        values = values.reshape(-1, ROW)
        need(np.isfinite(values).all(), 'nonfinite Engram row')
        return values

    def rows_f32(self, keys):
        return self.decode_rows(self.packed_rows(keys))

    def rows_bf16(self, keys):
        bits = self.rows_f32(keys).view('<u4')
        need(not (bits & 0xffff).any(), 'inexact BF16 Engram row')
        return (bits >> 16).astype('<u2')
