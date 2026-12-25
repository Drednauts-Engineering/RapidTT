"""Three-tier EP. The fixed compact GDDR image is distinct from its PCIe layout.

Never reinterpret a wire size as GDDR capacity or an index into devconv.
Both files are existing read-only stores. No weight conversion or host service
once traces are running.
"""
import errno
from functools import cache
import hashlib
import json
import mmap
import os
import threading

import numpy as np

from . import trits
from ..spec import HUB, LAYOUT, MACHINE, MODEL
from .expert_store import BLOCKS, Store, PAGE, folder

PAGES, LUT, TI = 1440, 1024, 1
PITCH = {TI: 1792, **PAGE}
# Packets of the compact GDDR homes. TB1920 (trits.py, kernels/v41_home_sfpu.hpp) holds the same native BFP2 pages as the
# T1792-I disk/PCIe packets, expanded on the card by 174 bitwise SFPU instructions per page instead of 926.
WARM_PACKETS = {'t1792-i': PITCH[TI], 'tb1920': 1920}
WIDTHS = BLOCKS['gate'], BLOCKS['gate'], BLOCKS['down']     # K blocks of Gate, Up, Down
STEP = 6        # rows that one decode step verifies: a token and five proposals


def card_only(gate_up, down):
    """Whether an expert never is in host RAM and has no compact form, for its formats (bits): there are packets of BFP2 only. Also
    for arrays."""
    return (gate_up == 4) | (down == 4)


def warm_mode(expert_set, card, layer):
    """EXPERT_WARM of an EP program: 0 no compact GDDR home on this (card, layer), 1 T1792-I, 2 TB1920."""
    if (card, layer) not in getattr(expert_set, 'warm_layers', ()):
        return 0
    return 2 if getattr(expert_set, 'warm_packet', PITCH[TI]) == WARM_PACKETS['tb1920'] else 1


def fills(dev, card, layer):
    """Whether an EP program puts experts from host RAM into compact homes: into the replaceable ones of this layer."""
    return card == HUB and dev.panel_cache and layer in dev.panel_slots


def aside(dev, card, layer):
    """What brings the experts from host RAM to these homes beside the programs (aside.py), if something does."""
    return getattr(dev, 'fetch', None) if fills(dev, card, layer) else None


CODE = {TI: 3, 2: 1, 4: 2}


def matrix_bytes(fmt):
    return PAGES*PITCH[fmt] + (LUT if fmt == TI else 0)


# Bytes of an expert in BFP2: in native pages and in a compact home (TB1920, with one more packet per DRAM bank for the dictionary) on a
# card, and in host RAM.
NATIVE, COMPACT, PACKED = 3*matrix_bytes(2), 3*(PAGES+8)*WARM_PACKETS['tb1920'], 3*matrix_bytes(TI)


@cache
def swizzle(k):
    if k not in WIDTHS:
        raise ValueError('invalid expert K')
    s, b = np.divmod(np.arange(PAGES), k)
    return b*(PAGES//k) + (s & ~7) + ((s+3*b+5) & 7)


def native(matrix, k):
    """devconv [s,k|1,pitch] -> native matrix: one physical packet per bank."""
    a = matrix.reshape(PAGES//k, k|1, -1)
    if a[:, k:].any():
        raise ValueError('nonempty devconv pad')
    y = np.empty((PAGES, a.shape[-1]), a.dtype)
    y[swizzle(k).reshape(-1, k)] = a[:, :k]
    return y


own, BLOCK = threading.local(), 4096


def straight(view):
    """The bytes of a view of a mapped file, up to a BFP2 matrix, from the disk past the page cache. What goes to host RAM for good needs no
    room there, which the kernel would first have to clear: that took as long as the reading. The next call of this thread has the same memory."""
    if not hasattr(own, 'room'):
        own.room = mmap.mmap(-1, matrix_bytes(2)+2*BLOCK)
    at = view.ctypes.data-np.frombuffer(view._mmap, 'u1').ctypes.data
    skip = at % BLOCK
    try:
        file = os.open(view.filename, os.O_RDONLY | getattr(os, 'O_DIRECT', 0))
        try:                                                            # whole blocks, to memory that begins with a page
            n = os.preadv(file, [memoryview(own.room)[:-(-(skip+view.size)//BLOCK)*BLOCK]], at-skip)
        finally:
            os.close(file)
    except OSError as e:
        if e.errno != errno.EINVAL:
            raise
        return view                                                     # a file system without this
    if n < skip+view.size:
        raise OSError(f'{view.filename} ended early')
    return np.frombuffer(own.room, 'u1', view.size, skip)


class NativeStore(Store):
    def __init__(self, precision, rank):
        super().__init__(precision, rank)
        self.wire_place = MACHINE.place(precision.packing['files'], f'packing.files of precision {precision.name}')
        self.wire, self.stream = {}, {}
        self.converted = {folder(s): (self.place.path/folder(s)).is_dir() for s in LAYOUT.shards_of(rank)}
        self.mid = [0]*LAYOUT.cards
        self.warm = set()
        self.warm_layers = set()
        self.warm_packet = WARM_PACKETS[precision.packing['card']]

    def has(self, layer, eid):
        """Whether this host has the converted pages of an expert."""
        return self.converted[folder(eid)] and self.entry(layer, eid).keys() >= {*self._keys(layer, eid)}

    def bits(self, layer, eid):
        if (layer,eid) in self.warm:
            return self.wire_bits(layer,eid)
        return super().bits(layer,eid)

    def parts(self, layer, eid):
        if (layer,eid) in self.warm:
            return ((PAGES+8)*self.warm_packet,)*3
        a, b = self.formats(layer, eid)
        return tuple(matrix_bytes(f) for f in (a,a,b))

    def _native(self, layer, eid):
        """The native BFP2 pages of an expert from the packed set. The packets are bank-swizzled, as pages on a card are."""
        def pages(record):
            fmt, off = record
            src = self._image(layer, eid, off, fmt)
            if fmt == TI:
                packets, lut = src[:-LUT].reshape(PAGES, -1), src[-LUT:].view('<u4')
                src = trits.native(*trits.from_t1792(packets), lut)
            return np.ascontiguousarray(src).reshape(PAGES, -1).view('<u4')
        return [pages(record) for record in self._record(layer, eid)]

    def compact(self, layer, eid):
        """The packets of an expert in a compact home."""
        # Existing T1792-I disk packets are already bank-swizzled. Only
        # replicate the trailing LUT in the final row during this upload.
        out = []
        for fmt, off in self._record(layer, eid):
            if fmt != TI:
                raise ValueError('non-TI matrix in compact tier')
            src, image = self._image(layer, eid, off, fmt), np.zeros((PAGES+8, self.warm_packet), 'u1')
            packets = src[:-LUT].reshape(PAGES, -1)
            if self.warm_packet == PITCH[TI]:
                image[:PAGES] = packets
            else:
                trits.transcode(packets, image[:PAGES])
            image[PAGES:, :LUT] = src[-LUT:]
            out.append(image.view('<u4'))
        return out

    def matrices(self, layer, eid):
        if (layer,eid) in self.warm:
            return self.compact(layer, eid)
        if not card_only(*self.formats(layer, eid)) and not self.has(layer, eid):
            return self._native(layer, eid)
        return [native(a,k) for a,k in zip(super().matrices(layer,eid), WIDTHS, strict=True)]

    def edition(self, shard):
        """The installed set of packets of a shard, to compare with the other host. An extra set is optional."""
        stamp = hashlib.sha256()
        try:
            for layer in range(MODEL.depth):
                name = f'{folder(shard)}/layer-{layer:02d}'
                checks = self.wire_place.file(name+'.sha256').read_bytes()
                index = self.wire_place.file(name+'.json').read_bytes()
                if hashlib.sha256(index).hexdigest().encode() not in checks.split():
                    return None
                self.wire_place.file(name+'.bin', json.loads(index)['bytes'])
                stamp.update(checks)
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return stamp.digest()[:10]

    def _record(self, l, e):
        """(format, offset in the packed set) of Gate, Up and Down. An expert that is on cards only has no offset, and the set
        is not opened for it."""
        gu, dn = self.formats(l,e)
        if card_only(gu, dn):
            yield from ((gu,None), (gu,None), (dn,None))
            return
        # A second shard for the steps may have only the packed set here. No converted BFP4 pages of its own are needed.
        where = folder(e)
        if str(e) not in self.wire.get(l, {}):
            f = self.wire_place.file(f'{where}/layer-{l:02d}.json')
            meta = json.loads(f.read_text())
            if meta['format'] != 't1792-i-v1' or meta['rank'] != e % LAYOUT.expert_shards or meta['layer'] != l:
                raise ValueError(f'incompatible TI index {f}')
            self.stream[l, where] = np.memmap(self.wire_place.file(f'{where}/layer-{l:02d}.bin', meta['bytes']), 'u1', 'r')
            self.wire.setdefault(l, {}).update(meta['experts'])
        row = self.wire[l][str(e)]
        if self.converted.get(where) and row['calib_rank'] != self.entry(l,e).get('calib_rank', row['calib_rank']):
            raise ValueError('inconsistent native/TI calibration order')
        for role in ('gu','dn'):
            f, off = row.get(f'{role}2', (None,0))
            if f not in (TI,2) or off < 0 or off % 64:
                raise ValueError(f'{self.wire_place} has no valid {role}2 packets of expert {l}/{e}, which can be in host RAM')
            yield f, off
            if role == 'gu':
                yield f, off+matrix_bytes(f)

    def wire_formats(self, l, e):
        g, _, d = self._record(l,e)
        return g[0], d[0]

    def wire_parts(self, l, e):
        return tuple(matrix_bytes(f) for f, _ in self._record(l,e))

    def wire_bits(self, l, e):
        g, d = self.wire_formats(l,e)
        return CODE[g]<<4 | CODE[d]<<6

    def _image(self, l, e, off, fmt):
        end, data = off+matrix_bytes(fmt), self.stream[l, folder(e)]
        if end>len(data):
            raise ValueError('truncated TI matrix')
        return data[off:end]

    def wire_matrices(self, l, e, out=None):
        """Return live contiguous K stripes and, for TI only, one trailing 1 KiB LUT. out: the bytes for all three, one after the other."""
        records = list(self._record(l,e))
        if out is None:
            out = np.empty(sum(matrix_bytes(fmt) for fmt,_ in records),'u1')
        for (fmt,off), k in zip(records,WIDTHS,strict=True):
            p = PAGES*PITCH[fmt]
            src = straight(self._image(l,e,off,fmt))
            dst, out = out[:len(src)], out[len(src):]
            np.take(src[:p].reshape(PAGES,-1),swizzle(k),0,dst[:p].reshape(PAGES,-1),'clip')     # with "raise" it makes a copy first
            dst[p:] = src[p:]
            yield dst.view('<u4')


def blocks(routes, rows):
    """Expert IDs [layer, block, use], a block being so many consecutive rows of the calibration."""
    n = len(routes)//rows
    return routes[:n*rows].reshape(n,rows,MODEL.depth,MODEL.moe.top_k).transpose(2,0,1,3).reshape(MODEL.depth,n,-1)


def demand(prior, routes, rows=STEP):
    """One job per distinct expert in each block, not one per token."""
    if len(routes) < rows:
        return prior
    result = np.empty_like(prior)
    for l,row in enumerate(blocks(routes,rows)):
        hits = np.zeros((len(row),MODEL.moe.experts),np.bool_)
        hits[np.arange(len(row))[:,None],row] = True
        result[l] = hits.sum(0)
    return result


def places(prior, routes):
    """The place of every expert in its layer [layer, expert], the busiest of the calibration first."""
    order = np.lexsort((-prior, -demand(prior,routes)))
    place = np.empty_like(order)
    np.put_along_axis(place, order, np.arange(place.shape[1])[None], 1)
    return place


# How the experts share the room. expert_homes.py uses this for a rank, tools/levels.py for any machine.
def replaceable(wanted, experts, room, ram):
    """How many replaceable homes, if so many experts have no other home on a card yet. room: bytes for them there, ram: on the
    host. They are fewer than wanted if the rest of the room would not hold those for whom host RAM is too small."""
    return max(0, min(wanted, experts, room//COMPACT-max(0,experts-ram//PACKED)))


LEAST = 1/3                             # of the replaceable homes: with fewer of them an engine does not start (expert_homes.check_room), and tools/levels.py says so


def extras(count):
    """So many of the other host's RAM experts on a pair of single cards. The last quarter rarely helps."""
    return 3*count//4


def share(must, experts, room, ram, slots, extra=0):
    """What a host does with so many experts that could be in its RAM, as if its cards were one. must: bytes on the cards of all others. room, ram: bytes for
    experts there. slots: replaceable homes, if there is room for them. Returns how many get a home of their own, and the bytes that are lacking
    on the cards and in RAM."""
    left = room-must
    if left >= experts*COMPACT:
        return experts, (0, 0)
    least = int(LEAST*slots)*COMPACT
    return (max(0, left//COMPACT-replaceable(slots+extra, experts, left, ram)),
            (max(0, least-left), max(0, (experts-max(0, left-least)//COMPACT)*PACKED-ram)))


def on_a_card(precision):
    """Bytes of native pages of every expert [layer, expert], and whether it never can be in host RAM for its formats."""
    gate_up, down = precision.experts
    size = np.array([0, 0, matrix_bytes(2), 0, matrix_bytes(4)])
    return 2*size[gate_up]+size[down], card_only(gate_up, down)


def native_top(place, left):
    """The line: experts before this place in their layer have native pages. place: of the experts with compact homes, left: bytes
    beside these homes."""
    n = left//(NATIVE-COMPACT)
    return MODEL.moe.experts if n >= len(place) else int(np.sort(place)[n]) if n > 0 else 0
