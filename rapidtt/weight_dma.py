"""Immutable, process-private PCIe segments for P150A direct pull.

The TT runtime shipped with RapidTT exports tt-kmd-lib via libtt-umd.so.0.
Use its read-only IOMMU mappings, not the limited NoC iATU window pool.
The reader issues wide PCIe transactions with separate DMA and XY fields.
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
import mmap
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

from .spec import MACHINE

# Segments of 2 MiB and more are made of pages of that size. With pages of 4 KiB the IOMMU has 512 times as many addresses to translate, and a
# card reads a few percent slower, more if other processes use the RAM (docs/measure.md).
HUGE = 2 << 20
POPULATE, COLLAPSE = 23, 25     # MADV_POPULATE_WRITE (Linux 5.14) and MADV_COLLAPSE (6.1), for which Python has no names
PIECE, THREADS = 32 << 20, 4    # of a segment, for one call of whole()
DRIVER = '/sys/class/tenstorrent'
MANY = 8 << 30                  # bytes of all segments from which on they need the room of the page cache, too: forget()


def _driver(tt):
    # tt-umd v0.9.17, tt-kmd-lib/api/tt-kmd-lib/tt_kmd_lib.h
    lib = c.CDLL(str(Path(tt.__file__).resolve().parent/'build/lib/libtt-umd.so.0'))
    ptr = c.c_void_p
    addr = c.POINTER(c.c_uint64)
    lib.tt_device_open.argtypes = [c.c_char_p, c.POINTER(ptr), c.c_int]
    lib.tt_pin_pages.argtypes = [ptr, ptr, c.c_size_t, c.c_int, addr, addr]
    lib.tt_unpin_pages.argtypes = [ptr, ptr, c.c_size_t]
    lib.tt_device_close.argtypes = [ptr]
    lib.tt_noc_read32.argtypes = [ptr, c.c_uint8, c.c_uint8, c.c_uint64, c.POINTER(c.c_uint32)]
    lib.tt_noc_write32.argtypes = [ptr, c.c_uint8, c.c_uint8, c.c_uint64, c.c_uint32]
    lib.tt_noc_read.argtypes = lib.tt_noc_write.argtypes = [ptr, c.c_uint8, c.c_uint8, c.c_uint64, ptr, c.c_size_t]
    return lib


def _check(code, op):
    if code:
        raise OSError(abs(code), f'{op}: {os.strerror(abs(code))}')


def chips(tt):
    """{number: (unique id, PCI address)} of the chips of this host. TT-Metal counts only those that the process sees: the second card of a host has
    number 0 if it is alone. So the number says nothing about the device of the driver."""
    found, section = {}, ''
    for line in Path(tt.cluster.serialize_cluster_descriptor()).read_text().splitlines():
        if line[:1].strip():
            section = line.split(':')[0]
        elif m := re.match(r'\s+(\d+):\s*(\S+)', line):
            found[section, int(m[1])] = m[2]
    return {n: (int(found['chip_unique_ids', n]), address) for (section, n), address in found.items() if section == 'chip_pci_bdfs'}


def device_file(tt, chip, root=DRIVER):
    """/dev/tenstorrent/N of a chip. What is pinned for one card is not there for another: that one would read garbage."""
    _, address = chips(tt).get(chip, (0, None))
    for path in Path(root).iterdir():                       # tenstorrent!N
        if address and (path/'device').resolve().name == address:
            return '/dev/'+path.name.replace('!', '/')
    raise ValueError('expert DMA requires an attached MMIO card')


def forget(folder):
    """Take the files below a folder out of the page cache. The weights that processes before this one have read fill the RAM of the host, and pages of
    2 MiB need room in one piece."""
    for at, _, names in os.walk(folder):
        for path in (Path(at, name) for name in names):
            if path.is_file() and path.stat().st_size >= HUGE and os.access(path, os.R_OK):
                file = os.open(path, os.O_RDONLY)
                try:
                    os.posix_fadvise(file, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(file)


def whole(pages, patience, libc=c.CDLL(None, use_errno=True)):
    """Make pages of 2 MiB at these addresses, in memory that was just mapped. Others may write to it already: nothing changes for them. A fault
    takes such a page only if one is free, else 4 KiB ones. MADV_COLLAPSE also moves away what is in the way, which takes milliseconds if it is in
    vain: after so many failures the others stay as they are. Returns where no page was made."""
    def failed(at):
        return any(libc.madvise(c.c_void_p(at), c.c_size_t(size), what) for size, what in ((mmap.PAGESIZE, POPULATE), (HUGE, COLLAPSE)))
    left = []
    for at in pages:
        if len(left) >= patience or failed(at):
            left.append(at)
    return left


class DMASegments:
    """Back the exact same segment table without a /dev/shm payload copy."""
    def __init__(self, tt, card, lengths, xy):
        chip, = card.get_device_ids()
        path = device_file(tt, chip)
        self.tt, self.others = tt, []                                   # others: (another card that reads all of this, what is pinned for it)
        self.pins = []
        self.data = []
        self.shift = []
        self.threads, self.pieces = ThreadPoolExecutor(THREADS), []     # of every segment: whole() of its pieces
        self.table = np.zeros((len(lengths), 16), np.uint32)
        self.table[:, 2] = xy
        self.table[:, 3] = lengths
        self.lib, self.dev = _driver(tt), c.c_void_p()
        _check(self.lib.tt_device_open(path.encode(), c.byref(self.dev), 0), 'open expert PCIe device')

    def room(self, index, offset, size):
        """Where a chunk goes."""
        if index == len(self.data):
            self._segment(int(self.table[index, 3]))
        return np.frombuffer(self.data[index], np.uint8, size, self.shift[index][0]+offset)

    def _segment(self, length):
        flags, pieces = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, ()
        if not self.data:
            self.start = time.monotonic()
            if self.table[:, 3].sum(dtype=np.uint64) >= MANY:
                forget(MACHINE.weights)
        if length >= HUGE:
            # Pin exactly [shift, shift+size): 2 MiB aligned in VA, a whole
            # number of PMDs. The unaligned head and spare tail stay untouched.
            size = -(-length//HUGE)*HUGE
            buf = mmap.mmap(-1, size+HUGE, flags=flags)
            shift = -c.addressof(c.c_char.from_buffer(buf)) % HUGE
            try:
                buf.madvise(mmap.MADV_HUGEPAGE, shift, size)
            except (AttributeError, OSError):
                pass  # no THP support: identical bytes on 4 KiB pages
            base = c.addressof(c.c_char.from_buffer(buf))+shift
            pieces = [range(at, min(at+PIECE, base+size), HUGE) for at in range(base, base+size, PIECE)]
        else:
            size = (length+mmap.PAGESIZE-1)//mmap.PAGESIZE*mmap.PAGESIZE
            buf, shift = mmap.mmap(-1, size, flags=flags), 0
        self.data.append(buf)
        self.shift.append((shift, size))
        self.pieces.append([self.threads.submit(whole, piece, 2) for piece in pieces])

    def add(self, index, offset, data):
        length, end = int(self.table[index, 3]), offset+data.nbytes
        there = self.room(index, offset, data.nbytes).ctypes.data == data.ctypes.data
        buf, (shift, size) = self.data[index], self.shift[index]
        if not there:
            buf[shift+offset:shift+end] = memoryview(data).cast('B')
        if end != length:
            return
        if shift+size > len(buf):
            raise RuntimeError('invalid expert segment backing')
        # From the pin on a page stays where it is, and small ones would be in the way of the segments behind this one: a last attempt.
        whole([at for piece in self.pieces[index] for at in piece.result()], 8)
        # Fault in and finish writing every page BEFORE obtaining a read-only
        # pin. Never pin an unpopulated COW mapping of the shared zero page.
        page_end = -(-length//mmap.PAGESIZE)*mmap.PAGESIZE
        if size > page_end:
            buf[shift+page_end:shift+size] = bytes(size-page_end)
        ptr = c.addressof(c.c_char.from_buffer(buf))+shift
        self.table[index, :2] = self._pinned(self.dev, ptr, size, length, index)
        self.pins.append((ptr, size))
        if len(self.pins) == len(self.table):
            self.report()

    def also(self, card):
        """Another card reads the same memory. Returns its table: what is pinned has other addresses for each card."""
        if len(self.pins) != len(self.table):
            raise RuntimeError('not all segments are there yet')
        chip, = card.get_device_ids()
        dev, table = c.c_void_p(), self.table.copy()
        _check(self.lib.tt_device_open(device_file(self.tt, chip).encode(), c.byref(dev), 0), 'open another PCIe device for the experts')
        self.others.append((dev, []))
        for i, (ptr, size) in enumerate(self.pins):
            table[i, :2] = self._pinned(dev, ptr, size, int(table[i, 3]), i)
            self.others[-1][1].append((ptr, size))
        return table

    def _pinned(self, dev, ptr, size, length, index):
        """The address of a segment for a card, as two words."""
        dma, read_only = c.c_uint64(), 1 << 3           # TT_DMA_FLAG_READ_ONLY, KMD >= 2.9 with IOMMU
        _check(self.lib.tt_pin_pages(dev, ptr, size, read_only, c.byref(dma), None), f'pin expert segment {index}')
        if not dma.value or dma.value % 64 or dma.value+length > 1 << 64:
            raise RuntimeError('invalid expert DMA span')
        return dma.value & 0xffffffff, dma.value >> 32

    def report(self):
        """Diagnostic only: THP coverage of the pinned payload (from smaps)."""
        try:
            spans = [(p, p+n) for p, n in self.pins]
            total = sum(n for _, n in self.pins) >> 10
            huge = 0
            with open('/proc/self/smaps') as f:
                lo = hi = None
                for line in f:
                    head = line.split(None, 1)[0]
                    if '-' in head and not head.endswith(':'):
                        lo, hi = (int(x, 16) for x in head.split('-'))
                    elif head == 'AnonHugePages:' and any(lo < b and a < hi for a, b in spans):
                        huge += int(line.split()[1])
            mode = Path('/sys/kernel/mm/transparent_hugepage/enabled').read_text().strip()
            aligned = sum(p % HUGE == 0 and n % HUGE == 0 for p, n in self.pins)
            print(f'weight_dma segments={len(self.pins)} aligned={aligned} pinned_kib={total} '
                  f'anon_huge_kib={huge} thp={mode!r} seconds={time.monotonic()-self.start:.1f}', file=sys.stderr, flush=True)
        except Exception as exc:  # never fail a preload on a diagnostic
            print(f'weight_dma report unavailable: {exc!r}', file=sys.stderr, flush=True)

    def close(self):
        try:
            for dev, pins in [*self.others, (self.dev, self.pins)]:
                while pins:
                    _check(self.lib.tt_unpin_pages(dev, *pins.pop()), 'unpin expert segment')
        finally:
            # Closing the handle also reclaims any outstanding registration on
            # a partial failure. Never release its host storage first.
            for dev in [*(dev for dev, _ in self.others), self.dev]:
                _check(self.lib.tt_device_close(dev), 'close expert PCIe device')
            self.others.clear()
            self.threads.shutdown(cancel_futures=True)
            while self.data:
                try:
                    self.data.pop().close()
                except BufferError:             # after a failure a thread may still fill a room(). The segment goes with it
                    pass
