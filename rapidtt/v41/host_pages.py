"""Immutable local PCIe payloads. Only the owning card receives the DMA table."""
import os
from collections import deque
from math import gcd
from operator import index
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..spec import MACHINE


MAX_SEGMENTS = 128
SHM = Path('/dev/shm')


def segments(sizes, limit=1 << 30):
    """Price unsplittable chunks using the same segment boundaries as preload."""
    lengths, divisors, pending = [], [], deque()
    for size in sizes:
        size = index(size)
        if not 0 < size <= limit or size % 64:
            raise ValueError('invalid weight chunk size')
        if not lengths or lengths[-1]+size > limit:
            lengths.append(0)
            divisors.append(0)
        divisors[-1] = gcd(divisors[-1], size)
        pending.append((len(lengths)-1, lengths[-1], size))
        lengths[-1] += size
    return lengths, divisors, pending


def unname():
    """Take away the names of the shared memory of this process, which is mapped by now. TT-Metal needs them only for a second process that opens the same.
    So the host gets the memory back however this one ends. With its name it would stay behind a killed one: 23 GB of experts, or 64."""
    for path in SHM.glob(f'tt_h2d_{os.getpid()}_*'):
        path.unlink(missing_ok=True)


class WeightPages:
    """One preload, many traces on a single card. Keep alive until all are released.

    Reserve in add order, using byte sizes. A chunk never spans segments. finish()
    publishes one DRAM row per segment, *not* per chunk. Call close() before the
    device is closed, including on any failure in the caller's packing loop.
    """
    def __init__(self, tt, device, *, private=False):
        self.tt, self.device = tt, device
        self._private, self._dma = private, None
        self._sockets = []
        self._lengths = []
        self._pages = []
        self._pending, self._rooms = deque(), iter(())
        self._commands = ()
        self._touched = 0
        self._closed = False
        self.meta = None

    def reserve(self, sizes, *, segment_bytes=512 << 20):
        """Allocate just the payload, even for a short final or interior segment."""
        if self._closed or self._sockets or self._dma is not None:
            raise RuntimeError('weight pages can only be reserved once')
        limit = index(segment_bytes)
        if not 0 < limit <= 1 << 30 or limit % 64:
            raise ValueError('invalid weight segment limit')
        lengths, divisors, pending = segments(sizes, limit)
        if len(lengths) > MAX_SEGMENTS:
            raise ValueError('too many weight segments')
        if not lengths:
            raise ValueError('no weight chunks')

        # DEVICE_PULL uses POSIX shm, whose free quota can be far below free
        # RAM. Detect this before TT-Metal faults in the pages (SIGBUS). A second process
        # of the engine on this host asks at the same time, and wants as much.
        fs = os.statvfs('/dev/shm')
        free = fs.f_bavail*fs.f_frsize//MACHINE.processes
        if free < 2 << 20:
            raise MemoryError('no room for weight control socket in /dev/shm')
        if self._private or sum(lengths)+(len(lengths) << 20) > free:
            from ..weight_dma import DMASegments
            # Discover this card's actual NoC 0 PCIe route once, without
            # guessing virtual coordinates or consuming a payload socket.
            probe = WeightPages(self.tt, self.device)
            try:
                probe.reserve([4096])
                probe.add(np.zeros(1024, np.uint32))
                xy = int(probe.finish().cpu().to_numpy()[0, 2])
            finally:
                probe.close()
            self._dma = DMASegments(self.tt, self.device, lengths, xy)
            self._lengths, self._pending, self._rooms = lengths, pending, iter(tuple(pending))
            return

        # Maximize the bulk copy per FIFO page independently for each socket.
        # A fixed 16-bit, 64-aligned divisor avoids padding or realigning writes.
        self._pages = [next(p for p in range(min(d, 65536-64), 0, -64) if d % p == 0)
                       for d in divisors]
        tt = self.tt
        core = tt.MeshCoreCoord(tt.MeshCoordinate(0, 0), tt.CoreCoord(0, 0))
        try:
            for length, page in zip(lengths, self._pages, strict=True):
                self._sockets.append(tt.H2DSocket(self.device, core, tt.BufferType.L1,
                                                  length, tt.H2DMode.DEVICE_PULL))
                unname()
                self._sockets[-1].set_page_size(page)
            self._lengths, self._pending, self._rooms = lengths, pending, iter(tuple(pending))
            # Reserve teardown resources before a single page has been sent.
            self._commands = self._control_ops()
            tt.synchronize_device(self.device)
        except BaseException:
            self.close()
            raise

    def room(self):
        """Bytes for the next chunk, in the order of reserve(). Any thread may fill them before add() gets them."""
        segment, offset, size = next(self._rooms)
        return np.empty(size, np.uint8) if self._dma is None else self._dma.room(segment, offset, size)

    def add(self, data):
        """Copy one contiguous chunk, if it is not in its room(), and return (segment, byte offset)."""
        if not self._lengths or self.meta is not None:
            raise RuntimeError('weight pages are not open for preload')
        try:
            if not self._pending:
                raise ValueError('more weight chunks than reserved')
            segment, offset, size = self._pending.popleft()
            if (not isinstance(data, np.ndarray) or not data.flags.c_contiguous or
                    data.dtype.hasobject or data.nbytes != size):
                raise ValueError(f'expected a contiguous {size}-byte weight chunk')
            if self._dma is not None:
                self._dma.add(segment, offset, data)
                return segment, offset
            tt = self.tt
            page = self._pages[segment]
            spec = tt.TensorSpec(tt.Shape([size//page, page]), tt.uint8, tt.ROW_MAJOR_LAYOUT)
            host = tt.host_tensor_from_bytes(data.reshape(-1).view(np.uint8), spec)
            # A failed call could have published data. The receiver's bytes_sent
            # is authoritative, even when a segment was only partly filled.
            self._touched = segment + 1
            self._sockets[segment].write_tensor(host)
            return segment, offset
        except BaseException:
            self.close()
            raise

    def _control_ops(self):
        from .graph import Graph, Storage

        n = len(self._sockets)
        configs = np.zeros((n, 16), np.uint32)
        configs[:, 0] = [s.get_config_buffer_address() for s in self._sockets]
        configs[:, 1] = self._lengths
        configs[:, 2] = self._pages
        dev = SimpleNamespace(tt=self.tt, cards=[self.device])
        # Setup and final credit return share a kernel outside all traces.
        g = Graph(Storage(dev, 0, 1), 0, 1, [])
        try:
            meta, status = g.empty(n, 16), g.empty(1, 16)
            tensors = [g.const(configs), status, meta]
            for release in (False, True):
                g.op('v41_host_pages', tensors, [n, release], work=1, scratch=128)
                program = g.ops[-1][2]
                kernel, = program.kernels
                kernel.config = self.tt.DataMovementConfigDescriptor(
                    self.tt.DataMovementProcessor.RISCV_0, self.tt.NOC.NOC_0)
                program.kernels = [kernel]
            return tuple(g.ops)
        finally:
            g.order.clear()
            g.close()

    def finish(self):
        """Return the immutable [segments,16] uint32 DRAM lookup for this card."""
        if self.meta is not None:
            return self.meta
        if not self._lengths:
            raise RuntimeError('weight pages not reserved')
        try:
            if self._pending:
                raise ValueError('missing reserved weight chunks')
            if self._dma is not None:
                from .weight_stream import host_u32
                if len(self._dma.pins) != len(self._lengths):
                    raise RuntimeError('incomplete expert DMA table')
                self.meta = self.tt.to_device(host_u32(self.tt, self._dma.table), self.device)
                self.tt.synchronize_device(self.device)
                return self.meta
            fn, tensors, desc = self._commands[0]
            fn(tensors, desc)
            # Fence publication, reading only the count, never the DMA table.
            done = int(tensors[1].cpu().to_numpy()[0, 0])
            if done != len(self._sockets):
                raise RuntimeError(f'weight socket {done} not fully published')
            self.meta = tensors[2]
            return self.meta
        except BaseException:
            self.close()
            raise

    def stats(self):
        """Requested payload only; excludes driver and control overhead."""
        return dict(segments=len(self._lengths), payload_bytes=sum(self._lengths))

    def close(self):
        if self._closed:
            return
        if self._touched or self.meta is not None:
            # Until readers drain, retain the mappings and allow a close retry.
            self.tt.synchronize_device(self.device)
        self._closed = True
        try:
            if self._dma is not None:
                self._dma.close()
                self._dma = None
            if self._touched:
                fn, tensors, desc = self._commands[1]
                fn(tensors, desc)
                self.tt.synchronize_device(self.device)
                for i in range(self._touched):
                    self._sockets[i].barrier(timeout_ms=1000)
        finally:
            self.meta = None
            self._commands = ()
            self._sockets.clear()
            self._pending.clear()
            self._lengths.clear()
            self._pages.clear()
