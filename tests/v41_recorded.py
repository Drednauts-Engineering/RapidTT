"""Programs of the chunks on one card, against recorded results: the SHA-256 of what they wrote when that was compared with the steps."""
from contextlib import contextmanager
import gc
import hashlib
import os
from types import SimpleNamespace as NS
import unittest

import numpy as np


def digest(arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def bf16(x):
    """FP32 to BF16, to the nearest, half to even: as words of 16 bits."""
    a = np.ascontiguousarray(x, 'f').view('I')
    return ((a+0x7fff+((a >> 16) & 1)) >> 16).astype('H')


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN') == '1', 'on one card')
class Recorded(unittest.TestCase):
    WANT = {}                       # {name of a case: the beginning of the SHA-256}
    unwritten = 0x7fc00bad          # a NaN that no program writes

    def setUp(self):
        import ttnn as tt
        from rapidtt.v41.graph import Storage
        self.tt = tt
        self.card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=64 << 20)
        self.addCleanup(tt.close_mesh_device, self.card)
        self.addCleanup(gc.collect)
        self.storage = Storage(NS(tt=tt, cards=[self.card]), 0, 1)
        self.storage.context = 1 << 20

    @contextmanager
    def graph(self, rows, layer=0):
        from rapidtt.v41.graph import Graph
        g = Graph(self.storage, 0, rows, [])
        g.panel_views, g.layer = True, layer
        try:
            yield g
        finally:
            g.close()
            gc.collect()

    def fill(self, tensor, words):
        from rapidtt.v41.weight_stream import host_u32
        self.tt.copy_host_to_device_tensor(host_u32(self.tt, np.ascontiguousarray(words).view('I')), tensor)

    def read(self, tensor):
        return tensor.cpu().to_numpy().view('I').copy()

    def check(self, name, g, ops, outs, *, before=lambda: None, read=None, replays=1):
        """Run the programs, compare what they write, and do the same with a trace of them, replays times. outs: what they write. before: fills
        what they change. read: the part that counts, if it is not all of outs."""
        read = read or (lambda: [self.read(t) for t in outs])
        room = max(sum(c.total_size for c in desc.cbs) for _, _, desc in ops)
        self.assertLessEqual(room, 1_007_616, f'{name}: circular buffers')

        def fresh():
            for t in outs:
                self.fill(t, np.full(tuple(t.shape), self.unwritten, 'I'))
            before()
        fresh()
        for run, io, desc in ops:
            run(io, desc)
        self.tt.synchronize_device(self.card)
        first = read()
        self.assertFalse(any((x == self.unwritten).all() for x in first), f'{name}: not written')
        if name in self.WANT:
            self.assertEqual(digest(first)[:len(self.WANT[name])], self.WANT[name], name)
        trace = g.record(ops)
        try:
            fresh()
            for n in range(replays):
                self.tt.execute_trace(self.card, trace, blocking=n % 256 == 255)
            self.tt.synchronize_device(self.card)
            for a, b in zip(first, read(), strict=True):
                np.testing.assert_array_equal(b, a, f'{name}: recorded')
        finally:
            self.tt.release_trace(self.card, trace)
        return first
