"""Exercise both directions of the framed protocol without Metal hardware."""
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

from rapidtt.link import COVERAGE, HEADER, HELLO, IDS
from rapidtt.v41.fabric import Fabric, MAX_PAGES, PAGE, chunks


class Simulated(Fabric):
    def __init__(self, rank, queue):
        super().__init__(rank,None,None)
        self.queue = queue
        self.tt = SimpleNamespace(copy_host_to_device_tensor=lambda src,dst: np.copyto(dst,src), synchronize_device=lambda device: None,
                                  record_event=lambda device: self.reads, event_synchronize=lambda event: setattr(self,'there',event))
        self.there = 0          # so many reads are over: this rank has waited for them
        self.device = None
        self.posts = []
        self.reads = 0

    def buffer(self, sender, pages):
        if sender == self.rank:
            return np.empty((pages,PAGE//4), np.uint32)

        def cpu(blocking):
            self.reads += 1
            data, read = self.queue.popleft(), self.reads
            if blocking or data.shape != (pages,PAGE//4):
                raise AssertionError('this thread sleeps, or mismatched transfer lengths')

            def to_numpy():
                if read > self.there:
                    raise AssertionError('nobody has waited for this page')
                return data
            return SimpleNamespace(to_numpy=to_numpy)
        return SimpleNamespace(cpu=cpu)

    def transfer(self, sender, pages, buf):
        if sender == self.rank:
            self.queue.append(buf)
        else:
            self.posts.append(pages)


class FabricTests(unittest.TestCase):
    def test_a_message_that_is_held(self):
        """It goes when its sender says so, or ahead of the next one in either direction, with the step in which it was made."""
        a, b, ids = self.a, self.b, np.arange(3, dtype='<i4').tobytes()
        got = lambda layer, step: (setattr(b, 'step', step), bytes(b.recv(IDS, layer, 3, 12)))[1]                 # noqa: E731
        a.step = 4
        a.hold(IDS, 40, 3, ids)
        a.step = 5
        self.assertFalse(self.q)
        a.release()
        a.release()
        self.assertEqual((len(self.q), a.step), (1, 5))
        self.assertEqual(got(40, 4), ids)
        a.hold(IDS, 40, 3, ids)
        a.step = 6
        a.send(IDS, 55, 3, ids[::-1])
        self.assertEqual([got(40, 5), got(55, 6)], [ids, ids[::-1]])
        a.hold(IDS, 40, 3, ids)
        a.step = 7
        a.hold(IDS, 41, 3, ids)
        self.assertEqual(len(self.q), 1)
        a.queue = deque([np.zeros((1, PAGE//4), np.uint32)])            # what a gets
        with patch.object(a, 'transfer', lambda *_: self.assertIsNone(a.held)), self.assertRaises(ValueError):
            a.recv(IDS, 55, 3, 12)

    def test_packet_bounds(self):
        for kind,nbytes in ((IDS,4),(COVERAGE,48)):
            for batch in (1,16,1024,1 << 20):
                parts = list(chunks(kind,batch))
                self.assertTrue(all(0<n<=MAX_PAGES for n in parts))
                self.assertTrue(0 <= sum(parts)*PAGE-batch*nbytes-HEADER.size < PAGE)
        for kind,batch in ((IDS,0),(IDS,1 << 30),(3,1)):
            with self.assertRaises(ValueError):
                list(chunks(kind,batch))

    def setUp(self):
        self.q = deque()
        self.a = Simulated(0,self.q)
        self.b = Simulated(1,self.q)
        p = patch('rapidtt.v41.fabric.host_u32', lambda tt,data: data)
        p.start()
        self.addCleanup(p.stop)

    def test_frames(self):
        for kind,n,amount in [(HELLO,2,32),(IDS,300000,1200000),(COVERAGE,40,1920),(IDS,16,64)]:
            data = np.arange(amount,dtype=np.uint8).tobytes()
            self.a.send(kind,22,n,data[:7],data[7:])
            self.assertEqual(self.b.recv(kind,22,n,amount),data)
            self.assertFalse(self.q)
        self.assertEqual(self.a.sent,self.b.received)
        self.assertEqual(self.b.posts, [1, 128, 128, 37, 1, 1])
        self.a.send(IDS,40,1,b'1234')
        self.b.step += 1
        with self.assertRaises(ValueError):
            self.b.recv(IDS,40,1,4)
        for kind,amount in ((IDS,3),(IDS,8),(HELLO,31)):
            with self.assertRaises(ValueError):
                self.a.send(kind,40,1,bytes(amount))
            with self.assertRaises(ValueError):
                self.b.recv(kind,40,1,amount)
        self.assertFalse(self.q)

    def test_delayed_host_copy_and_bounded_reuse(self):
        copies, addresses = [], set()

        def enqueue(src,dst):
            copies.append((src,dst))
            addresses.add(src.ctypes.data)

        def drain(device):
            for src,dst in copies:
                np.copyto(dst,src)
            copies.clear()

        self.a.tt.copy_host_to_device_tensor = enqueue
        self.a.tt.synchronize_device = drain
        for i in range(20):
            self.a.send(IDS,40,1,i.to_bytes(4,'little'))
        drain(None)
        self.assertLess(len(addresses),20)
        for i in range(20):
            self.assertEqual(self.b.recv(IDS,40,1,4),i.to_bytes(4,'little'))
