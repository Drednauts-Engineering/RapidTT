"""Requests reach the ranks only through the FIFO of rank 1, which forwards each one to rank 0 on the link stream.

The frontend once wrote every request into the inputs of both ranks. Those also carry the frames of the other rank: a
rank that had its copy could answer before the copy of the other was complete, and the frame landed in front of it or
inside it. Now each stream has one writer (serve_engine.Driver.next_request).
"""
from concurrent.futures import ThreadPoolExecutor
import io
import os
import socket
import tempfile
import threading
import time
import types
import unittest

from rapidtt.batch_backend import BatchPairBackend
from rapidtt.link import Link
from rapidtt.pair_transport import PairBackend
from rapidtt.serve_engine import Driver
from rapidtt.worker_proto import (MAX_RECORD, ChannelClosed, ControlSource, ProtocolError, encode_request, request_record)
from tests.srv_harness import LiveServer, toy_ranks, wait_until


class Recorder:
    """Stands in for one of the frontend's socket ends into a rank's input: records every write, passes it on."""

    def __init__(self, sock):
        self.sock, self.writes = sock, []

    def sendall(self, data):
        self.writes.append(bytes(data))
        return self.sock.sendall(data)

    def __getattr__(self, name):
        return getattr(self.sock, name)


class SlowRecords:
    """Rank 1's FIFO writer that stalls in the middle of every request record (a slow SSH hop or a preempted
    frontend thread)."""

    def __init__(self, inner, stall):
        self.inner, self.stall = inner, stall

    def write(self, data):
        if data.startswith(b'req ') and len(data) > 8:
            half = len(data) // 2
            self.inner.write(data[:half])
            self.inner.flush()
            time.sleep(self.stall)
            return self.inner.write(data[half:])
        return self.inner.write(data)

    def __getattr__(self, name):
        return getattr(self.inner, name)


def pings(t, n):
    """n back-to-back idle probes straight through the transport; returns (answered, t.dead)."""
    got = []
    prev = t.on_event

    def on_event(rank, ev):
        if ev.get('ev') == 'pong':
            got.append(ev['id'])
        if prev is not None:
            prev(rank, ev)
    t.on_event = on_event
    try:
        for i in range(n):
            if not t.wait_barrier(30):
                return i, t.dead
            t.send(encode_request({'op': 'ping', 'id': f'p{i}'}))
            if not wait_until(lambda: len(got) > i, 30):
                return i, t.dead
        return n, t.dead
    finally:
        t.on_event = prev


class Channel(unittest.TestCase):
    def test_frontend_never_writes_into_the_rank_streams_while_serving(self):
        t = toy_ranks(delay=0.002)
        srv = LiveServer(PairBackend(t))
        recorders = [Recorder(s) for s in t.feeds]
        t.feeds[:] = recorders
        try:
            for i in range(4):
                st, _, b = srv.request('POST', '/v1/completions', {'prompt': [5, 6, 7 + i], 'max_tokens': 12,
                                                                   'temperature': 0})
                self.assertEqual(st, 200, b)
            self.assertEqual(pings(t, 20), (20, None))
            self.assertEqual([r.writes for r in recorders], [[], []])          # requests went through the FIFO
        finally:
            srv.close()
        self.assertEqual([p.returncode for p in t.procs], [0, 0])
        from rapidtt.serve_teardown import RELEASE
        self.assertEqual([r.writes for r in recorders], [[RELEASE], [RELEASE]])  # only after both ranks closed

    def test_ping_storm_keeps_the_ranks_in_sync(self):
        # 3,000 back-to-back pings killed rank 0 after 418-1,492 pings with the old channel (both write orders).
        t = toy_ranks(delay=0.002)
        t.start()
        try:
            self.assertTrue(t.wait_barrier(120))
            t.open_control()
            self.assertEqual(pings(t, 2000), (2000, None))
        finally:
            self.assertEqual(t.close(timeout=120), [0, 0])

    def test_batch_ranks_take_pings_and_requests_from_the_fifo(self):
        t = toy_ranks('--batch', '2', delay=0.002)
        srv = LiveServer(BatchPairBackend(t, max_batch=2), max_batch=2)
        try:
            self.assertEqual(pings(t, 300), (300, None))
            for i in range(3):
                st, _, b = srv.request('POST', '/v1/completions', {'prompt': [9, 8, 7 + i], 'max_tokens': 10,
                                                                   'temperature': 0})
                self.assertEqual(st, 200, b)
        finally:
            srv.close()
        self.assertEqual([p.returncode for p in t.procs], [0, 0])

    def test_stalled_record_write_keeps_the_ranks_in_sync(self):
        t = toy_ranks(delay=0.002)
        srv = LiveServer(PairBackend(t))
        try:
            t.open_control()
            t.control = SlowRecords(t.control, 0.3)
            outs = [srv.request('POST', '/v1/completions', {'prompt': [3, 4, 5 + i], 'max_tokens': 8,
                                                            'temperature': 0}) for i in range(3)]
            self.assertEqual([o[0] for o in outs], [200, 200, 200], outs)
            self.assertIsNone(t.dead)
        finally:
            srv.close()
        self.assertEqual([p.returncode for p in t.procs], [0, 0])


class Records(unittest.TestCase):
    """Rank 1's FIFO protocol: ``req`` records and ``stop`` lines, in any split."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='rtt-fifo-')
        self.path = os.path.join(self.tmp, 'c.fifo')
        self.src = ControlSource(self.path)
        self.addCleanup(self.src.close)
        self.w = os.open(self.path, os.O_WRONLY)
        self.addCleanup(os.close, self.w)

    def test_records_and_stop_lines_in_any_split(self):
        a = encode_request({'op': 'generate', 'id': 'a', 'max_tokens': 3}, list(range(5000)))
        b = encode_request({'op': 'ping', 'id': 'b'})
        data = request_record(a) + b'stop zz\n' + request_record(b) + b'stop yy\n'
        for i in range(0, len(data), 997):
            os.write(self.w, data[i:i + 997])
            self.src._drain()
        self.assertEqual([h['id'] for h, *_ in self.src.requests], ['a', 'b'])
        self.assertEqual(self.src.requests[0][1], list(range(5000)))
        self.assertTrue(self.src.should_stop('zz') and self.src.should_stop('yy'))

    def test_a_long_record_needs_few_ticks(self):
        """The FIFO holds 64 KiB, so six megabytes of pixels would need 96 ticks of a busy rank if it only took what is there."""
        record = request_record(bytes(6 << 20))[:-1]            # its last byte never comes
        writer = threading.Thread(target=os.write, args=(self.w, record))
        writer.start()
        ticks = 0
        while self.src.missing != 1:
            self.src._drain()
            ticks += 1
            time.sleep(0.002)
        writer.join()
        self.assertLess(ticks, 48)
        begin = time.monotonic()
        self.src._drain()                                       # and what does not come holds up nobody
        self.assertLess(time.monotonic()-begin, 0.5)
        self.assertFalse(self.src.should_stop('x') or self.src.requests)

    def test_next_request_blocks_until_a_whole_record(self):
        rec = request_record(encode_request({'op': 'ping', 'id': 'late'}))

        def later():
            os.write(self.w, rec[:7])
            time.sleep(0.2)
            os.write(self.w, rec[7:])
        threading.Thread(target=later).start()
        t0 = time.monotonic()
        header, ids, pixels = self.src.next_request()
        self.assertEqual((header['id'], ids, pixels), ('late', [], {}))
        self.assertGreater(time.monotonic() - t0, 0.15)

    def test_watched_stream_eof_and_stray_bytes(self):
        a, b = socket.socketpair()
        with a, b:
            reader = a.makefile('rb', buffering=0)
            b.shutdown(socket.SHUT_WR)
            with self.assertRaises(ChannelClosed):               # frontend or peer gone while idle
                self.src.next_request(watch=reader)
        a, b = socket.socketpair()
        with a, b:
            b.sendall(b'RTE1')
            with self.assertRaises(ProtocolError):               # a peer frame while idle: lockstep is broken
                self.src.next_request(watch=a.makefile('rb', buffering=0))

    def test_bad_records_are_refused(self):
        for bad in (b'req x\n', b'req 0\n', b'req %d\n' % (MAX_RECORD+1)):
            src = ControlSource(None)
            src.pending = bad
            with self.assertRaises(ProtocolError):
                src._parse()
        src = ControlSource(None)
        src.pending = request_record(b'\n')
        with self.assertRaises(ProtocolError):
            src._parse()


class Cards(Link):
    """Frames over the cards of two hosts: TT-Metal gives up when those of one have waited for the others for a while."""

    def __init__(self, rank, stream, both):
        super().__init__(rank, stream, stream)
        self.both = both

    def agree(self, layer, digest, what):
        self.both.wait(0.3)


class StandsStill(unittest.TestCase):
    def test_no_rank_begins_alone(self):
        """The machine between the ranks takes a second for a request, longer than the cards of rank 1 wait for those of rank 0."""
        fifo = os.path.join(tempfile.mkdtemp(prefix='rtt-still-'), 'c.fifo')
        control, both, ends = ControlSource(fifo), threading.Barrier(2), [socket.socketpair() for _ in range(2)]
        self.addCleanup(control.close)
        for pair in ends:
            for end in pair:
                self.addCleanup(end.close)

        def machine(source, dest, takes):
            while data := source.recv(1 << 16):
                time.sleep(takes)
                dest.sendall(data)

        def rank(n):
            link = Cards(n, ends[n][0].makefile('rwb', buffering=0), both)
            driver = Driver(types.SimpleNamespace(draft_block=0), link, control=control if n else ControlSource(None))
            got = driver.next_request()
            driver.agree(*got[:2], '')
            return got
        for way in (ends[1][1], ends[0][1], 1), (ends[0][1], ends[1][1], 0):
            threading.Thread(target=machine, args=way, daemon=True).start()
        with ThreadPoolExecutor(2) as pool, open(fifo, 'wb', buffering=0) as frontend:
            ranks = [pool.submit(rank, n) for n in range(2)]
            frontend.write(request_record(encode_request({'op': 'generate', 'id': 'a'}, [5, 6])))
            zero, one = (r.result(30) for r in ranks)
        self.assertEqual(zero, one)
        self.assertEqual((zero[0]['id'], zero[1], 'answer' in zero[0]), ('a', [5, 6], False))


class ForwardRule(unittest.TestCase):
    """Only rank 1 of a real rank pair (requests on the link stream) with a FIFO forwards; in-process drivers with
    their own request streams and single-process link stand-ins read their requests as before."""

    def driver(self, rank, link, **kw):
        model = types.SimpleNamespace(draft_block=0)
        return Driver(model, link, **kw)

    def test_rule(self):
        tmp = tempfile.mkdtemp(prefix='rtt-fwd-')
        fifo = os.path.join(tmp, 'c.fifo')
        a, b = socket.socketpair()
        with a, b:
            stream = a.makefile('rwb', buffering=0)
            control = ControlSource(fifo)
            try:
                self.assertTrue(self.driver(1, Link(1, stream, stream), control=control).forward)
                self.assertFalse(self.driver(0, Link(0, stream, stream), control=ControlSource(None)).forward)
                self.assertFalse(self.driver(1, Link(1, stream, stream), control=ControlSource(None)).forward)
                self.assertFalse(self.driver(1, Link(1, stream, stream), control=control,
                                             requests=io.BytesIO()).forward)
                loop = types.SimpleNamespace(rank=1, source=io.BytesIO(), send=None, recv=None)
                self.assertFalse(self.driver(1, loop, control=control).forward)
            finally:
                control.close()


if __name__ == '__main__':
    unittest.main()
