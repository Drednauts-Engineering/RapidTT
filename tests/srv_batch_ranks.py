"""Two in-process engine ranks for offline continuous-batching tests: real ``Link`` over a socketpair, real
``BatchDriver`` (rank 1 decides, rank 0 follows), real ``Executor.reserve`` / ``retire`` slot handling on the
multi-slot ``ToyMultiExecutor``, and rank 1's control FIFO (a real named pipe) for requests and stops. With
``pool_tokens`` the toy has pages and the chunked prefill, and what ``kv_copies`` copies on cards is copied here."""
import os
import select
import socket
import tempfile
import threading
import time

from rapidtt.batch_driver import BatchControl, BatchDriver
from rapidtt.host_pool import HostKVPool
from rapidtt.link import Link
from rapidtt.v41.toy_slots import ToyMultiExecutor, ToyPrefill
from rapidtt.worker_proto import encode_request

from tests.srv_ranks import Sink


class ToyCopies:
    """The copies of a slot: in host memory for a later request (as kv_copies.DeviceKVTransfer), at a page boundary for the
    radix tree (BoundaryStager), and from slot to slot (copy_boundary_on_device)."""
    def __init__(self, model):
        self.model = model

    def rings(self, slot):
        state = self.model._state(slot)
        return [*state.window.values(), state.draft, *(a for s in state.sources.values() for a in (s.ring, s.carry))]

    def paged(self, pages):
        """The rows of these pages in every plane that is kept in pages."""
        for planes in self.model.pages.values():
            for plane in planes:
                yield plane.reshape(self.model.paged_kv.total_pages, -1), pages

    def pack_boundary(self, slot, n):
        data = [ring.copy() for ring in self.rings(slot)]
        return None, data, sum(a.nbytes for a in data)

    def unpack_boundary(self, slot, n, chunks, data):
        for ring, saved in zip(self.rings(slot), data, strict=True):
            ring[:] = saved

    def pack_paged(self, slot, n, pages):
        chunks, data, size = self.pack_boundary(slot, n)
        data += [plane[rows] for plane, rows in self.paged(pages)]
        return chunks, data, sum(a.nbytes for a in data), False

    def unpack_paged(self, chunks, data, slot, pages):
        rings = len(self.rings(slot))
        self.unpack_boundary(slot, None, chunks, data[:rings])
        for (plane, rows), saved in zip(self.paged(pages), data[rings:], strict=True):
            plane[rows[:len(saved)]] = saved

    def close(self):
        pass


def copy_boundary(model, source, target, n):
    """For kv_copies.copy_boundary_on_device."""
    copies = ToyCopies(model)
    copies.unpack_boundary(target, n, *copies.pack_boundary(source, n)[:2])


class Rank:
    def __init__(self, rank, sock, toy, max_batch, fifo, offload):
        self.model = ToyMultiExecutor.create(Link(rank, sock.makefile('rb'), sock.makefile('wb')), **toy)
        self.link = self.model.link
        r, w = os.pipe()
        self.writer = os.fdopen(w, 'wb', buffering=0)
        self.requests = os.fdopen(r, 'rb', buffering=0)
        self.sink = Sink()
        self.control = BatchControl(fifo if rank == 1 else None)
        self.prefill, more = None, {}
        if self.model.paged_kv is not None:
            self.prefill, copies = ToyPrefill(self.model), ToyCopies(self.model)
            more = dict(chunked_prefill=self.prefill, kv_offload=HostKVPool(offload, min_tokens=64, backend=copies) if offload else None)
        self.driver = BatchDriver(self.model, self.link, max_batch=max_batch, requests=self.requests,
                                  control=self.control, out=self.sink, **more)
        if more:
            self.driver.radix_stager = copies
        self.error = None
        self.thread = threading.Thread(target=self._run, name=f'brank{rank}', daemon=True)

    def _run(self):
        try:
            self.driver.serve_forever()
        except BaseException as exc:      # noqa: BLE001
            self.error = exc


class BatchRanks:
    """offload: bytes of host memory for the KV of idle and suspended requests. The rest is for the toy."""
    def __init__(self, max_batch=8, offload=0, **toy):
        self.tmp = tempfile.mkdtemp(prefix='rapidtt-batch-')
        self.fifo = os.path.join(self.tmp, 'control.fifo')
        os.mkfifo(self.fifo, 0o600)
        a, b = socket.socketpair()
        self.socks = (a, b)
        self.r = [Rank(0, a, toy, max_batch, None, offload), Rank(1, b, toy, max_batch, self.fifo, offload)]
        self.control = os.open(self.fifo, os.O_WRONLY)
        self.lock, self.barrier = threading.Lock(), threading.Lock()
        self.ops, self.again, self.over = 0, 0, False   # what went to the barrier, and how much of it _go_on() has sent
        for r in self.r:
            r.thread.start()
        self.going = threading.Thread(target=self._go_on, name='go on', daemon=True)
        self.going.start()

    # ---- frontend side ------------------------------------------------------------------------------------
    def _go_on(self):
        """In production rank 1 waits for its FIFO when nobody runs (Driver.next_request). Here both ranks wait for their pipes then, and they do as soon as a
        batch has been without a request for 50 ms. So what comes into the FIFO later begins another batch. Without that everybody would wait for ever: the
        ranks for a line, and the writer of a long prompt for somebody who reads it (a pipe holds 64 KiB, and 8 if the user has many of them)."""
        while not self.over:
            with self.barrier:
                if self.at_barrier(self.ops+1-self.again) and self.r[1].control.news():
                    self.again += 1
                    self._to_both(encode_request({'op': 'batch'}))
            time.sleep(0.001)

    def at_barrier(self, count):
        """Both ranks printed READY at least ``count`` times, but for the batches of _go_on()."""
        return all(r.sink.ready >= count+self.again for r in self.r)

    def wait_barrier(self, count, timeout=90):
        end = time.monotonic() + timeout
        while not self.at_barrier(count):
            self.check()
            if time.monotonic() > end:
                raise TimeoutError(f'ranks not at READY #{count}')
            time.sleep(0.002)

    def barrier_send(self, header, prompt=(), pixels={}):
        with self.barrier:
            self._to_both(encode_request(header, prompt, pixels))

    def _to_both(self, data):
        self.ops += 1
        writers = [threading.Thread(target=self._write, args=(r.writer.fileno(), data)) for r in self.r]
        for w in writers:           # a pipe holds 64 KiB, and the ranks read theirs together
            w.start()
        for w in writers:
            w.join()

    def fifo_send(self, header, prompt, pixels={}):
        data = encode_request(header, prompt, pixels)
        with self.lock:
            self._write(self.control, b'req %d\n' % len(data) + data)

    def _write(self, fd, data):
        """A rank that has failed reads no more. Whoever writes must not wait for it then: a pipe of a busy user holds only 8 KB."""
        data = memoryview(data)
        while data:
            if select.select([], [fd], [], .5)[1]:
                data = data[os.write(fd, data[:4096]):]         # as much as there is room for: this does not wait
            else:
                self.check()

    def stop(self, rid):
        with self.lock:
            os.write(self.control, f'stop {rid}\n'.encode())

    def check(self):
        for r in self.r:
            if r.error is not None:
                raise RuntimeError(f'rank {r.link.rank} failed: {r.error!r}') from r.error

    def events(self, rid=None, rank=1):
        evs = self.r[rank].sink.snapshot()
        return [e for e in evs if rid is None or e.get('id') == rid]

    def done(self, rid):
        return next((e for e in self.events(rid) if e['ev'] in ('done', 'error')), None)

    def wait_done(self, rids, timeout=180):
        end = time.monotonic() + timeout
        while True:
            self.check()
            got = {rid: self.done(rid) for rid in rids}
            if all(got.values()):
                return got
            if time.monotonic() > end:
                raise TimeoutError(f'not done: {[r for r, v in got.items() if not v]}')
            time.sleep(0.002)

    def tokens(self, rid):
        return [t for e in self.events(rid) if e['ev'] == 'tok' for t in e['ids']]

    def logprobs(self, rid):
        return [lp for e in self.events(rid) if e['ev'] == 'tok' for lp in (e.get('lp') or [])]

    def shutdown(self, count):
        self.wait_barrier(count)
        self.over = True
        self.going.join()
        for r in self.r:
            r.writer.write(b'\n')
        for r in self.r:
            r.thread.join(timeout=30)
        os.close(self.control)
        for r in self.r:
            r.control.close()
        self.check()
