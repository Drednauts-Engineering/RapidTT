"""Two-rank, lockstep transport over a private bidirectional byte stream. A rank without another one has Alone."""
import hashlib
import os
import struct
import sys
import numpy as np

from .spec import ACTIVE, MODEL
from .timing import mark, start

HEADER = struct.Struct('<4sBBIII')
HELLO, EXPERTS, OUTPUT, STATE, IDS, COVERAGE = range(6)
HIDDEN, STREAMS = MODEL.hidden, MODEL.hc.streams
MISMATCH = 'mismatched model, prompts or generation settings'
HEARD = b'\x06'


class Link:
    programs = ()                   # that an engine on nn/ has to record for it
    words = 1 << 17                 # of a frame that is one full transfer

    def __init__(self, rank, source, dest, reduce=False, half=False):
        self.rank, self.source, self.dest = rank, source, dest
        self.step = 0
        self.sent = self.received = 0
        self.reduce = reduce
        self.dtype = np.dtype('<f2' if half else '<f4')
        self.row_bytes = self.dtype.itemsize*HIDDEN

    @classmethod
    def stdio(cls, rank, *wire):
        # Native runtimes may write diagnostics to stdout. Keep the wire private.
        sys.stdout.flush()
        dest = os.fdopen(os.dup(1), 'wb')
        os.dup2(2, 1)
        return cls(rank, sys.stdin.buffer, dest, *wire)

    def send(self, kind, layer, count, *buffers):
        payload = b''.join(buffers)
        frame = HEADER.pack(b'RTE1', kind, layer, self.step, count, len(payload))
        self.dest.write(frame+payload)
        self.dest.flush()
        self.sent += HEADER.size + len(payload)

    def read(self, n):
        data = self.source.read(n)
        if len(data) != n:
            raise EOFError(f"peer closed at step {self.step}, read {len(data)}/{n}")
        self.received += n
        return data

    def recv(self, kind, layer, count, size, minimum=None):
        header = HEADER.unpack(self.read(HEADER.size))
        low = size if minimum is None else minimum
        if header[:-1] != (b'RTE1', kind, layer, self.step, count) or not low <= header[-1] <= size:
            raise ValueError(f"out-of-sequence frame {header}, expecting {kind,layer,self.step,count,size}")
        return self.read(header[-1])

    def unbuffered(self):
        """From now on nothing is read ahead: somebody else reads from the same stream, too."""
        self.source = os.fdopen(os.dup(self.source.fileno()), 'rb', buffering=0)

    def pass_on(self, data):
        """Bytes for the stream from which the other rank reads its requests. No frame may be on its way."""
        self.dest.write(data)
        self.dest.flush()

    def heard(self):
        """Wait until the other rank has said, with pass_on(HEARD), that it has the request."""
        if (said := self.source.read(1)) != HEARD:
            raise EOFError('the other rank is gone') if not said else ValueError(f'{said} in the place of an answer to a request')

    def agree(self, layer, digest, what):
        """Both ranks call this with the same 32 bytes, or it raises what is wrong."""
        self.send(HELLO, layer, 1, digest)
        if bytes(self.recv(HELLO, layer, 1, len(digest))) != digest:
            raise RuntimeError(what)

    def both(self, layer, count, words):
        """What the ranks have to say, `count` words each: that of rank 0, that of rank 1."""
        if self.rank:
            self.send(IDS, layer, count, words)
        other = bytes(self.recv(IDS, layer, count, len(words)))
        if not self.rank:
            self.send(IDS, layer, count, words)
        return (other, words) if self.rank else (words, other)

    def asked(self, prompts, count, ced, chunk=1, lookahead=0, hint=()):
        """What both ranks must have been asked for, in 32 bytes."""
        digest = hashlib.sha256(' '.join(ACTIVE.values()).encode())     # model, precision and machine
        digest.update(struct.pack('<I?I?B', count, ced, chunk, self.reduce, self.dtype.itemsize))
        digest.update(struct.pack('<II', lookahead, len(hint)))
        digest.update(np.asarray(hint, '<i4').tobytes())
        digest.update(np.asarray(prompts, '<i4').tobytes())
        return digest.digest()

    def hello(self, prompts, *settings):
        batch, mine = len(prompts), self.asked(prompts, *settings)
        self.send(HELLO, self.rank, batch, mine)
        if self.recv(HELLO, 1-self.rank, batch, len(mine)) != mine:
            raise ValueError(MISMATCH)

    def request(self, layer, x, ids, coeff, timing=None, submitted=0):
        """Let the peer run its experts. Their outputs in the order of the routes, or the sum of each row (reduce)."""
        t = mark(timing, 'worker_lag', submitted)
        # Only send rows with work, once per row even for multiple experts.
        owned = ids % 2 == self.rank
        rows = ~owned.all(axis=1)
        replies = np.count_nonzero(rows) if self.reduce else ids.size-np.count_nonzero(owned)
        with np.errstate(over='raise', invalid='raise'):
            inputs = np.ascontiguousarray(x[rows], self.dtype)
        self.send(EXPERTS, layer, len(x), rows, inputs,
                  np.ascontiguousarray(ids, '<u2'), np.ascontiguousarray(coeff, '<f4'))
        mark(timing, 'send', t)
        data = self.recv(OUTPUT, layer, len(x), replies*self.row_bytes)
        mark(timing, 'rpc', t)
        return np.frombuffer(data, self.dtype).reshape(-1, HIDDEN).astype('f', copy=False)

    def serve(self, experts, layer, batch, record=None):
        """Run the experts of this rank in a layer that the peer owns."""
        data = self.recv(EXPERTS, layer, batch, batch*(37+self.row_bytes), batch*37)
        timing = None
        if record is not None:
            timing = dict(layer=layer)
            record['peers'].append(timing)
        t = start(timing)
        rows = np.frombuffer(data, 'u1', batch)
        nrows = np.count_nonzero(rows)
        end = batch + nrows*self.row_bytes
        if end + batch*36 != len(data):
            raise ValueError("invalid activation count")
        ids = np.frombuffer(data, '<u2', batch*6, end).reshape(batch, 6)
        coeff = np.frombuffer(data, '<f4', batch*6, end+batch*12).reshape(batch, 6)
        owned = ids%2 == self.rank
        if (np.any(ids >= 384) or np.any(ids[:, 1:] <= ids[:, :-1])
                or not np.array_equal(rows, owned.any(axis=1))
                or not np.isfinite(coeff).all()):
            raise ValueError("invalid router payload")
        rows = rows.view('?')
        x = np.zeros((batch, HIDDEN), np.float32)
        x[rows] = np.frombuffer(data, self.dtype, nrows*HIDDEN, batch).reshape(-1, HIDDEN)
        result = experts.run(layer, x, ids, coeff, self.rank)
        if self.reduce and len(result):
            # Complete the reduction in FP32 before converting for transport.
            lengths = owned[rows].sum(axis=1)
            starts = np.cumsum(lengths)-lengths
            result = np.add.reduceat(result, starts, axis=0)
        with np.errstate(over='raise', invalid='raise'):
            payload = result.astype(self.dtype, copy=False).tobytes()
        mark(timing, 'service', t)
        self.send(OUTPUT, layer, batch, payload)

    def send_state(self, h, pre):
        self.send(STATE, 20, len(h), np.ascontiguousarray(h, '<f4'), np.ascontiguousarray(pre, '<f4'))

    def recv_state(self, batch):
        buf = self.recv(STATE, 20, batch, batch*(STREAMS*HIDDEN+STREAMS)*4)
        data = np.frombuffer(buf, '<f4').copy()
        return data[:-batch*STREAMS].reshape(batch, STREAMS, HIDDEN), data[-batch*STREAMS:].reshape(batch, STREAMS)


class Alone(Link):
    """The link of the only rank: nobody hears what it says, and nobody disagrees."""
    def __init__(self, source=None):
        super().__init__(0, source, None)

    @classmethod
    def stdio(cls):
        os.dup2(2, 1)               # nobody reads what the runtime writes to stdout
        return cls(sys.stdin.buffer)

    def send(self, kind, layer, count, *buffers):
        pass

    def recv(self, *frame):
        raise RuntimeError(f'the only rank waits for a frame {frame}')

    def pass_on(self, data):
        pass

    def heard(self):
        pass

    def agree(self, layer, digest, what):
        pass

    def both(self, layer, count, words):
        return words,

    def hello(self, prompts, *settings):
        pass
