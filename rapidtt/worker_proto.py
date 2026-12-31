"""Wire formats between the HTTP frontend and the two engine ranks (standard library + numpy only).

A request is one JSON header line, then ``n`` little-endian int32 prompt IDs. The header carries the SHA-256 of
the payload; both ranks parse identical bytes, so every decision derived from it (validation, prefix reuse,
chunking) is the same on both ranks and is cross-checked over the link.

A request with images (images.py) has two more fields, and pixels behind its prompt:

    images: [[base, rows, columns, bytes], ...]   the images of the prompt with their grids. The pixels, [height,
                                                  width, 3] of images.pixel_type(), follow the prompt in this order;
                                                  bytes is 0 for an image that the ranks have already
    drop: [base, ...]                             images to forget before these are added

A request can bring other texts from which its reply may copy (lookup.Copies): the files that a tool has shown with a number ahead of every line, without the numbers.

    others: [tokens, ...]                         how many each of them has. They follow the prompt, ahead of the pixels. read_request() puts the tokens themselves there, as
                                                  lists, and encode_request() takes them so. All of them together: at most OTHERS

The frontend alone keeps count of what the ranks hold (engine_service.ImageStore). So a rank follows both fields of every
request that it reads, also if it then refuses or stops the request.

Frontend -> rank 1: each request is a ``req <n>`` record in rank 1's FIFO, written only at the READY barrier (both ranks
printed ``RAPIDTT_READY``); rank 1 forwards the request to rank 0 on the stream rank 0 reads (``Driver.next_request``). So
that stream has one writer: it also carries the link frames of the other rank, and one of these could otherwise land in
front of a request or inside it. In-process drivers with a separate request stream per rank read it directly.

Rank 1 -> rank 0, over the engine link (``Link``/``Fabric``), once per verified block and once per prefill
segment: a 16-word IDS frame on layer ``DECISION`` = [magic, flags, keep, n, out0..out7, counter, 0, 0, 0].

Ranks -> frontend: stderr lines ``RAPIDTT_EV {json}`` (whoever starts the ranks relays stderr), and the
original ``RAPIDTT_READY`` marker.

Frontend -> rank 1 (any time): ``stop <request id>`` lines into the same FIFO, which rank 1 polls without blocking
at every block / prefill-segment boundary.
"""
from __future__ import annotations

import collections
import errno
import hashlib
import io
import json
import os
import re
import select
import stat
import time

import numpy as np

from .images import FIRST, LIMIT, VISION, Grid, pixel_type, pixels as pixels_of
from .spec import MODEL

VOCAB, CONTEXT = MODEL.vocab, MODEL.context
READY = 'RAPIDTT_READY'
EVENT = 'RAPIDTT_EV '
AGREE = 50          # HELLO layer: request agreement digest
DECISION = 51       # IDS layer: per-block / per-segment decision
SHUTDOWN = 52       # HELLO layer: shutdown agreement (serve_teardown step 1)
PING = 53           # HELLO layer: idle engine probe
TOY_BARRIER = 54    # HELLO layer: toy-engine stand-in for the Metal barrier before the mesh close
MAGIC = 0x52545356  # 'RTSV'
FLAG_STOP = 1
MAX_HEADER = 1 << 16
IMAGE_STORE_BYTES = 512 << 20   # the rows of embeddings (BF16) of all images that a rank holds
IMAGE_STORE_TOKENS = IMAGE_STORE_BYTES // (2*MODEL.hidden)
OTHERS = 1 << 16    # tokens of the texts from which a reply may copy: 23 ms for the index of a rank
MAX_RECORD = MAX_HEADER + 4*(CONTEXT + OTHERS) + IMAGE_STORE_BYTES      # the pixels of an image are fewer bytes than its rows
MAX_OUT = 8
RECORD_WAIT = 0.01  # seconds that a busy rank 1 waits in a tick for the rest of a record
REQ = b'req '       # rank 1's FIFO: b'req <n>' line + n bytes of one encode_request message
_ID = re.compile(r'[A-Za-z0-9_.:-]{1,96}')


class ProtocolError(ValueError):
    pass


class ChannelClosed(EOFError):
    """EOF on the request channel: the frontend or its SSH session is gone (not a shutdown request)."""


def check_id(rid):
    if not isinstance(rid, str) or not _ID.fullmatch(rid):
        raise ProtocolError('request id must match [A-Za-z0-9_.:-]{1,96}')
    return rid


def encode_request(header: dict, prompt=(), pixels={}) -> bytes:
    """Header JSON line + int32 prompt + header['others'] + the pixels {base: [height, width, 3]} that header['images'] announces."""
    ids, others = np.asarray(list(prompt), dtype='<i4').tobytes(), header.get('others', ())
    payload = b''.join([ids, *(np.asarray(t, '<i4').tobytes() for t in others),
                        *(pixels[base].tobytes() for base, _, _, size in header.get('images', ()) if size)])
    head = dict(header, n=len(ids) // 4, sha=hashlib.sha256(payload).hexdigest(), **({'others': [len(t) for t in others]} if others else {}))
    line = json.dumps(head, separators=(',', ':'), sort_keys=True).encode()
    if b'\n' in line or len(line) >= MAX_HEADER:
        raise ProtocolError('request header too large')
    return line + b'\n' + payload


def request_record(data: bytes) -> bytes:
    """One ``encode_request`` message as a record for rank 1's FIFO."""
    return REQ + b'%d\n' % len(data) + data


def _read_exact(src, n):
    out = src.read(n)
    if len(out) < n:                # an unbuffered stream gives what is there
        out = bytearray(out)
        while len(out) < n:
            part = src.read(min(n - len(out), 1 << 20))
            if not part:
                raise EOFError(f'request payload truncated at {len(out)}/{n} bytes')
            out += part
    return out


def _grids(entries):
    """{base: Grid} of the field images."""
    grids = {}
    for entry in entries:
        if type(entry) is not list or [type(v) for v in entry] != [int]*4:
            raise ProtocolError(f'invalid image {entry}')
        base, rows, columns, size = entry
        grid = Grid(rows, columns)
        height, width = grid.size
        if not (FIRST <= base < LIMIT and rows > 0 < columns and grid.tokens <= VISION.tokens
                and size in (0, height*width*3*pixel_type().itemsize)):
            raise ProtocolError(f'invalid image {entry}')
        grids[base] = grid
    return grids


def read_request(src, *, eof_ok=True):
    """Read one request from a binary stream without reading past it. Returns (header, ids, pixels), pixels as for
    ``encode_request``, or None for an empty line (the frontend's shutdown, as in run.session) and, with ``eof_ok``,
    at EOF; otherwise EOF raises ``ChannelClosed`` (the frontend is gone: the worker must not wait for or talk to the
    peer).

    The header line is read one byte at a time: the stream may be the engine's unbuffered Fabric control
    channel, which must never be read ahead (run.session follows the same rule)."""
    if isinstance(src, io.BytesIO):
        raw = src.readline(MAX_HEADER)
        if not raw:
            if not eof_ok:
                raise ChannelClosed('request channel closed (EOF)')
            return None
        if not raw.endswith(b'\n'):
            if len(raw) >= MAX_HEADER:
                raise ProtocolError('request header too large')
            if raw.strip():
                raise EOFError('truncated request header')
            return None
        if not raw.strip():
            return None
        line = raw[:-1]
    else:
        line = bytearray()
        while True:
            b = src.read(1)
            if not b:
                if line.strip():
                    raise EOFError('truncated request header')
                if not eof_ok:
                    raise ChannelClosed('request channel closed (EOF)')
                return None
            if b == b'\n':
                if not line.strip():
                    return None
                break
            line.extend(b)
            if len(line) >= MAX_HEADER:
                raise ProtocolError('request header too large')
    header = json.loads(line)
    if not isinstance(header, dict):
        raise ProtocolError('request header must be an object')
    n = header.get('n', 0)
    if type(n) is not int or not 0 <= n <= CONTEXT:
        raise ProtocolError('invalid prompt length')
    entries, sizes = header.get('images', []), header.get('others', [])
    grids = _grids(entries)
    if type(sizes) is not list or any(type(k) is not int or k < 1 for k in sizes) or sum(sizes) > OTHERS:
        raise ProtocolError('invalid texts to copy from')
    payload = _read_exact(src, 4 * (n + sum(sizes)) + sum(size for *_, size in entries))
    if hashlib.sha256(payload).hexdigest() != header.get('sha'):
        raise ProtocolError('request payload digest mismatch')
    ids = np.frombuffer(payload, '<i4', n)
    other = ids[(ids < 0) | (ids >= VOCAB)]
    for base, grid in grids.items():
        other = other[(other < base) | (other >= base + grid.tokens)]
    if len(other):
        raise ProtocolError('prompt token outside the vocabulary and the images')
    others = np.frombuffer(payload, '<i4', sum(sizes), 4 * n)
    if ((others < 0) | (others >= VOCAB)).any():
        raise ProtocolError('token outside the vocabulary in a text to copy from')
    if sizes:
        header['others'] = [t.tolist() for t in np.split(others, np.cumsum(sizes)[:-1])]
    pixels, at = {}, 4 * (n + len(others))
    for base, _, _, size in entries:
        if size:
            pixels[base] = pixels_of(payload, grids[base], at)
            at += size
    return header, ids.tolist(), pixels


def shutdown_digest(served: int, counter: int, resident_digest: str) -> bytes:
    """32-byte digest both ranks exchange before tearing down: same request count, decision counter, KV state."""
    return hashlib.sha256(f'shutdown:{served}:{counter}:{resident_digest}'.encode()).digest()


def agreement(header: dict, prompt, resident_digest: str, plan) -> bytes:
    """32-byte digest both ranks must agree on before touching the engine for a request."""
    others = header.get('others', ())
    h = hashlib.sha256(json.dumps(dict(header, others=[len(t) for t in others]), sort_keys=True, separators=(',', ':')).encode())
    for tokens in prompt, *others:
        h.update(np.asarray(tokens, '<i4').tobytes())
    h.update(resident_digest.encode())
    h.update(json.dumps(list(plan)).encode())
    return h.digest()


def pack_decision(stop: bool, keep: int = 0, outs=(), counter: int = 0) -> bytes:
    outs = list(outs)
    if len(outs) > MAX_OUT or not 0 <= keep <= MAX_OUT:
        raise ProtocolError('decision exceeds one block')
    w = np.zeros(16, '<i4')
    w[0], w[1], w[2], w[3] = MAGIC, FLAG_STOP if stop else 0, keep, len(outs)
    w[4:4 + len(outs)] = outs
    w[12] = counter & 0x7fffffff
    return w.tobytes()


def unpack_decision(data, counter: int):
    w = np.frombuffer(bytes(data), '<i4')
    if len(w) != 16 or int(w[0]) != MAGIC or int(w[12]) != counter & 0x7fffffff:
        raise ProtocolError('out-of-sequence decision frame')
    n, keep = int(w[3]), int(w[2])
    if not 0 <= n <= MAX_OUT or not 0 <= keep <= MAX_OUT:
        raise ProtocolError('invalid decision frame')
    outs = [int(t) for t in w[4:4 + n]]
    if any(not 0 <= t < VOCAB for t in outs):
        raise ProtocolError('decision token outside the vocabulary')
    return bool(int(w[1]) & FLAG_STOP), keep, outs


def event_line(kind: str, **fields) -> str:
    return EVENT + json.dumps(dict(ev=kind, **fields), separators=(',', ':'), ensure_ascii=False)


def parse_event(line: str):
    if not line.startswith(EVENT):
        return None
    try:
        data = json.loads(line[len(EVENT):])
    except ValueError:
        return None
    return data if isinstance(data, dict) and isinstance(data.get('ev'), str) else None


class ControlSource:
    """Rank 1's view of its FIFO: ``stop <id>`` lines, polled without blocking, and ``req <n>`` request records
    queued in ``requests`` and taken by ``next_request`` at the READY barrier."""

    def __init__(self, path=None):
        self.path = path
        self.fd = None
        self.keep = None
        self.pending = bytearray()
        self.missing = 0        # bytes that the record at the front of pending still lacks
        self.stopped: dict[str, None] = {}
        self.requests = collections.deque()
        if path:
            try:
                os.mkfifo(path, 0o600)
            except FileExistsError:
                if not stat.S_ISFIFO(os.stat(path).st_mode):
                    raise ProtocolError(f'{path} exists and is not a FIFO')
            # A non-blocking reader may open a FIFO before any writer exists.
            self.fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)

    def _drain(self):
        """Take what has come. The FIFO holds 64 KiB, and an image has megabytes: while a record is on its way, wait up to
        RECORD_WAIT for the rest, as long as it keeps coming. Else a busy rank would need a hundred ticks for one image."""
        self._take()
        end = time.monotonic() + RECORD_WAIT
        while self.missing and (left := end - time.monotonic()) > 0 and select.select([self.fd], [], [], min(left, 0.002))[0]:
            self._take()

    def _take(self):
        if self.fd is None:
            return
        while True:
            try:
                data = os.read(self.fd, 1 << 20)
            except BlockingIOError:
                break
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    break
                raise
            if not data:
                break             # no writer attached (or it went away); nothing pending
            self.pending += data
        self._parse()

    def _parse(self):
        self.missing = 0
        while self.pending:
            nl = self.pending.find(b'\n')
            if nl < 0:
                return
            line = self.pending[:nl]
            if line.startswith(REQ):
                try:
                    n = int(line[len(REQ):])
                except ValueError:
                    raise ProtocolError('invalid request record') from None
                if not 0 < n <= MAX_RECORD:
                    raise ProtocolError('invalid request record size')
                self.missing = max(0, nl + 1 + n - len(self.pending))
                if self.missing:
                    return
                body = bytes(memoryview(self.pending)[nl + 1:nl + 1 + n])       # BytesIO does not copy it again
                self.pending = self.pending[nl + 1 + n:]
                req = read_request(io.BytesIO(body))
                if req is None:
                    raise ProtocolError('empty request record')
                self.requests.append(req)
                continue
            self.pending = self.pending[nl + 1:]
            parts = line.decode('ascii', 'replace').split()
            if len(parts) == 2 and parts[0] == 'stop' and _ID.fullmatch(parts[1]):
                self.stopped[parts[1]] = None
                while len(self.stopped) > 4096:
                    self.stopped.pop(next(iter(self.stopped)))

    def next_request(self, watch=None):
        """Block until a request record arrived; returns (header, ids, pixels). ``watch``: a stream that stays silent while
        the ranks are idle (rank 1's link input): EOF there raises ``ChannelClosed`` (frontend or peer gone, as EOF on
        the old request channel), any data ``ProtocolError``. Signals interrupt the wait (``Teardown`` while idle)."""
        if self.fd is None:
            raise ProtocolError('no request FIFO')
        if self.keep is None:
            # Our own writer end: without one the FIFO reads EOF whenever no frontend writer is attached, so the
            # select below would never block.
            self.keep = os.open(self.path, os.O_WRONLY | os.O_NONBLOCK)
        watched = watch.fileno() if watch is not None else None
        fds = [self.fd] if watched is None else [self.fd, watched]
        while True:
            self._drain()
            if self.requests:
                return self.requests.popleft()
            ready, _, _ = select.select(fds, [], [])
            if watched is not None and watched in ready:
                if not os.read(watched, 1):
                    raise ChannelClosed('request channel closed (EOF on the link input while idle: frontend or peer gone)')
                raise ProtocolError('unexpected bytes from the peer while idle')

    def add(self, rid):
        """Local stop (tests and in-process control)."""
        self.stopped[rid] = None

    def should_stop(self, rid) -> bool:
        self._take()
        return rid in self.stopped

    def forget(self, rid):
        self.stopped.pop(rid, None)

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        if self.keep is not None:
            os.close(self.keep)
            self.keep = None
