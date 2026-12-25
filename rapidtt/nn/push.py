"""The sender of ahead.py. Let TT-Metal open and close the DRISCs, know the pipes to drain, and pack its requests, once.
A request for our list of allocations starts gathering a step. Every further one for that tensor runs the whole step again.

Beside that it brings what a core asks for in a letter to the senders (Mail): the first weights of the experts, as soon as a router has chosen them, and the columns of the
next router. The way of TT-NN's own kernel to push a matrix is left out: there is no room for both.
"""
from collections import namedtuple
import hashlib
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from .. import ports
from ..weight_dma import _check


ours = None
MOST, PIECES = 384, 512             # matrices of a step, and parts of its order
CHUNK, LETTER = 2*8704, 9*16        # bytes that a sender reads at a time, and of a letter to it
# Where the cores write what they want to have: the address in the L1 of all senders, and these. flag: a table in the L1 of all cores, 0 between the programs, which counts what
# has come: word 0 for experts, 1 for columns, 2 and 3 for the blocks of a product that go to the processors on NoC 0 and 1, 8 and 9 for those of another one, and 4 to 7 say which cores get
# their first experts. kind: which experts they are
Mail = namedtuple('Mail', 'address senders flag kind')


def install(lane):
    """Add the sender to the kernel with the right NoC channel. A kernel of the caller's, or another version of TT-Metal: ask as before."""
    global ours
    key, name = 'TT_METAL_KERNEL_PATH', 'tt_metal/impl/buffers/kernels/tensor_prefetcher.cpp'
    if key in os.environ:
        return os.environ[key] == ours
    lane()
    if key not in os.environ:
        return False
    path = Path(os.environ[key])/name
    text, kernel = path.read_text(), (Path(__file__).parents[1]/'kernels/nn_push.hpp').read_text()
    start, send = 'void kernel_main() {', 'for (uint32_t e = 0; e < req_num_entries; ++e) {'
    if text.count(start) != 1 or text.count(send) != 1:
        return False
    text = text.replace(start, f'{kernel}\n{start}\n    push::Step step;').replace(send,
        f'if (!step.take(config_page_addr, socket.read_ptr, entries, req_num_entries)) push::stop(18, 0);\n        if constexpr (false) {send}')
    there = path.parents[4].parent/f'rapidtt-{hashlib.sha256(text.encode()).hexdigest()[:16]}'
    if not (there/name).exists():
        (there/name).parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile('w', dir=there, delete=False) as f:
            f.write(text)
        os.replace(f.name, there/name)
    ours = os.environ[key] = str(there)
    return True


# Eight BFP8 tiles on each core, as one slab: a header, two rings, up to 128 virtual worker coordinates, the pieces, the allocations, and the facts for Experts.
# A step still costs one request. Only its first run reads the slab and checks TT-Metal's requests and pipe pages against it.
def manifest(cards, rings, requests, pieces, stamp, facts=()):
    bank = len(ports.BANKS)
    wide = max(r.cores for r in rings)
    data = np.zeros(8*1088//4, '<u4')
    data[:5] = 0x52415049, 0x44545432, stamp, len(pieces or ()), len(rings)
    if not 0 < wide <= 128 or wide > cards.grid.x*cards.grid.y:
        raise ValueError(f'no room for {wide} receivers on this grid')
    for i in range(wide):
        xy = cards.mesh.worker_core_from_logical_core(cards.tt.CoreCoord(i % cards.grid.x, i//cards.grid.x))
        data[32+i] = xy.x | xy.y << 16
    if pieces is not None:
        left = [sum(n for _, n in r.blocks)+r.more for r in rings]
        for i, n in pieces:
            if not 0 <= i < len(rings) or n <= 0 or n > left[i]:
                raise ValueError(f'cannot send {n} blocks of ring {i}, with {left} left')
            left[i] -= n
        if any(left) or [r for r, _ in requests] != list(rings):
            raise ValueError(f'expected all matrices together for each ring, {left} blocks left')
        data.view('<u2')[320:320+len(pieces)] = [i << 15 | n for i, n in pieces]
    at = 0
    for i, r in enumerate(rings):
        first, start, config = 16+8*i, r.space.buffer_address(), r.space.config_address()
        per = r.cores//bank
        blocks = [*r.blocks, *([(r.blocks[-1][0], r.more)] if r.more else [])]
        if r.cores % bank or not 0 < per <= 16 or not 0 < len(blocks) <= MOST-at:
            raise ValueError(f'ring {i} needs {r.cores} receivers and {len(blocks)} matrices after {at}')
        if not (0 < start < start+r.size <= 1536*1024 and 0 < config < 1536*1024 and not (start | r.size | config) & 15):
            raise ValueError(f'ring {i} outside L1: {start:#x} + {r.size}, config {config:#x}')
        data[first:first+6] = start, r.size, config, per, at, len(blocks)
        batch = [one for ring, some in requests if ring is r for one in some]
        for (m, count), (block, n) in zip(batch, blocks, strict=True):
            address, stride = m.buffer_address(), block*n
            size = m.buffer_num_pages()*m.buffer_aligned_page_size()
            if not (count == n > 0 and 0 < block <= r.size and not (block | address) & 15 and stride*r.cores == size
                    and 0 < address < address+per*stride <= 1 << 32):
                raise ValueError(f'ring {i}, matrix {at}: {count} blocks, expected {n} of {block} bytes for {r.cores} cores in {size} bytes at {address:#x}')
            data[416+4*at:420+4*at] = address, stride, n, block
            at += 1
    data[416+4*MOST:][:len(facts)] = facts
    return data


def facts(cards, cores, page, deep):
    """For the weights of experts (nn_push.hpp: Experts). cores: in the order of their numbers. A unit has `deep` pages of so many bytes in every bank."""
    if len(cores) != 110 or not 0 < deep*page <= CHUNK or page % 16:
        raise ValueError(f'the memory cannot bring units with {deep} pages of {page} bytes in a bank to {len(cores)} cores')
    where = [cards.mesh.worker_core_from_logical_core(cards.tt.CoreCoord(i % cards.grid.x, i//cards.grid.x)) for i in cores]
    return [page, deep, *(xy.y << 6 | xy.x for xy in where)]                        # NOC_XY_ENCODING on NoC 0


def ask(cards, letter, *tensors, later=0, after=0):
    """Launches a kernel on the last core that writes this letter (nn_push.hpp: Letter) to the senders: [its kind and what it may not overtake, pieces, where they go, where
    they are counted, and more in threes]. It goes together with a program that leaves this core alone. tensors: what they read, and where it goes. later: clocks until it does so.
    after: wait for the first block of a previous product at this flag address before reusing the letter box."""
    from .launch import Launch                          # it needs cards.py, and that this module
    p, mail, (kind, *_), more = Launch(cards), cards.ahead.mail, letter, letter[4:]
    more += [0]*(-len(more) % 3)
    words = [*letter[:4], *(w for i in range(0, len(more), 3) for w in (kind, *more[i:i+3]))]
    if 4*len(words) > LETTER:
        raise ValueError(f'a letter of {4*len(words)} bytes')
    p.buffer(31, p.all[-1:], 'uint32', 1, page=16*16 if after else -(-LETTER//64)*64)
    p.move('nn_letter', p.all[-1:], common=[mail.address, *mail.senders, *words, after], buffer=31, later=later)
    p.run(*tensors)


def signal(cards, rings, requests, pieces=None, facts=()):
    """Use the widest ring. A bank with just one receiver has one sender, too; the other sees no matrices for that ring."""
    if not cards.push or len(rings) > 2 or sum(len(batch) for _, batch in requests) > MOST:
        return None
    if pieces is not None and (len(pieces) > PIECES or any(n > 0x7fff for _, n in pieces)):
        return None
    ring = max(rings, key=lambda r: r.cores)
    ring.stamp = int.from_bytes(os.urandom(4), 'little') | 1
    data = manifest(cards, rings, requests, pieces, ring.stamp, facts)
    tiles = np.repeat(data.view('u1').reshape(8, 1, 1088), ring.cores, 1)
    marker = cards.tiles([tiles]*cards.per_host, (8*32, ring.cores*32), 'bfp8', (8, 1))
    return ring, [(marker, 1)]


ERRORS = ('ready', 'request page', 'number of rings', 'sender config', 'receiver count', 'ring allocation', 'credit addresses',
          'receiver coordinates', 'matrix count', 'GDDR allocation', 'block count or length', 'pieces', 'ring offset', 'DMA length',
          'credit count', 'unexpected request', 'NoC route', 'letter', 'request without a list')


def check(cards, ring):
    """Look directly in DRISC L1: a sender that found a bad request must not write to the NoC, even to report it. The offset in the stage
    is known to the kernel, not to TT-NN's caller. Locate it once by this run's stamp. No reads in the normal step. Returns where it is, and for each card the
    senders as the cores name them: x | y << 16."""
    start, end, senders = 104 << 10, 128 << 10, []
    data = np.empty((end-start)//4, '<u4')
    for chip, (device, _) in enumerate(cards.mail.open, cards.first):
        left = {xy for bank in ports.BANKS for xy in bank}
        need, deadline, at = min(16, ring.cores), time.monotonic()+3, None
        senders.append([])
        while need:
            for xy in sorted(left):
                addr, size = (start, data.nbytes) if at is None else (at, 12)
                _check(cards.mail.lib.tt_noc_read(device, *xy, (1 << 37)+addr, data.ctypes.data, size), f'read DRISC {xy} on card {chip}')
                if at is None:
                    if not len(found := np.flatnonzero(data[:-2] == ring.stamp)):
                        continue
                    i = int(found[0])
                    at = start+4*i
                else:
                    i = 0
                if data[i] != ring.stamp:
                    continue
                tag, value = map(int, data[i+1:i+3])
                error = tag & 0xffff
                if error == 0xffff:
                    continue
                if error:
                    what = ERRORS[error] if error < len(ERRORS) else f'error {error}'
                    raise RuntimeError(f'card {chip} DRISC {xy} stopped: invalid {what} ({value:#x})')
                senders[-1].append(tag >> 24 | (tag >> 16 & 255) << 16)
                left.remove(xy)
                need -= 1
                if not need:
                    break
            if need and time.monotonic() > deadline:
                raise RuntimeError(f'card {chip}: {need} weight senders did not confirm their allocations in DRISC L1')
    return at, senders
