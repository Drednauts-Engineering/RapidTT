"""Every card gets its part of the dense matrices, once, before the experts take the rest of the room.

A host has the files of its own layers, and sends the other one what the cards there need: pages of matrices, the sinks of
the attention and FP32 rows of the index. A single host has all files. Q_b, O_a and O_b are the converted pages of
dense_pages (BFP4, 4,608 B), the head and the n-gram projections BFP8 (8,704 B). Both ranks know every width from the
precision profile before a page crosses.
"""
from contextlib import contextmanager, nullcontext
from hashlib import sha256
import sys

import numpy as np

from . import bfp, dense_pages, attention_pages, parallel, index_quarters
from ..link import HELLO, IDS
from ..spec import LAYOUT, MODEL

HEADS = MODEL.attention.heads
INDEX_ROWS, Q_RANK = MODEL.index.heads*MODEL.index.dim, MODEL.attention.q_rank


def _owner(name):
    """The rank whose files hold a weight."""
    return LAYOUT.head_rank if name == 'output.weight' else LAYOUT.layer_rank(int(name.split('.')[1]))


def _exchange(link, sender, label, words, make):
    """Ship aligned uint32 words through the existing bounded c0 Fabric frames.

    A host rendezvous after packing avoids a device receive during disk IO.
    One direction at a time; the tiny HELLO also covers a failed producer.
    """
    out = link.rank == sender
    digest = bytes(32)
    try:
        if out:
            buf = np.ascontiguousarray(make()).view('I')
            if buf.size != words:
                raise ValueError(f'wrong TP4 send size: {label}')
            digest = sha256(buf).digest()
    finally:
        link.tt.distributed_context_barrier()
        if out:
            link.send(HELLO,45,1,digest)
            if not any(digest):
                link.tt.synchronize_device(link.device)
        else:
            digest = bytes(link.recv(HELLO,45,1,32))
            if not any(digest):
                raise ValueError(f'peer failed to pack {label}')
    if out:
        link.send(IDS,45,words,buf)
    else:
        buf = np.require(np.frombuffer(link.recv(IDS,45,words,words*4),'I'), requirements='A')     # TT-NN borrows it; a frame can end anywhere
        if sha256(buf).digest() != digest:
            raise ValueError(f'TP4 payload mismatch: {label}')
    return buf


def distribute(dev, link):
    """Give both hosts their slices of the dense weights, and with the chunked prefill also its images of them."""
    if not dev.chunked:
        return _scatter(dev, link)
    from .chunk_weights import bootstrap, into_ram
    with _fenced(link) if LAYOUT.ranks > 1 else nullcontext():
        images = bootstrap(dev, link)
        _scatter(dev, link)
    into_ram(dev, images)                   # it makes buffers: no trace of the link may be left


def _scatter(dev, link):
    """Pack once on the source host. Each host keeps only the slices of its own cards."""
    store = dev.store
    rank, alone = link.rank, LAYOUT.ranks == 1
    staged = dense_pages.Store(rank, store)
    dev.tp_segments = {}
    dev.tp_index = {}
    for owner in range(LAYOUT.ranks):
        sinks = [] if alone else [f'blk.{l}.attn_sinks.weight' for l in LAYOUT.layers(owner)]
        if sinks:
            values = _exchange(link,owner,'sinks',len(sinks)*HEADS,
                               lambda: np.stack([dev.weight(n) for n in sinks]))
            for name, row in zip(sinks,values.view('f').reshape(-1,HEADS),strict=True):
                dev.constants[name] = row.copy()
        layer = None
        for name in sorted(store.tensors):
            if name.endswith('.indexer.attn_q_b.weight') and _owner(name) == owner:
                if alone:
                    continue
                # The cards of the other host compute a part of the queries (index_quarters.py). Keep its rows on the
                # host until the first plan that needs them. Same FP32 words
                # that vector() packs, no conversion, private file or GEMM.
                split = index_quarters.query_split(owner)
                first, some = sum(parallel.of_rank(split,0))*(1-owner), sum(parallel.of_rank(split,1-owner))
                def index_rows():
                    rows = dev.weight(name)
                    if rows.dtype != np.float32 or rows.shape != (INDEX_ROWS,Q_RANK):
                        raise ValueError(f'bad indexer projection: {name}')
                    return rows[first:first+some]
                part = _exchange(link,owner,name,some*Q_RANK,index_rows)
                if owner != rank:
                    dev.tp_index[name] = part.view('f').reshape(-1,Q_RANK).copy()
                continue
            split = parallel.partition(name)
            if not split or _owner(name) != owner:
                continue
            tensor = store.tensors[name]
            n, k = tensor.shape
            role = name.split('.',2)[-1]
            bits = staged.bits(name)  # configs only: identical on both hosts
            step = k//256 | 1
            pitch = bfp.page_bytes(bits)//4
            cut = sum(parallel.of_rank(split,0))*step
            if sum(split)*32 != n:
                raise ValueError(f'bad TP4 weight split for {name}')

            def make():
                nonlocal layer
                # Stage host only: its SHA-256-checked page file, as resident's dense path.
                got, pages = staged.get(name,n,k)
                if pages is None:
                    # The profile keeps the official weights here: pages of BFP8 (Q_b has the scale of its norm in it).
                    if role not in attention_pages.ROLES:
                        raise ValueError(f'no TP4 fallback pages: {name}')
                    l = int(name.split('.')[1])
                    if layer is None or layer.layer != l:
                        layer = attention_pages.Layer(l,dev.weight(f'blk.{l}.attn_q_a_norm.weight'),store)
                    pages = bfp.compress(layer.pages(tensor),8)
                if got != bits or pages.shape != ((n//32)*step,pitch):
                    raise ValueError(f'TP4 pages differ from the agreed width: {name}')
                if alone:
                    dev.tp_segments[name] = pages
                    return
                halves = pages[:cut],pages[cut:]
                dev.tp_segments[name] = halves[rank].copy()
                return halves[1-rank]

            if alone:
                make()
                continue
            data = _exchange(link,owner,name,sum(parallel.of_rank(split,1-owner))*step*pitch,make)
            if rank != owner:
                dev.tp_segments[name] = data.reshape(-1,pitch).copy()
    if alone:
        return
    link.tt.synchronize_device(link.device)
    link.drained()
    # These traces refer to the bulk staging buffers. Retire both before
    # pricing the model; the session uses its ordinary small control frames.
    for tid in link.traces.values():
        link.tt.release_trace(link.device,tid)
    link.traces.clear()
    link.buffers.clear()
    link.free.clear()


@contextmanager
def _fenced(link):
    """On the first 512 KiB weight frame per direction, the preceding HELLO is
    asynchronous. Drain and rendezvous both CQs around that first large
    send/recv; only the next full frame may record a trace. No additional copy
    or changed SHA/IDs.
    """
    from .fabric import MAX_PAGES
    transfer = link.transfer
    tt = link.tt
    seen = set()

    def fence():
        tt.synchronize_device(link.device)
        tt.distributed_context_barrier()

    def launch(sender, pages, buf):
        if pages != MAX_PAGES or sender in seen:
            return transfer(sender, pages, buf)
        print(f'SUMS_TP rank={link.rank} sender={sender} drain', file=sys.stderr, flush=True)
        fence()
        op = tt.experimental.send_async if sender == link.rank else tt.experimental.recv_async
        op(buf, link.sockets[sender])
        link.pages += pages
        link.transfers += 1
        fence()
        seen.add(sender)
        print(f'SUMS_TP rank={link.rank} sender={sender} ready', file=sys.stderr, flush=True)
    link.transfer = launch              # for this object, until the weights are there
    try:
        yield
    finally:
        del link.transfer


def pin(dev, rank, tensor, widths):
    """The stripes of a matrix on the cards of a rank, in one piece on each. The parts of a card (parallel.pieces) have names of their own (parallel.entry)."""
    name = tensor.name
    n,k = tensor.shape
    split = parallel.of_rank(parallel.partition(name),rank)
    pages = dev.tp_segments.pop(name)
    # The width travels with the pitch: BFP4_B 4,608 B, BFP8_B 8,704 B (BF16 16,384 B).
    bits = {bfp.page_bytes(b): b for b in (4, 8, 16)}.get(pages.strides[0])
    if bits is None:
        raise ValueError(f'bad TP4 pitch: {name}')
    start, per = 0, k//256 | 1          # pages of a stripe
    for card, stripes in enumerate(split):
        if not stripes:
            continue
        own = parallel.slice_pages(pages,sum(split)*32,k,start,stripes)
        start += stripes
        ptr, first = dev.pin(card,own), 0
        dev.pin_bytes[card] += own.nbytes
        for piece, count in enumerate(parallel.pieces(name,stripes)):
            if first*per % 8:
                raise ValueError(f'a part of {name} does not begin in the first DRAM bank')
            at = ptr+first*per//8*bfp.page_bytes(bits)
            if (card,at) in widths:
                raise ValueError(f'duplicate TP4 address: {name}')
            widths[card,at] = bits
            # Keep the logical shape on c0; the private DSpark head repacks from
            # output.weight in the store. No target path may read the full n.
            dev.pinned[parallel.entry(name,card,piece)] = card,(count*32 if card or piece else n),k,at
            first += count
