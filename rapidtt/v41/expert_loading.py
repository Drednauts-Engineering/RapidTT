"""Loads the experts of a rank: where they live is decided once, and no host service runs beside the graph."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import os
import struct
import sys

import numpy as np

from . import expert_packets
from ..spec import HUB, LAYOUT, LEAF, MODEL, PRECISION
from .expert_homes import place
from .expert_packets import LUT, PAGES, PITCH, TI, matrix_bytes

DEPTH = MODEL.depth


def ahead(make, items):
    """make(item) of every item, in their order. Threads work ahead of whoever asks: they read files and convert, and touch no card.
    Close it before what they write to goes away."""
    threads, coming = os.cpu_count(), deque()
    with ThreadPoolExecutor(threads) as pool:
        try:
            for item in items:
                coming.append(pool.submit(make, item))
                if len(coming) == 2*threads:
                    yield coming.popleft().result()
            while coming:
                yield coming.popleft().result()
        finally:
            for rest in coming:
                rest.cancel()


def transient(slots, count=12):
    """Take homes from the largest layers. A step on one card never has two layers' experts under way at once, so all layers can use these
    for experts that are unlikely to come again. Neither a guessed expert nor a chunk may borrow them."""
    homes = []
    for _ in range(count):
        row = max(slots.values(), key=len, default=())
        if len(row) <= 1:
            break
        homes.append(row.pop()[1:])
    return tuple(homes)


def helper(offers):
    """Choose the same rank on both hosts. Prefer the card with more replaceable homes; it tends to have fewer misses."""
    possible = []
    for rank, (slots, _, free, _, other) in enumerate(offers):
        peer_slots, count, _, own, _ = offers[1-rank]
        if slots and peer_slots and 0 < count <= free and other.strip(b'\0') and other == own:
            possible.append((slots, free-count, -rank))
    return -max(possible)[2] if possible else None


def _share(dev, link, host, seeds, exchange):
    """Agree on a second copy of the packets of some experts of one host. The owner's list, not a guess at its GDDR budget."""
    from ..link import COVERAGE
    from .host_pages import MAX_SEGMENTS
    rank, size = link.rank, expert_packets.PACKED
    offer = struct.Struct('<HHI10s10s')
    slots = len(seeds) if len({l for l, _ in seeds}) == DEPTH else 0
    free = min(dev.host_budget//size, MAX_SEGMENTS*((1 << 30)//size))-len(host)
    count = expert_packets.extras(len(host))
    mask = np.zeros((DEPTH, MODEL.moe.experts), 'B')
    for k in sorted(host, key=lambda k: (-int(dev.prior[k]), k))[:count]:
        mask[k] = 1
    mask = np.packbits(mask, axis=1, bitorder='little')
    data = offer.pack(slots, count, max(0, free), dev.expert_set.edition(rank) or b'', dev.expert_set.edition(1-rank) or b'')
    peer = exchange(0, 3, *data)
    offers = (offer.unpack(data), offer.unpack_from(peer, 2))
    if rank:
        offers = offers[::-1]
    dev.helper = helper(offers)
    choice = 0 if dev.helper is None else 1+dev.helper
    if exchange(0, 4, choice)[2] != choice:
        raise RuntimeError('ranks disagree on sharing experts')
    if dev.helper is None:
        return []
    if rank == dev.helper:
        mask = np.frombuffer(link.recv(COVERAGE, DEPTH, DEPTH, mask.nbytes), 'B').reshape(mask.shape)
    else:
        link.send(COVERAGE, DEPTH, DEPTH, mask.tobytes())
    pairs = np.argwhere(np.unpackbits(mask, axis=1, bitorder='little'))
    if len(pairs) != offers[1-dev.helper][1] or (pairs[:, 1] % 2 == dev.helper).any():
        raise ValueError('invalid shared expert list')
    dev.offered = {(int(l), int(e)) for l, e in pairs}
    return sorted(dev.offered) if rank == dev.helper else []


def prepare(dev, rank, meet=lambda line: line):
    """Decide where every expert of the rank lives. Load the second homes, the pages in host RAM and what the replaceable
    homes start with; Resident.preload loads the other homes. meet: see preload()."""
    from .expert_fetch import Fetch
    from .host_pages import MAX_SEGMENTS, WeightPages, segments
    store = dev.expert_set
    keys = {(layer, eid) for layer in range(DEPTH) for eid in LAYOUT.experts(rank)}
    # P150A DRAM is eight-way interleaved, and every matrix fills whole rows of banks: no padding.
    parts = {k: tuple(map(int, store.parts(*k))) for k in keys}         # bytes of Gate, Up and Down on a card
    wire = {k: tuple(store.wire_parts(*k)) for k in keys}               # ... in host RAM and on PCIe
    permanent = {k for k in keys if store.wire_formats(*k) != (TI, TI)}
    homes, seeds, charged, native_top = place(dev, rank, parts, permanent, meet)
    host = sorted(keys - homes.keys())
    if hasattr(meet, 'share'):
        extra = meet.share(host, seeds)
        for k in extra:
            if store.wire_formats(*k) != (TI, TI):
                raise ValueError('a shared expert needs a compact image')
            wire[k] = store.wire_parts(*k)
        host.extend(extra)             # leave all the original offsets in place for the chunks
        print(f'rank={rank} helper={dev.helper} extra={len(extra)} extra_bytes={len(extra)*expert_packets.PACKED}', file=sys.stderr, flush=True)
    lengths, _, _ = segments(sum(wire[k]) for k in host)
    ram_bytes = sum(lengths)
    dev.on_card, dev.panel_cache = homes, bool(seeds)
    copies, cards = dev.mirror_targets, range(LAYOUT.cards)
    dev.supply_plan = dict(
        experts=len(homes), per_card=[sum(c == i for c in homes.values()) for i in cards],
        warm=[sum(homes[k] == i for k in store.warm) for i in cards], native_top=native_top, panel_slots=len(seeds),
        resident=len(homes)+len(seeds), expert_bytes=charged, mirrors=len(copies),
        mirror_bytes=[sum(sum(parts[k]) for k, c in copies.items() if c == i) for i in cards],
        c1_fraction=sum(int(dev.prior[k]) for k, c in homes.items() if c == LEAF)/max(1, sum(int(dev.prior[k]) for k in keys)),
        budget_bytes=dev.budgets, ram_experts=len(host), ram_bytes=ram_bytes, ram_segments=len(lengths),
        host_budget_bytes=dev.host_budget)
    if hasattr(meet, 'share'):
        dev.supply_plan.update(helper=dev.helper, extra=len(extra))
    if len(lengths) > MAX_SEGMENTS:
        raise MemoryError(f'the experts in host RAM need {len(lengths)} segments, the job table names {MAX_SEGMENTS}')
    if ram_bytes > dev.host_budget:
        raise MemoryError(f'the experts in host RAM need {ram_bytes} bytes, the host has {dev.host_budget} for them')
    pin_copies(dev)
    if not host:
        return

    # Each chunk is one expert, with no gap, so even offset zero is valid. Never publish
    # host virtual addresses, or send the segment table to the narrow card.
    pages = dev.weight_pages = WeightPages(dev.tt, dev.cards[HUB])
    # The job packs a 1-based segment and a 24-bit offset in 64-byte units.
    pages.reserve((sum(wire[k]) for k in host), segment_bytes=1 << 30)
    slots, addresses = {}, set()

    def load(item):
        """What an expert starts with in a replaceable home, if it has one, and in its room what the hub pulls from host RAM."""
        key, room = item
        images = store.compact(*key) if key in seeds else ()
        for data, size in zip(store.wire_matrices(*key, room), wire[key], strict=True):
            if data.nbytes != size:
                raise ValueError(f'expert {key} matrix bytes {data.nbytes} != planned {size}')
        return key, images, room

    with closing(ahead(load, ((key, pages.room()) for key in host))) as loaded:
        for key, images, triple in loaded:
            layer, eid = key
            if key in seeds:
                # A seed has two distinct images. Only that of its home enters GDDR.
                pointers = []
                for image in images:
                    if image.dtype != np.uint32 or image.nbytes != expert_packets.COMPACT//3:
                        raise ValueError(f'expert {key} does not fill its replaceable home')
                    ptr = dev.pin(HUB, image)
                    if not 0 < ptr <= 0xffffffff or ptr % 64 or ptr in addresses:
                        raise ValueError('invalid panel slot address')
                    addresses.add(ptr)
                    pointers.append(ptr)
                    dev.used[HUB] += image.nbytes
                slots.setdefault(layer, []).append((eid, *pointers))
                if len(addresses) % (16*3) == 0:
                    dev.tt.synchronize_device(dev.cards[HUB])
            segment, base = pages.add(triple)
            gate, up, _ = wire[key]
            dev.plan.bank[key] = (((HUB+1) | store.wire_bits(*key))+((segment+1) << 8), base, base+gate, base+gate+up)
            dev.ram[key] = (segment, base)
            dev.host_used += triple.nbytes
    pages.finish()
    if dev.host_used != ram_bytes:
        raise RuntimeError('expert payload differs from the placement plan')
    if LAYOUT.shards == 1:
        dev.transient = transient(slots)
    dev.panel_slots = {layer: tuple(row) for layer, row in slots.items()}
    if seeds:       # for the steps, and for the chunks of the prefill (chunk_expert_fetch.py)
        dev.fetch = Fetch(dev.tt, dev.cards[HUB], pages.meta, len(lengths))


def pin_copies(dev):
    """The second homes, on the other card, of the busiest permanent experts: the same pages, never a replaceable home."""
    dev.mirror_bank = {}
    for key, card in dev.mirror_targets.items():
        addresses = []
        for buf, size in zip(dev.expert_set.matrices(*key), dev.expert_set.parts(*key), strict=True):
            if buf.nbytes != size:
                raise ValueError('invalid mirror image')
            addresses.append(dev.pin(card, buf))
            dev.used[card] += size
        dev.mirror_bank[key] = tuple(addresses)


def preload(link, dev):
    """Load the weights of both ranks. The ranks meet when the dense matrices are in place and the experts have their places,
    and at the end: if one fails, the other does not schedule a step, or even load its experts."""
    from ..link import HELLO

    def exchange(*status):
        nonlocal told
        told = True
        frame = bytearray(32)
        frame[:len(status)] = status            # all zero: failed
        # Disk/RAM load times need not be symmetric. Rendezvous on the host
        # before posting a blocking receive on a card with a finite watchdog.
        link.tt.distributed_context_barrier()
        link.send(HELLO, 44, 1, frame)
        peer = link.recv(HELLO, 44, 1, len(frame)) if LAYOUT.ranks > 1 else frame
        if any(status) and not (peer[0] or peer[1]):
            raise RuntimeError('peer failed to preload graph weights')
        if any(status) and peer[1] != frame[1]:
            raise RuntimeError('different phases of loading the experts')
        told = False
        return peer

    told = ready = False

    def meet(line):
        """Takes the line above which experts have native pages (three.native_top) to the one that suits both ranks."""
        peer = exchange(0, 2, *line.to_bytes(2, 'little'))
        return min(line, int.from_bytes(peer[2:4], 'little'))

    if LAYOUT.name == '2x1' and PRECISION.name == 'standard':
        meet.share = lambda host, seeds: _share(dev, link, host, seeds, exchange)

    try:
        dev.preload(link.rank, meet)
        ready = True
    finally:
        # A rank that learns in meet() that its peer failed has nobody left to tell.
        if not told:
            exchange(ready)


def coverage(link, dev):
    """Publish only the coverage bitmap, not addresses or captured routes.

    The rank with the head sees all routing tensors and returns the existing status/ID.
    A complete installation does not need a per-group coverage kernel.
    """
    from ..link import COVERAGE
    local = np.packbits(dev.plan.bank[:, :, 0] != 0, axis=1, bitorder='little')
    if link.rank != LAYOUT.head_rank:
        link.send(COVERAGE, 0, DEPTH, local)
        return None
    if LAYOUT.ranks > 1:
        other = link.recv(COVERAGE, 0, DEPTH, local.nbytes)
        local |= np.frombuffer(other, np.uint8).reshape(local.shape)
    if (local == 255).all():
        return None
    return np.pad(local.view('<u4'), ((0, 0), (0, 4)))


def counters(storage):
    """Read device counts only for reporting, never to decide where to execute.

    Derive matrix bytes and scheduled DMA from admitted jobs, not PCIe packet counters.
    """
    def wide(row, i):
        return int(row[i]) | int(row[i+1]) << 32

    cards = len(storage.fixed)
    local, compact, ram, payload, requested = ([0]*cards for _ in range(5))
    pulls = [[0, 0, 0] for _ in range(cards)]   # matrices from host RAM by format: T1792-I, BFP2, BFP4
    picks = np.zeros(4, np.uint64)
    panel = []
    for card, weights in enumerate(storage.fixed):
        for layer in range(DEPTH):
            if card == HUB and ('panel.cache', layer) in weights:
                panel.append(weights['panel.cache', layer].cpu().to_numpy()[0, :7].copy())
            buf = weights.get(('supply.stats', layer))
            if buf is None:
                continue
            row = buf.cpu().to_numpy()[0]
            if card == HUB:
                picks += row[12:16]
            local[card] += int(row[0])
            compact[card] += int(row[1])
            ram[card] += wide(row, 2)
            # Dispatch counts actual RAM matrices by wire format after cache resolution.
            for j, code in enumerate((TI, 2, 4)):
                count = wide(row, 4+2*j)
                pulls[card][j] += count
                payload[card] += count*matrix_bytes(code)
                requested[card] += count*PAGES*PITCH[code]
            # One dictionary fetch per stripe, not once per active matrix.
            requested[card] += wide(row, 10)*LUT
    if any(sum(p) != 3*r for p, r in zip(pulls, ram)):
        raise ValueError('incomplete rocket traffic counters')
    result = dict(gddr_jobs=local, ram_jobs=ram, ram_payload_bytes=payload, ram_dma_bytes=requested,
                  ram_matrices_ti_2_4=pulls, warm_jobs=compact, mirror_picks_moves=picks.tolist())
    if panel:
        keys = ('panel_hits', 'panel_fills', 'panel_bypasses', 'panel_evictions',
                'panel_clock', 'panel_capacity', 'panel_discarded')
        result.update(zip(keys, np.sum(panel, axis=0, dtype=np.uint64).tolist(), strict=True))
    return result
