"""The cards of a rank with all their weights, and what a run records of routes. Every address outlives the traces."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
import sys
import time
from types import MappingProxyType, SimpleNamespace

import numpy as np

from . import bfp, dense_pages, parallel
from ..placement import check_routes, host_budget, host_taken, load_calibration
from ..spec import HUB, LAYOUT, MODEL, PRECISION
from .card_mesh import Blackhole
from .reference_experts import names
from .weight_stream import pack, place


DEPTH, EXPERTS = MODEL.depth, MODEL.moe.experts
# Dense matrices that the hub of the layer owner reads. The leaf, if there is one, runs whole experts, the shared one among them.
ON_HUB = ('.attn_q_a.weight', '.attn_kv.weight', '.attn_q_b.weight', '.attn_output_a.weight', '.attn_output_b.weight',
          '.engram_kv.weight')


def route_order(rank, seen):
    """The experts of a rank, the busiest of the calibration first. Never use future tokens for placement."""
    return sorted(((layer, eid) for eid in LAYOUT.experts(rank) for layer in range(DEPTH)),
                  key=lambda p: -int(seen[p]))


# The trace pool is already excluded from Metal's DRAM view. Retain space
# for input, output, metadata and intermediate buffers for all batch sizes.
WORKSPACE = 256 << 20


def card_budgets(tt, cards):
    budgets = []
    for dev in cards:
        tt.synchronize_device(dev)
        view = tt.get_memory_view(dev, tt.BufferType.DRAM)
        free = view.num_banks*view.largest_contiguous_bytes_free_per_bank
        budgets.append(max(0, free-WORKSPACE))
    return budgets


# Arguments 1 and 2 of the dispatcher (v41_expert_jobs.cpp), by layer: the formats of Gate and of Down in the weights of an
# older release. The kernel does not read them for converted experts. They go when the kernel is changed.
KINDS = [tuple({'6': 16, '7': 17, '9': 29}[c] for c in (gate, gate, down)) for gate, down in zip(
    '9999999999666996976799666667669666776677',
    '9999999669699999996999679679699997999967')]


class Resident(Blackhole):
    ROUTE_LIMIT = 65536                 # rows that --save-routes can record: 30 MiB
    record_routes = False               # keep the experts of every row, for save_routes()
    reserve_bytes = (0,)*LAYOUT.cards   # what the caller wants to stay free, before preload()
    dense_bits = {}
    weight_pages = supply_plan = tp_segments = None
    fetch = None                        # expert_fetch.Fetch: brings experts from host_pages to the hub, beside the programs
    stages = None                       # chunk_weight_feed.Stages: brings the weights for chunks to all cards, beside the programs
    expert_set = None                         # expert_store.attach: the converted experts

    def __init__(self, store, chunked):
        self.prior, self.routes = load_calibration(PRECISION.calibration)
        self.pinned, self.shared = {}, {}           # dense matrices: name -> (card, n, k, address), layer -> addresses
        self.bank, self.on_card = {}, {}            # experts on a card: (layer, expert) -> addresses, card
        self.ram, self.panel_slots = {}, {}         # experts in host RAM: segment and offset; the replaceable homes
        self.weights = []                           # keeps every buffer alive
        self.pin_bytes, self.used, self.host_used = [0]*LAYOUT.cards, [0]*LAYOUT.cards, 0
        self.load_seconds = 0.
        self.recorded = []                          # experts [row, layer, use] of every step
        self.kinds = KINDS
        # What the dispatcher finds a job by: lane, format and RAM segment, then three addresses.
        self.plan = SimpleNamespace(bank=np.zeros((DEPTH, EXPERTS, 4), dtype=np.uintp))
        self.workers = ThreadPoolExecutor(max_workers=1)
        super().__init__(store, trace_bytes=256 << 20, chunked=chunked)       # last: nothing fails here with the cards open

    def save_routes(self, path, rows):
        """Write a calibration for the precision profile: how often a layer used an expert, and the experts of each row."""
        if not rows or sum(map(len, self.recorded)) != rows:
            raise ValueError(f'--save-routes recorded {sum(map(len, self.recorded))} rows of {rows}')
        routes = check_routes(np.concatenate(self.recorded))
        counts = np.stack([np.bincount(used.ravel(), minlength=EXPERTS) for used in routes.swapaxes(0, 1)])
        with path.open('xb') as out:
            np.savez_compressed(out, counts=counts, routes=routes)

    def close(self, meet):
        try:
            # No credit or weight address may be recycled while a command can
            # still be using it, including after a partially submitted step.
            with ExitStack() as last:
                for reader in self.weight_pages, self.fetch, self.stages:           # the pages last
                    if reader is not None:
                        last.callback(reader.close)
            self.workers.shutdown()
            self.weights.clear()
            for table in (self.pinned, self.shared, self.bank, self.on_card, self.ram, self.panel_slots):
                table.clear()
        finally:
            super().close(meet)         # a card that does not answer is still closed

    def stats(self):
        return dict(placement=self.supply_plan, ram_expert_bytes=self.host_used, ram_experts=len(self.ram), host_ram_gib=host_taken(),
                    per_card=[sum(c == i for c in self.on_card.values()) for i in range(LAYOUT.cards)])

    def pin(self, card, buf):
        w = place(self.tt, self.cards[card], buf)
        self.weights.append(w)
        return w.buffer_address()

    @staticmethod
    def placement(name):
        """The card that holds a dense matrix, None if no program reads it from its own pages."""
        if name.endswith('_shexp.weight'):
            return LAYOUT.shared_card
        return HUB if name == 'output.weight' or name.endswith(ON_HUB) else None

    def _pin_projections(self, rank):
        """The dense matrices of this rank. weight_shares.distribute has split most of them over all cards; the others
        are whole on one card of the rank that owns the layer."""
        from .weight_shares import pin
        store = self.store
        widths, staged = {}, dense_pages.Store(rank, store)
        for name, tensor in store.tensors.items():
            card = self.placement(name)
            if card is None:
                continue
            if parallel.partition(name):
                pin(self, rank, tensor, widths)
                continue
            layer = int(name.split('.')[1])
            if LAYOUT.layer_rank(layer) != rank or name.endswith('.attn_kv.weight'):
                continue
            parts = [tensor]
            if name.endswith('.attn_q_a.weight'):       # one program multiplies both with the same input
                parts.append(store.tensors[name.replace('q_a.weight', 'kv.weight')])
            n, k = sum(t.shape[0] for t in parts), tensor.shape[1]
            bits, buf = (16, None) if name.endswith('.indexer.attn_q_b.weight') else staged.get(name, n, k)
            if buf is None:                             # packed here from the official weights
                buf = np.concatenate([pack(t, store.read(t.name, transient=True)) for t in parts])
                if bits != 16:
                    buf = bfp.compress(buf, bits)
            if buf.strides[0] != bfp.page_bytes(bits):
                raise ValueError(f'invalid projection pitch: {name}')
            ptr = self.pin(card, buf)
            if (card, ptr) in widths:
                raise ValueError(f'duplicate projection address: {name}')
            widths[card, ptr] = bits
            self.pin_bytes[card] += buf.nbytes
            self.pinned[name] = card, n, k, ptr
        if self.tp_segments:
            raise ValueError('unconsumed TP4 pages')
        self.dense_bits = MappingProxyType(widths)

    def preload(self, rank, meet=lambda line: line):
        """Load everything. meet() is called when the dense matrices are in place and the homes of the experts are known, before the
        long part. See expert_loading.preload()."""
        from .expert_loading import ahead, prepare
        from .expert_homes import origin
        start = time.perf_counter()
        self._pin_projections(rank)
        for layer in LAYOUT.layers(rank):
            self.shared[layer] = tuple(self.pinned[n][-1] for n in names(layer, None))
        free = card_budgets(self.tt, self.cards)
        self.budgets = [max(0, f-r) for f, r in zip(free, self.reserve_bytes, strict=True)]
        self.host_budget = host_budget()
        print(f'rank={rank} {origin(rank, free, self.host_budget)}', file=sys.stderr, flush=True)
        prepare(self, rank, meet)
        homes = [key for key in route_order(rank, self.prior) if key in self.on_card]
        with closing(ahead(lambda key: (key, self.expert_set.matrices(*key)), homes)) as loaded:
            for key, images in loaded:
                card, pointers = self.on_card[key], []
                for buf in images:
                    pointers.append(self.pin(card, buf))
                    self.used[card] += buf.nbytes
                self.bank[key] = tuple(pointers)
                self.plan.bank[key] = ((1+card) | self.expert_set.bits(*key), *pointers)
                if len(self.bank) % 16 == 0:
                    for dev in self.cards:
                        self.tt.synchronize_device(dev)
        for dev in self.cards:
            self.tt.synchronize_device(dev)
        if self.used != self.supply_plan['expert_bytes']:
            raise RuntimeError('graph expert allocation differs from the placement plan')
        self.load_seconds = time.perf_counter()-start
