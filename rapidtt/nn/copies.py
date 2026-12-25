"""Copies of what the cards keep for a sequence (engine.State), as it lies there: in the memory of the host, for another request with the
same text or for one that had to make room, and from slot to slot.

Nothing here knows what is in a plane. All pages of its buffer (those of TT-NN) that belong to a slot, or to a KV page, stand behind each
other, and are as many as for any other one. So a copy fits every slot. Each rank has the copies of its own cards.

But the planes say (spec/state.py) which rows a text needs that goes on from position n: of a ring only the last ones that a step reads, and of a KV page
that is not full those before n. A copy for n has no more. So it is good for n alone, or for so many positions before it as it was asked for.

The cards write a copy to the memory of the host and take it back by themselves (vault.py). Simulated cards cannot reach that. Theirs go in the ways of
TT-NN, over some stages in GDDR."""
import numpy as np

from ..paged_kv import PAGE_TOKENS
from ..spec.state import ANY, PAGES
from .launch import Launch

PAGE = 4096
STAGE, STAGES = 512, 16             # pages of PAGE bytes of a stage, and the stages: so much goes between host and cards at once
MOVES = 512                         # of one program
ROOM = 1 << 16                      # bytes in the L1 of a core. A larger page goes in several parts


class Copies:
    def __init__(self, cards, state, kinds):
        """state: engine.State. kinds: a spec.state.State with the same planes."""
        self.kinds = kinds
        tt = cards.tt
        self.cards, self.state = cards, state
        self.own = [name for name in state.planes if kinds[name].kind != PAGES]
        self.paged = [name for name in state.planes if kinds[name].kind == PAGES]
        for name, x in state.planes.items():
            units = state.pages if name in self.paged else state.slots
            if x.buffer_num_pages() % units:
                raise ValueError(f'{name}: {x.buffer_num_pages()} pages are not {units} equal runs')
        grid = cards.mesh.dram_grid_size()
        self.banks = grid.x*grid.y
        rows = dict(layout=tt.ROW_MAJOR_LAYOUT)
        self.table = cards.put(np.zeros((MOVES, 16), '<u4'), tt.uint32, **rows)
        self.vault = cards.mail.vault()
        self.stages = [cards.put(np.zeros((STAGE, PAGE//4), '<u4'), tt.uint32, **rows) for _ in range(1 if self.vault else STAGES)]

    def compile(self):
        """Before anything is recorded: later new programs could take memory that a recording uses."""
        self.restore(self.save(0, [0]), 0, [0])

    # ---- which pages ---------------------------------------------------------------------------------------------------
    def _rows(self, name, x, n, back):
        """Which pages of a slot, or of the last KV page, a text needs that goes on from a position n-back...n: [(the first one, how many)], or None: all."""
        plane, shape = self.kinds[name], tuple(x.shape)
        rows = PAGE_TOKENS if plane.kind == PAGES else plane.rows
        if n is None or plane.ratio > 1 or not rows or x.layout != self.cards.tt.TILE_LAYOUT or shape[2] != rows or rows % 32:
            return None
        if plane.kind == PAGES:
            first, last = 0, (n-1) % rows//32+1
        else:
            first, last = max(0, n-back-plane.reads)//32, (n+31)//32
        high, wide = rows//32, shape[3]//32
        if last-first >= high:
            return None
        # A head after the other has all rows of tiles, each `wide` pages. A ring goes on at its beginning.
        there = (first % high, min(last-first, high-first % high)), (0, max(0, first % high+last-first-high))
        units = self.state.pages if plane.kind == PAGES else self.state.slots
        return [((head*high+a)*wide, count*wide) for head in range(x.buffer_num_pages()//units//(high*wide)) for a, count in there if count]

    def _parts(self, slot, pages, n=None, back=0):
        """[(plane, its first page, how many, the first byte in each of them, how many)] of a slot, then of its KV pages. n, back: what _rows() says.
        None: all of it."""
        s = self.state
        for units, count, names in ((slot,), s.slots, self.own), (pages, s.pages, self.paged):
            for i, unit in enumerate(units):
                for name in names:
                    x = s.planes[name]
                    each, page = x.buffer_num_pages()//count, x.buffer_aligned_page_size()
                    some = self._rows(name, x, n, back) if names is self.own or i+1 == len(units) else None
                    for first, many in some or [(0, each)]:
                        for at in range(0, page, ROOM):
                            yield x, unit*each+first, many, at, min(ROOM, page-at)

    def size(self, pages=0, n=None, back=0):
        """Bytes in the memory of this host for a slot with so many KV pages."""
        return self.cards.per_host*sum(many*size for _, _, many, _, size in self._parts(0, range(pages), n, back))

    def _batches(self, parts):
        """Divides these over the stages. Of each program: how many bytes of the stages are used in every bank, and
        [(stage, bytes before it there, plane, the first byte in its pages, how many, its first page, pages)]."""
        banks, room, batch, used = self.banks, STAGE//self.banks*PAGE, [], [0]
        for x, first, n, at, size in parts:
            while n:
                fit = (room-used[-1])//size*banks
                if len(batch) == MOVES or not fit and len(used) == STAGES:
                    yield used, batch
                    batch, used = [], [0]
                elif not fit:
                    used.append(0)
                else:
                    k = min(n, fit)
                    batch.append((len(used)-1, used[-1], x, at, size, first, k))
                    first, n = first+k, n-k
                    used[-1] += -(-k//banks)*size
        if batch:
            yield used, batch

    # ---- on the cards --------------------------------------------------------------------------------------------------
    def _move(self, moves):
        """moves: [(buffer, bytes before it in every bank, bytes of a page, first page), the same of the target, bytes to copy, pages)]"""
        words = np.zeros((MOVES, 16), '<u4')
        for row, ((source, before, wide, there), (target, ahead, broad, here), size, pages) in zip(words, moves):
            row[:8] = source.buffer_address()+before, target.buffer_address()+ahead, size, there, here, pages, wide, broad
        self.cards.fill(self.table, words)
        p = Launch(self.cards)
        p.buffer(0, p.all, 'uint32', 1, page=64+ROOM)
        p.move('nn_moves', p.all, common=[self.table.buffer_address(), len(moves)], count=len(p.all), room=ROOM)
        p.run(self.table, moves[-1][1][0])

    def clear(self, tensors):
        """Zeros in these planes. Only before the first copy: a stage has them."""
        moves = [((self.stages[0], 0, PAGE, 0), (x, at, page, first), min(PAGE, page-at), min(STAGE, x.buffer_num_pages()-first))
                 for x in tensors for page in (x.buffer_aligned_page_size(),)
                 for at in range(0, page, PAGE) for first in range(0, x.buffer_num_pages(), STAGE)]
        for at in range(0, len(moves), MOVES):
            self._move(moves[at:at+MOVES])

    def fork(self, source, target):
        """What slot `source` has for itself, also for slot `target`."""
        moves = [(*((x, at, x.buffer_aligned_page_size(), first) for first in (a, b)), size, n) for (x, a, n, at, size), (_, b, *_) in
                 zip(self._parts(source, ()), self._parts(target, ()))]
        for at in range(0, len(moves), MOVES):
            self._move(moves[at:at+MOVES])

    # ---- in the memory of the host -------------------------------------------------------------------------------------
    def save(self, slot, pages=(), n=None, back=0):
        """What a slot has for itself, and these KV pages: all of it, or what a text needs that goes on from a position n-back...n."""
        parts, saved = self._parts(slot, pages, n, back), []
        if self.vault:
            return self.vault.save(list(parts))
        for used, batch in self._batches(parts):
            self._move([((x, at, x.buffer_aligned_page_size(), first), (self.stages[s], before, size, 0), size, n)
                        for s, before, x, at, size, first, n in batch])
            stages = self.stages[:len(used)]
            data = np.empty((self.cards.per_host, len(used), STAGE, PAGE//4), '<u4')
            self.cards.fetch(stages, [self.cards.landing(x, [*data[:, i]]) for i, x in enumerate(stages)])
            saved.append(data)
        return saved

    def restore(self, saved, slot, pages=(), n=None, back=0):
        """What save() gave for the same n and back, to any slot and as many KV pages."""
        parts = self._parts(slot, pages, n, back)
        if self.vault:
            return self.vault.restore(saved, list(parts))
        for data, (used, batch) in zip(saved, self._batches(parts), strict=True):
            for i, stage in enumerate(self.stages[:len(used)]):
                self.cards.fill(stage, *data[:, i])
            self._move([((self.stages[s], before, size, 0), (x, at, x.buffer_aligned_page_size(), first), size, n)
                        for s, before, x, at, size, first, n in batch])

    # ---- the same for BatchDriver and HostKVPool, as kv_copies.DeviceKVTransfer has it ---------------------------------
    def pack_boundary(self, slot, n):
        return None, self.save(slot, n=n), self.size(n=n)

    def unpack_boundary(self, slot, n, chunks, saved):
        self.restore(saved, slot, n=n)

    def pack_tail(self, slot, page, n):
        return n, self.save(slot, [page], n), self.size(1, n)

    def unpack_tail(self, slot, snapshot, page):
        n, saved, _ = snapshot
        self.restore(saved, slot, [page], n)

    # HostKVPool finds texts that part from this one before its end, too.
    def paged_size(self, n, pages):
        return self.size(-(-n//PAGE_TOKENS), n, ANY)

    def pack_paged(self, slot, n, pages):
        pages = pages[:-(-n//PAGE_TOKENS)]
        return n, self.save(slot, pages, n, ANY), self.size(len(pages), n, ANY), False

    def unpack_paged(self, n, saved, slot, pages):
        self.restore(saved, slot, pages, n, ANY)

    def close(self):
        """For HostKVPool. It is the engine that has these buffers."""
