"""Rank-local FIFO page ownership. Each slot mapping and each cache pin owns one reference."""
from collections import deque
from fractions import Fraction
import re

import numpy as np

from .spec import MODEL

PAGE_TOKENS = 4096                  # positions of a page
INVALID_PAGE = 0xffffffff


def positions(spec):
    """Token count, with optional binary k/m units."""
    if type(spec) is int:
        tokens = spec
    else:
        match = isinstance(spec, str) and re.fullmatch(r'([0-9]+(?:\.[0-9]+)?)([km]?)', spec.strip().lower())
        if not match:
            raise ValueError(f'invalid token count {spec!r}')
        number, unit = match.groups()
        value = Fraction(number) * {'': 1, 'k': 1024, 'm': 1 << 20}[unit]
        if value.denominator != 1:
            raise ValueError(f'fractional token count {spec!r}')
        tokens = int(value)
    if tokens <= 0:
        raise ValueError('the token count must be positive')
    return tokens


def parse_kv_pool(spec):
    """A partial last page still needs a whole page on each card."""
    return -(-positions(spec)//PAGE_TOKENS)*PAGE_TOKENS


def pool_target(pool, context, maximum=None):
    """Reserve an explicit pool in full, otherwise as much of one context as fits before placing experts. Idle space comes afterwards."""
    tokens = parse_kv_pool(context) if pool is None else parse_kv_pool(pool)
    return min(tokens, maximum) if maximum is not None and pool is None else tokens


def short_pool(tokens, maximum, page):
    """page: bytes on the card that limits the pool."""
    gb = page/PAGE_TOKENS/1e9
    return (f'KV for {tokens:,} positions takes {tokens*gb:.3f} GB per card; {(tokens-maximum)*gb:.3f} GB more per card needed. '
            f'With these weights and cards the maximum is {maximum:,} positions (--kv-pool={maximum})')


class PagedKVAllocator:
    def __init__(self, total_pages, slots, lowest=False, taken=None):
        """lowest: whoever needs pages gets those with the lowest numbers. Otherwise those that have been free for the longest time. taken(): is called whenever free
        pages have been taken, before somebody can write there."""
        if (type(total_pages) is not int or not 0 < total_pages <= INVALID_PAGE or
                type(slots) is not int or not 1 <= slots <= 32):
            raise ValueError('invalid KV allocator geometry')
        self.total_pages, self.lowest, self.taken = total_pages, lowest, taken
        self.slots = slots
        self.free_pages = deque(range(total_pages))
        self.refcount: list[int] = [0] * total_pages
        self._pins = [0] * total_pages
        self.slot_pages: dict[int, list[int]] = {}
        self.page_table_host = np.full((slots, MODEL.context // PAGE_TOKENS), INVALID_PAGE, np.uint32)
        self.dirty = True  # First upload must also invalidate unmapped entries.

    def needed_pages(self, n_tokens):
        return max(0, (n_tokens + PAGE_TOKENS - 1) // PAGE_TOKENS)

    @property
    def free_count(self):
        return len(self.free_pages)

    @property
    def used_count(self):
        return sum(refs > 0 for refs in self.refcount)

    @property
    def end(self):
        """The first of the pages behind which none is used."""
        return next((p+1 for p in range(self.total_pages-1, -1, -1) if self.refcount[p]), 0)

    def can_allocate(self, extra_pages):
        return self.free_count >= extra_pages

    def _check_slot(self, slot):
        if type(slot) is not int or not 0 <= slot < self.slots:
            raise ValueError(f'invalid KV slot {slot!r}')

    def pages_of(self, slot):
        self._check_slot(slot)
        return list(self.slot_pages.get(slot, ()))

    def _check_page(self, page):
        if type(page) is not int or not 0 <= page < self.total_pages:
            raise ValueError(f'invalid physical KV page {page!r}')

    def pin_page(self, page):
        """Keep an allocated page alive independently of its slot."""
        self._check_page(page)
        if not self.refcount[page]:
            raise ValueError('cannot pin a free KV page')
        self._pins[page] += 1
        self.refcount[page] += 1

    def _release(self, page):
        assert self.refcount[page] > 0
        self.refcount[page] -= 1
        if self.refcount[page] == 0:
            self.free_pages.append(page)

    def unpin_page(self, page):
        self._check_page(page)
        if not self._pins[page]:
            raise ValueError('KV page has no pin to release')
        self._pins[page] -= 1
        self._release(page)

    def is_shared(self, page) -> bool:
        self._check_page(page)
        return self.refcount[page] > 1

    def has_shared_page(self, slot, logical_page) -> bool:
        self._check_slot(slot)
        pages = self.slot_pages.get(slot, ())
        return 0 <= logical_page < len(pages) and self.is_shared(pages[logical_page])

    def allocate_for_slot(self, slot, n_tokens):
        """Grow without shrinking on speculative rollback. Check both limits before consuming IDs."""
        self._check_slot(slot)
        need = self.needed_pages(n_tokens)
        first = len(self.slot_pages.get(slot, ()))
        if need <= first:
            return self.pages_of(slot)
        if need > self.page_table_host.shape[1] or not self.can_allocate(need - first):
            raise MemoryError(f'KV slot {slot} requires {need} pages, has {first}, {self.free_count} free')
        if self.lowest:
            self.free_pages = deque(sorted(self.free_pages))
        new = [self.free_pages.popleft() for _ in range(need - first)]
        for p in new:
            assert self.refcount[p] == 0
            self.refcount[p] = 1
        self.slot_pages.setdefault(slot, []).extend(new)
        self.page_table_host[slot, first:need] = new
        self.dirty = True
        if self.taken:
            self.taken()
        return self.pages_of(slot)

    def free_slot(self, slot):
        self._check_slot(slot)
        pages = self.slot_pages.pop(slot, [])
        self.page_table_host[slot].fill(INVALID_PAGE)
        for p in pages:
            self._release(p)
        self.dirty = True
        return pages

    def adopt_slot(self, slot, pages):
        """Claim exactly these free pages in logical order, preserving the other pages' FIFO order."""
        self._adopt(slot, list(pages), shared=False)

    def adopt_shared(self, slot, shared_pages):
        """Map an immutable prefix. Validate the entire mapping before taking any references."""
        self._adopt(slot, list(shared_pages), shared=True)

    def _adopt(self, slot, pages, *, shared):
        self._check_slot(slot)
        if self.slot_pages.get(slot) or len(pages) > self.page_table_host.shape[1]:
            raise ValueError('KV adoption requires an empty slot and at most 256 pages')
        for p in pages:
            self._check_page(p)
            if (self.refcount[p] > 0) != shared:
                raise ValueError('KV page ownership disagrees with adoption mode')
        claimed = set(pages)
        if len(claimed) != len(pages):
            raise ValueError('duplicate physical KV page')
        if not shared:
            self.free_pages = deque(p for p in self.free_pages if p not in claimed)
        for p in pages:
            self.refcount[p] += 1
        self.slot_pages[slot] = pages
        self.page_table_host[slot, :len(pages)] = pages
        self.dirty = True
        if self.taken:
            self.taken()
