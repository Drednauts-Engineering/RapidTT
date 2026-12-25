"""KV of idle and suspended requests in host memory (``--kv-offload-gb N``).

* Default OFF (``max_bytes == 0``): zero host RAM, zero device DRAM, zero ``IDS`` messages, zero overhead.
* Rank-locked LRU + ``IDS`` sync (layers 61/62). Rank 0 decides admission. Paged stores require space on both ranks, as
  their planes need not be of the same size.
* A shorter prefix of an entry is cut at a multiple of ``STATE.grain``, which needs no carry: the saved one is missing or
  stale there.

What a slot holds is the business of the backend: kv_copies.DeviceKVTransfer for DeepSeek V4.1, nn/copies.py for the others."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import struct
import time

from .link import IDS
from .prefix_cache import REWIND_LIMIT, common_prefix
from .spec import STATE

GRAIN = STATE.grain
DEFAULT_MIN_TOKENS = 512

# Unused IDS layers (existing: 40, 43, 45, 46, 55, 56, 57, 58, 60).
KV_OFFLOAD_TAG = 61
KV_OFFLOAD_EVICT_TAG = 62

OFFLOAD_MAGIC = 0x4B56  # 'KV'
MODE_MISS = 0
MODE_VRAM = 1
MODE_OFFLOAD = 2
REASONS = ('batch', 'slot_hit', 'slot_extend', 'slot_rewind', 'offload_hit', 'offload_extend', 'offload_rewind')
REASON_TO_ID = {name: i for i, name in enumerate(REASONS)}

_OFFLOAD_HDR = struct.Struct('<HHQIII')   # magic, flag, entry_id, n_tokens, n_evict, seq
_ADMIT_HDR = struct.Struct('<HHIIIi')     # magic, mode, seq, entry_id, cached_len, dst_slot_or_neg1 (plus reason_id via upper byte)


@dataclass
class HostKVEntry:
    entry_id: int
    tokens: tuple[int, ...]
    n: int
    hw: int
    has_partial: bool
    byte_len: int
    chunks: object              # of the backend
    payloads: list
    paged: bool = False


class HostKVPool:
    """Bounded LRU Host-RAM KV cache synchronized across ranks via ``IDS`` layers 61/62."""

    def __init__(self, max_bytes: int, *, min_tokens: int = DEFAULT_MIN_TOKENS,
                 rewind_limit: int = REWIND_LIMIT, storage=None, backend=None):
        if max_bytes < 0:
            raise ValueError('max_bytes must be >= 0')
        if min_tokens < 1:
            raise ValueError('min_tokens must be >= 1')
        if not 0 <= rewind_limit <= REWIND_LIMIT:
            raise ValueError(f'rewind_limit must be in [0, {REWIND_LIMIT}]')
        self.max_bytes = int(max_bytes)
        self.min_tokens = int(min_tokens)
        self.rewind_limit = int(rewind_limit)
        self.storage = storage
        self.backend = backend if max_bytes > 0 else None
        self.entries: OrderedDict[int, HostKVEntry] = OrderedDict()
        self.swaps: dict[int, HostKVEntry] = {}
        self.swap_link = None  # Bound by BatchDriver for two-rank preemption.
        self._by_tokens: dict[tuple[int, ...], int] = {}
        self.used_bytes = 0
        self._next_id = 1
        self._sync_seq = 0
        self.stats_d = {
            'offloads': 0,
            'offload_bytes': 0,
            'offload_s': 0.0,
            'restores': 0,
            'restore_bytes': 0,
            'restore_s': 0.0,
            'hits': 0,
            'misses': 0,
            'evictions': 0,
            'dedup_hits': 0,
            'skipped_small': 0,
            'skipped_too_large': 0,
        }

    def bind_paged(self, link, draft=None):
        self.swap_link = link
        if hasattr(self.backend, 'include_draft'):
            self.backend.include_draft(draft)

    @property
    def enabled(self) -> bool:
        return self.max_bytes > 0

    def _evict_id(self, entry_id: int) -> bool:
        ent = self.entries.pop(int(entry_id), None)
        if ent is None:
            return False
        self._by_tokens.pop(ent.tokens, None)
        self.used_bytes -= ent.byte_len
        self.stats_d['evictions'] += 1
        return True

    def forget(self, tokens, n):
        """Drop all that begins with the first n of these tokens."""
        for entry_id in [i for i, ent in self.entries.items() if common_prefix(ent.tokens, tokens) >= n]:
            self._evict_id(entry_id)

    def _plan_evictions(self, needed_bytes: int) -> tuple[bool, list[int]]:
        if needed_bytes > self.max_bytes:
            return False, []
        evict: list[int] = []
        free = self.max_bytes - self.used_bytes
        if free < needed_bytes:
            for eid, ent in self.entries.items():
                evict.append(eid)
                free += ent.byte_len
                if free >= needed_bytes:
                    break
        return free >= needed_bytes, evict

    def match(self, prompt, *, min_reuse: int = 16, start=None) -> tuple[int | None, int, str]:
        """Longest ring-safe host-RAM prefix match, cut where no record is unfinished unless the whole entry matches.
        start: as for SlotPrefixPool.match."""
        target = len(prompt) - 1
        if not self.enabled or target < min_reuse or not self.entries:
            return None, 0, 'batch'
        best_id, best_p, best_reason = None, 0, 'batch'
        for eid, ent in self.entries.items():
            p = common_prefix(ent.tokens, prompt[:target])
            if p < min_reuse:
                continue
            # The saved carry, if any, belongs to position ent.n - 1.
            if p < ent.n:
                p -= p % GRAIN
            if start is not None:
                p = start(p)
            if p < min_reuse or ent.hw - p > self.rewind_limit:
                continue
            if p > best_p:
                best_id, best_p = eid, p
                if p == target and p == ent.n:
                    best_reason = 'offload_hit'
                elif p == ent.n:
                    best_reason = 'offload_extend'
                else:
                    best_reason = 'offload_rewind'
        return best_id, best_p, best_reason

    def sync_admit(self, link, prompt, free_slots, *, vram_slot=None, vram_cached=0, vram_reason='batch',
                   vram_cached_slots=None, min_reuse=16, start=None):
        """Rank 0 chooses VRAM vs Host-RAM offload vs miss and broadcasts via ``IDS:61`` to Rank 1."""
        seq = self._sync_seq
        self._sync_seq += 1
        if link is None or getattr(link, 'rank', 0) == 0:
            mode, slot, cached, reason_id, eid = MODE_MISS, -1, 0, REASON_TO_ID['batch'], 0
            if vram_slot is not None and vram_cached > 0:
                mode, slot, cached, reason_id = MODE_VRAM, int(vram_slot), int(vram_cached), REASON_TO_ID.get(vram_reason, 1)
            if free_slots:
                off_id, off_p, off_reason = self.match(prompt, min_reuse=min_reuse, start=start)
                if off_id is not None and off_p > cached:
                    # Prefer an uncached free slot before evicting a live VRAM SlotPrefixPool slot.
                    cached_set = set(vram_cached_slots or ())
                    empty = [int(s) for s in sorted(free_slots) if int(s) not in cached_set]
                    dst = empty[0] if empty else int(sorted(free_slots)[0])
                    mode = MODE_OFFLOAD
                    slot = dst
                    cached = int(off_p)
                    reason_id = REASON_TO_ID[off_reason]
                    eid = int(off_id)
            if link is not None:
                packed_mode = (mode & 0xFF) | ((reason_id & 0xFF) << 8)
                pkt = _ADMIT_HDR.pack(OFFLOAD_MAGIC, packed_mode, seq, eid, cached, slot)
                link.send(IDS, KV_OFFLOAD_TAG, len(pkt) // 4, pkt)
        else:
            raw = bytes(link.recv(IDS, KV_OFFLOAD_TAG, _ADMIT_HDR.size // 4, _ADMIT_HDR.size))
            magic, packed_mode, peer_seq, eid, cached, slot = _ADMIT_HDR.unpack(raw)
            if magic != OFFLOAD_MAGIC or peer_seq != seq:
                raise RuntimeError(f'kv_copies admit sync mismatch: {(magic, peer_seq)} vs {(OFFLOAD_MAGIC, seq)}')
            mode = packed_mode & 0xFF
            reason_id = (packed_mode >> 8) & 0xFF
        reason = REASONS[reason_id] if reason_id < len(REASONS) else 'batch'
        if mode == MODE_VRAM:
            return 'vram', slot, cached, reason, None
        if mode == MODE_OFFLOAD:
            return 'offload', slot, cached, reason, eid
        self.stats_d['misses'] += 1
        return 'miss', None, 0, 'batch', None

    def restore(self, entry_id: int, dst_slot: int, *, draft=None, dst_phys_pages=None) -> float:
        ent = self.entries.get(int(entry_id))
        if ent is None:
            raise KeyError(f'missing kv_copies entry {entry_id}')
        dt = self._unpack(ent, dst_slot, dst_phys_pages, draft)
        self.entries.move_to_end(int(entry_id))
        self.stats_d['hits'] += 1
        return dt

    def _unpack(self, ent, dst_slot, dst_phys_pages, draft):
        if self.backend is None:
            raise RuntimeError('kv_copies restore called without a transfer backend')
        t0 = time.monotonic()
        if ent.paged and dst_phys_pages is None:
            pool = getattr(self.storage, 'paged_kv', None)
            if pool is None:
                raise ValueError('paged KV restore requires destination pages')
            dst_phys_pages = pool.pages_of(dst_slot)
        if dst_phys_pages is None:
            self.backend.unpack(ent.chunks, ent.payloads, int(dst_slot))
        else:
            self.backend.unpack_paged(ent.chunks, ent.payloads, int(dst_slot), dst_phys_pages)
        dt = time.monotonic() - t0
        if draft is not None and hasattr(draft, 'invalidate_ring'):
            draft.invalidate_ring()
        self.stats_d['restores'] += 1
        self.stats_d['restore_bytes'] += ent.byte_len
        self.stats_d['restore_s'] += dt
        return dt

    def swap_out(self, slot, n, phys_pages, tokens, *, hw=None) -> int | None:
        if n < 0 or n > len(tokens):
            raise ValueError('swap length exceeds committed tokens')
        return self._store_paged(self.swap_link, slot, tokens[:n], hw, phys_pages, pinned=True)

    def swap_in(self, swap_id, dst_slot, dst_phys_pages, draft=None) -> float:
        ent = self.swaps[swap_id]
        dt = self._unpack(ent, dst_slot, dst_phys_pages, draft)
        self.discard_swap(swap_id)  # retain ownership if the transfer failed
        return dt

    def discard_swap(self, swap_id) -> bool:
        ent = self.swaps.pop(swap_id, None)
        if ent is None:
            return False
        self.used_bytes -= ent.byte_len
        return True

    def _agree_evictions(self, link, n, pinned, count):
        # The two ranks own different planes. Either can veto a store (-1).
        # Both drop the longer LRU prefix, so their IDs and match order stay equal.
        if link is None:
            return count
        seq = self._sync_seq
        self._sync_seq += 1
        hdr = struct.Struct('<IIIIi')
        ident = (seq, self._next_id, n, int(pinned))
        said = [hdr.unpack(d) for d in link.both(KV_OFFLOAD_EVICT_TAG, hdr.size // 4, hdr.pack(*ident, count))]
        if any(s[:-1] != ident for s in said):
            raise RuntimeError('paged KV offload ranks disagree on store')
        counts = [s[-1] for s in said]
        return -1 if min(counts) < 0 else max(counts)

    def _store_paged(self, link, slot, tokens, hw, pages, *, pinned):
        n = len(tokens)
        mark = max(n, n if hw is None else int(hw))
        if not n or (not pinned and n < self.min_tokens) or mark - n > self.rewind_limit:
            self.stats_d['skipped_small'] += int(n < self.min_tokens)
            return None
        toks = tuple(map(int, tokens))
        if not pinned and toks in self._by_tokens:
            eid = self._by_tokens[toks]
            self.entries.move_to_end(eid)
            self.stats_d['dedup_hits'] += 1
            return eid

        # Preflight real transfers before allocating a potentially large host payload.
        # An injected backend may only implement pack_paged / unpack_paged.
        t0 = time.monotonic()
        backend, packed, size = self.backend, None, 0
        pinned_bytes = sum(ent.byte_len for ent in self.swaps.values())
        room = self.max_bytes - pinned_bytes
        if room > 0 and hasattr(backend, 'pack_paged') and hasattr(backend, 'unpack_paged'):
            if hasattr(backend, 'paged_size'):
                size = backend.paged_size(n, pages)
            else:
                # Charge the actual paged payload.
                packed = backend.pack_paged(slot, n, pages)
                size = int(packed[2])
        ok, evict = self._plan_evictions(size)
        count = self._agree_evictions(link, n, pinned, len(evict) if ok and size > 0 else -1)
        if count < 0:
            self.stats_d['skipped_too_large'] += 1
            return None
        for _ in range(count):
            self._evict_id(next(iter(self.entries)))
        if packed is None:
            packed = backend.pack_paged(slot, n, pages)
        chunks, payloads, actual, partial = packed
        if actual != size or self.used_bytes + size > self.max_bytes:
            raise RuntimeError('paged KV transfer size disagrees with budget')
        eid = self._next_id
        self._next_id += 1
        ent = HostKVEntry(eid, toks, n, mark, bool(partial), size, chunks, payloads, paged=True)
        if pinned:
            self.swaps[eid] = ent
        else:
            self.entries[eid] = ent
            self._by_tokens[toks] = eid
        self.used_bytes += size
        self.stats_d['offloads'] += 1
        self.stats_d['offload_bytes'] += size
        self.stats_d['offload_s'] += time.monotonic() - t0
        return eid

    def sync_and_offload(self, link, slot: int, tokens, hw: int | None = None, phys_pages=None) -> int | None:
        """Store an idle prefix. Static stores use the original Rank 0 broadcast."""
        if phys_pages is None and getattr(self.storage, 'paged_kv', None) is not None:
            phys_pages = self.storage.paged_kv.pages_of(slot)
        if phys_pages is not None:
            return self._store_paged(link, slot, tokens, hw, phys_pages, pinned=False)
        toks = tuple(int(t) for t in tokens)
        n = len(toks)
        mark = n if hw is None else max(int(hw), n)
        seq = self._sync_seq
        self._sync_seq += 1

        if link is None or getattr(link, 'rank', 0) == 0:
            # flag: 0=skip, 1=store, 2=dedup_touch
            flag, eid, evict_ids = 0, 0, []
            if not self.enabled or n < self.min_tokens or mark - n > self.rewind_limit:
                self.stats_d['skipped_small'] += int(n < self.min_tokens)
            elif toks in self._by_tokens:
                flag = 2
                eid = self._by_tokens[toks]
            else:
                est_bytes = 0 if self.backend is None else int(self.backend.estimate_bytes(n))
                ok, evict_ids = self._plan_evictions(est_bytes)
                if ok and est_bytes > 0:
                    flag = 1
                    eid = self._next_id
                    self._next_id += 1
                else:
                    self.stats_d['skipped_too_large'] += int(est_bytes > self.max_bytes)
            if link is not None:
                hdr = _OFFLOAD_HDR.pack(OFFLOAD_MAGIC, flag, eid, n, len(evict_ids), seq)
                link.send(IDS, KV_OFFLOAD_TAG, len(hdr) // 4, hdr)
                if evict_ids:
                    ev_bytes = struct.pack(f'<{len(evict_ids)}Q', *evict_ids)
                    link.send(IDS, KV_OFFLOAD_EVICT_TAG, len(ev_bytes) // 4, ev_bytes)
        else:
            raw = bytes(link.recv(IDS, KV_OFFLOAD_TAG, _OFFLOAD_HDR.size // 4, _OFFLOAD_HDR.size))
            magic, flag, eid, peer_n, n_evict, peer_seq = _OFFLOAD_HDR.unpack(raw)
            if magic != OFFLOAD_MAGIC or peer_seq != seq or peer_n != n:
                raise RuntimeError(
                    f'kv_copies offload sync mismatch: {(magic, peer_seq, peer_n)} vs {(OFFLOAD_MAGIC, seq, n)}'
                )
            evict_ids = []
            if n_evict:
                ev_raw = bytes(link.recv(IDS, KV_OFFLOAD_EVICT_TAG, 2 * n_evict, 8 * n_evict))
                evict_ids = list(struct.unpack(f'<{n_evict}Q', ev_raw))

        if flag == 0:
            return None
        if flag == 2:
            if eid in self.entries:
                self.entries.move_to_end(eid)
                self.stats_d['dedup_hits'] += 1
            return eid
        if self.backend is None:
            raise RuntimeError('kv_copies offload called without a transfer backend')
        for ev in evict_ids:
            self._evict_id(ev)
        t0 = time.monotonic()
        chunks, payloads, byte_len, has_partial = self.backend.pack(int(slot), n)
        dt = time.monotonic() - t0
        if self.used_bytes + byte_len > self.max_bytes:
            # Rank 1 defensive guard (Rank 0 holds strictly larger paired planes so this should never trigger).
            raise RuntimeError(
                f'kv_copies exceeded host budget ({self.used_bytes + byte_len} > {self.max_bytes})'
            )
        ent = HostKVEntry(int(eid), toks, n, mark, bool(has_partial), int(byte_len), chunks, payloads)
        self._next_id = max(self._next_id, ent.entry_id + 1)
        self.entries[ent.entry_id] = ent
        self._by_tokens[toks] = ent.entry_id
        self.used_bytes += ent.byte_len
        self.stats_d['offloads'] += 1
        self.stats_d['offload_bytes'] += ent.byte_len
        self.stats_d['offload_s'] += dt
        return ent.entry_id

    def stats(self) -> dict:
        return {
            **self.stats_d,
            'entries': len(self.entries),
            'swapped_count': len(self.swaps),
            'swapped_bytes': sum(ent.byte_len for ent in self.swaps.values()),
            'used_bytes': self.used_bytes,
            'max_bytes': self.max_bytes,
            'min_tokens': self.min_tokens,
        }

    def close(self):
        self.entries.clear()
        self.swaps.clear()
        self.swap_link = None
        self._by_tokens.clear()
        self.used_bytes = 0
        if self.backend is not None and hasattr(self.backend, 'close'):
            self.backend.close()
