"""Copies of a slot of DeepSeek V4.1: to host memory and back, for the pool of host_pool.py and the radix tree, and from slot to slot.

Design invariants:
* Saves the planes that ``spec/state.py`` declares: the live rows of each ring (``kv_slot.live_rows``; carries
  only behind an unfinished record) and, page by page, the records and index tiles.
* Single copy per host deduplicated across TP4 cards: reads the first card that has a plane (the hub has all),
  restores to every card with a copy.
* Lazy reusable bounded staging buffer (default 8 MiB DRAM + 8 MiB pinned host per active pool,
  dropped cleanly to 4 MiB if allocator free room above the 256 MiB reserve is tight);
  zero persistent L1 allocations (per-op 4,352 B CB only).
* Slot-agnostic restore: copies live rows verbatim into ANY free slot ``k' != k`` for every ``n``.
"""
from __future__ import annotations

from collections import ChainMap
from dataclasses import dataclass, replace
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile

import numpy as np

from . import kv_plan
from ..kernel_files import KERNELS
from ..paged_kv import PAGE_TOKENS
from ..radix_kv import BLOCK_TOKENS
from ..spec import HUB, LAYOUT, STATE
from .kv_plan import PAGE_ROWS
from .kv_slot import fork_records, live_rows, planes, run_fork, slot_planes

CARRIES = {p.name for p in STATE if p.carry}
HUB_ONLY = {p.name for p in STATE if p.hub}

DEFAULT_STAGE_MIB = 8
MIN_STAGE_MIB = 4
STAGE_PAGE_BYTES = 4096
STAGE_PAGE_WORDS = STAGE_PAGE_BYTES // 4
MAX_RECS_PER_CHUNK = 128
WORKSPACE_RESERVE = 256 << 20

# Multi-core Blackhole BRISC pack/unpack kernel between per-slot KV planes and linear 4 KiB-paged staging DRAM.
KV_PACK_IO_SRC = r"""#include "api/dataflow/dataflow_api.h"
#include "internal/firmware_common.h"
#ifdef ARCH_BLACKHOLE
#include "internal/tt-1xx/cache.h"
#endif
#ifndef __riscv
#ifndef invalidate_l1_cache
#define invalidate_l1_cache() ((void)0)
#endif
#endif

#ifndef KV_OFFLOAD_CRA_BASE
#define KV_OFFLOAD_CRA_BASE 0
#endif

namespace {
inline uint32_t carg(uint32_t i) { return get_common_arg_val<uint32_t>(KV_OFFLOAD_CRA_BASE + i); }

template <typename Accessor>
inline void stage_rw(const Accessor& st, uint32_t byte_off, uint32_t l1_addr, uint32_t len, bool write) {
    while (len > 0u) {
        const uint32_t page = byte_off >> 12u;
        const uint32_t off = byte_off & 4095u;
        const uint32_t take = (4096u - off < len) ? (4096u - off) : len;
        if (write) {
            noc_async_write(l1_addr, st.get_noc_addr(page, off), take);
        } else {
            noc_async_read(st.get_noc_addr(page, off), l1_addr, take);
        }
        byte_off += take;
        l1_addr += take;
        len -= take;
    }
}
}  // namespace

void kernel_main() {
    constexpr auto desc_args = TensorAccessorArgs<0>();
    constexpr auto stage_args = TensorAccessorArgs<decltype(desc_args)::next_compile_time_args_offset()>();
    const uint32_t plan_addr = carg(0);
    const uint32_t stage_addr = carg(1);
    const uint32_t n_recs = carg(2);
    const uint32_t mode = carg(3);  // 0 = pack (plane -> stage), 1 = unpack (stage -> plane)
    const uint32_t gx = carg(4);
    const uint32_t ncores = carg(5);
    const uint32_t cid = get_absolute_logical_y() * gx + get_absolute_logical_x();
    if (cid >= ncores) return;

    const auto plan = TensorAccessor(desc_args, plan_addr, 64u);
    const auto stage = TensorAccessor(stage_args, stage_addr, 4096u);
    const uint32_t base = get_write_ptr(0);
    auto* hdr = reinterpret_cast<volatile uint32_t*>(base);
    auto* info = reinterpret_cast<volatile uint32_t*>(base + 64u);
    const uint32_t row_buf = base + 128u;

    noc_async_read(plan.get_noc_addr(0), base, 64u);
    noc_async_read_barrier();
#ifdef ARCH_BLACKHOLE
    invalidate_l1_cache();
#endif
    const uint32_t slot = hdr[0];

    for (uint32_t i = 0; i < n_recs; ++i) {
        noc_async_read(plan.get_noc_addr(2u + i), base + 64u, 64u);
        noc_async_read_barrier();
#ifdef ARCH_BLACKHOLE
        invalidate_l1_cache();
#endif
        const uint32_t plane_addr = info[0];
        const uint32_t bytes = info[1];
        const uint32_t stride = info[2];
        const uint32_t row_start = info[3];
        const uint32_t row_count = info[4];
        const uint32_t stage_base = info[5];
        const auto mem = TensorAccessor(desc_args, plane_addr, bytes);
#ifdef RAPIDTT_PAGED_KV
        const bool phys_mode = info[6] != 0u;
        if (phys_mode) {
            const uint32_t rows = info[7];
            if (stride || !rows || row_start / rows >= RAPIDTT_KV_PHYS_PAGES ||
                row_count > rows - row_start % rows) continue;
        } else if (!stride) continue;
        const uint32_t slot_base = phys_mode ? row_start : slot * stride + row_start;
#else
        const uint32_t slot_base = slot * stride + row_start;
#endif
        for (uint32_t r = cid; r < row_count; r += ncores) {
            const uint32_t p_row = slot_base + r;
            const uint32_t s_off = stage_base + r * bytes;
            if (mode == 0u) {
                noc_async_read(mem.get_noc_addr(p_row), row_buf, bytes);
                noc_async_read_barrier();
                stage_rw(stage, s_off, row_buf, bytes, true);
                noc_async_write_barrier();
            } else {
                stage_rw(stage, s_off, row_buf, bytes, false);
                noc_async_read_barrier();
                noc_async_write(row_buf, mem.get_noc_addr(p_row), bytes);
                noc_async_write_barrier();
            }
        }
    }
}
"""


@dataclass(frozen=True)
class ChunkRec:
    card: int
    key: str
    page_bytes: int
    stride: int
    row_start: int
    row_count: int
    stage_off: int
    logical_page: int = -1
    sub_row: int = 0


@dataclass(frozen=True)
class ChunkPlan:
    records: tuple[ChunkRec, ...]
    byte_len: int


def _kernel_path() -> tuple[str, str]:
    digest = hashlib.sha256(KV_PACK_IO_SRC.encode('utf-8')).hexdigest()
    rev = '0x' + digest[:8]
    path = Path(tempfile.gettempdir()) / f'rapidtt_kv_offload_io_{digest[:12]}.cpp'
    if not path.exists():
        tmp = path.with_suffix(f'.tmp.{os.getpid()}')
        tmp.write_text(KV_PACK_IO_SRC, encoding='utf-8')
        os.replace(tmp, path)
    return str(path), rev


def _align64(n: int) -> int:
    return (n + 63) & ~63


def _copies(storage):
    """(card, name, buffer) of one copy of every plane, by name, from the first card that has it."""
    seen = {}
    for card, pages in enumerate(storage.pages):
        mine = planes(pages)
        for name in sorted(mine.keys() - seen.keys()):
            seen[name] = card, name, mine[name]
    return seen.values()


def _slot_region(storage, n, card, name, buf):
    """The region of a plane at a fixed stride per slot, if the next step may read any of it."""
    stride, live = live_rows(name, buf, storage.slots, n)
    return [(card, name, buf, stride, 0, live, -1)] if live else []


def estimate_bytes(storage, n: int) -> tuple[int, bool]:
    """Exact packed byte length (64 B aligned per record) and ``has_partial`` for ``n`` committed tokens."""
    return (0, False) if storage is None or n <= 0 else plan_chunks(storage, n)[1:]


def plan_chunks(storage, n: int, stage_bytes: int = DEFAULT_STAGE_MIB << 20) -> tuple[list[ChunkPlan], int, bool]:
    """Pack all live planes of a static layout into bounded ``<= stage_bytes`` chunk descriptors."""
    if kv_plan.PAGED_KV:
        raise ValueError('paged prefixes need physical page IDs, not a per-slot stride')
    return _chunk_regions([r for copy in _copies(storage) for r in _slot_region(storage, n, *copy)], stage_bytes)


def _validate_pages(storage, pages):
    pool = getattr(storage, 'paged_kv', None)
    if len(set(pages)) != len(pages) or any(
            type(pg) is not int or pg < 0 or (pool is not None and pg >= pool.total_pages) for pg in pages):
        raise ValueError('invalid physical KV page list')


def plan_chunks_paged(storage, n, phys_pages, stage_bytes=DEFAULT_STAGE_MIB << 20):
    """One host copy per plane. Rings use the slot, global/tiles use absolute DRAM rows."""
    if n < 0:
        raise ValueError('invalid token count')
    need = (n + PAGE_TOKENS - 1) // PAGE_TOKENS
    if len(phys_pages) < need:
        raise ValueError('insufficient physical KV pages')
    pages = phys_pages[:need]
    _validate_pages(storage, pages)
    regions = []
    for card, key, buf in _copies(storage):
        if key not in PAGE_ROWS:
            regions += _slot_region(storage, n, card, key, buf)
            continue
        rows, total = PAGE_ROWS[key], STATE[key].live(n)
        capacity = int(buf.shape[0])
        pool = getattr(storage, 'paged_kv', None)
        if (capacity % rows or (pool is not None and capacity != rows * pool.total_pages)
                or any(pg >= capacity // rows for pg in pages)):
            raise ValueError(f'invalid physical page or plane size for {key}')
        for lp, pg in enumerate(pages):
            live = min(rows, total - lp * rows)
            if live > 0:
                regions.append((card, key, buf, 0, pg * rows, live, lp))
    return _chunk_regions(regions, stage_bytes)


def _check_boundary(storage, n, *slots):
    if type(n) is not int or n <= 0 or n % BLOCK_TOKENS:
        raise ValueError('KV boundary must be a positive multiple of 4096')
    if any(type(sl) is not int or not 0 <= sl < storage.slots for sl in slots):
        raise ValueError('invalid boundary slot')


def collect_boundary_records(storage, n):
    """One host copy of what each slot has for itself. Global KV and tiles remain pinned in GDDR."""
    _check_boundary(storage, n)
    regions = [r for card, key, buf in _copies(storage) if key not in PAGE_ROWS
               for r in _slot_region(storage, n, card, key, buf)]
    return regions, sum(_align64(live * int(buf.buffer_page_size())) for _, _, buf, _, _, live, _ in regions)


def plan_boundary_chunks(storage, n, stage_bytes=DEFAULT_STAGE_MIB << 20):
    """Same plan format as plan_chunks_paged. No record is unfinished at a page boundary, so there are no carries."""
    regions, _ = collect_boundary_records(storage, n)
    return _chunk_regions(regions, stage_bytes)


def copy_boundary_on_device(model, src_slot, dst_slot, n):
    """Fork only slot-local rings from a source whose high-water mark was checked by the driver."""
    storage = model.storage
    _check_boundary(storage, n, src_slot, dst_slot)
    if src_slot == dst_slot:
        raise ValueError('a boundary copy requires distinct slots')
    draft = getattr(model, 'draft', None)
    ds = getattr(draft, 'storage', None)
    if ds is not None and ds.slots != storage.slots:
        raise ValueError('draft and target KV slot counts differ')
    for card, pages in enumerate(storage.pages):
        records = fork_records(slot_planes(pages), storage.slots, n)
        if records:
            run_fork(storage, card, records, src_slot, dst_slot, f'attn.window.{LAYOUT.layers(storage.rank)[0]}')
    if ds is not None:
        records = fork_records(slot_planes(ds.pages[HUB]), ds.slots, n)
        if records:
            run_fork(ds, HUB, records, src_slot, dst_slot, 'draft.kv.0')
    if hasattr(draft, 'invalidate_ring'):
        draft.invalidate_ring()


def _chunk_regions(regions, stage_bytes):
    has_partial = any(r[1] in CARRIES for r in regions)
    if stage_bytes < STAGE_PAGE_BYTES or stage_bytes % STAGE_PAGE_BYTES:
        raise ValueError(f'stage_bytes must be a positive multiple of {STAGE_PAGE_BYTES}')
    chunks: list[ChunkPlan] = []
    cur: list[ChunkRec] = []
    cur_off = 0
    total = 0

    def flush():
        nonlocal cur, cur_off
        if cur:
            chunks.append(ChunkPlan(tuple(cur), cur_off))
            cur = []
            cur_off = 0

    for card, key, buf, stride, base, live, lp in regions:
        pb = int(buf.buffer_page_size())
        if pb <= 0 or pb > STAGE_PAGE_BYTES or pb % 64:
            raise ValueError(f'unsupported KV page size {pb} for {key}')
        row_start = 0
        rem = live
        while rem > 0:
            room = stage_bytes - cur_off
            if room < pb or len(cur) >= MAX_RECS_PER_CHUNK:
                flush()
                room = stage_bytes
            take = min(rem, room // pb)
            if take <= 0:
                raise ValueError(f'stage_bytes {stage_bytes} too small for plane {key} page {pb}')
            cur.append(ChunkRec(card, key, pb, stride, base + row_start, take, cur_off,
                                lp, row_start if lp >= 0 else 0))
            seg_bytes = _align64(take * pb)
            cur_off += seg_bytes
            total += seg_bytes
            row_start += take
            rem -= take
    flush()
    return chunks, total, has_partial


def _writable_host_pair(tt, shape):
    from .weight_stream import host_u32
    pair = []
    for _ in range(2):
        arr = np.zeros(shape, np.uint32)
        tensor = host_u32(tt, arr)
        if tensor is arr:
            return None
        view = tensor.to_numpy() if hasattr(tensor, 'to_numpy') else None
        if (view is None or not view.flags.writeable or not view.flags.c_contiguous
                or view.dtype != np.uint32 or view.shape != arr.shape
                or not np.shares_memory(view, tensor.to_numpy())):
            return None
        pair.append((view, tensor))
    return [pair, 0]


def _pick_stage_bytes(storage) -> int:
    mib = DEFAULT_STAGE_MIB
    dev = getattr(storage, 'dev', None)
    tt = getattr(dev, 'tt', None)
    cards = getattr(dev, 'cards', ()) or ()
    if tt is not None and hasattr(tt, 'get_memory_view') and hasattr(tt, 'BufferType') and cards:
        try:
            rooms = []
            for card in cards:
                mv = tt.get_memory_view(card, tt.BufferType.DRAM)
                rooms.append(int(mv.largest_contiguous_bytes_free_per_bank) * int(mv.num_banks))
            min_room = min(rooms) - WORKSPACE_RESERVE
            if min_room < (48 << 20):
                mib = MIN_STAGE_MIB
        except Exception:
            pass
    return mib << 20


class DeviceKVTransfer:
    """Lazy bounded staging-buffer DMA engine wrapping ``kv_pack_io`` on Blackhole TT-NN."""

    def __init__(self, storage):
        self.storage = storage
        self.stage_bytes = 0
        self._cards: dict[int, tuple] = {}  # card -> (dev, stage, desc, desc_host_pair, host_stage_view, host_stage)
        self._kpath: str | None = None
        self._krev: str | None = None

    def include_draft(self, draft):
        # DSpark is seeded into a separate storage on the hub. Invalidation
        # refreshes its peer from that backing ring, so preserve the seed too.
        ds = getattr(draft, 'storage', None)
        if ds is None:
            return
        rings = planes(ds.pages[HUB])
        if rings:
            st = self.storage
            if ds.slots != st.slots:
                raise ValueError('draft and target KV slot counts differ')
            if all(st.pages[HUB].get(key) is buf for key, buf in rings.items()):
                return
            pages = [ChainMap(st.pages[HUB], rings), *st.pages[1:]]
            self.storage = SimpleNamespace(slots=st.slots, pages=pages, dev=st.dev,
                                           paged_kv=getattr(st, 'paged_kv', None))

    def _ensure_card(self, card: int):
        entry = self._cards.get(card)
        if entry is not None:
            return entry
        dev = self.storage.dev
        tt = dev.tt
        device = dev.cards[card]
        if self.stage_bytes == 0:
            self.stage_bytes = _pick_stage_bytes(self.storage)
        stage_pages = self.stage_bytes // STAGE_PAGE_BYTES
        stage = tt.empty([stage_pages, STAGE_PAGE_WORDS], dtype=tt.uint32,
                         layout=tt.ROW_MAJOR_LAYOUT, device=device)
        if int(stage.buffer_page_size()) != STAGE_PAGE_BYTES:
            raise RuntimeError(f'unexpected stage page size {stage.buffer_page_size()}')
        desc = tt.empty([2 + MAX_RECS_PER_CHUNK, 16], dtype=tt.uint32,
                        layout=tt.ROW_MAJOR_LAYOUT, device=device)
        desc_pair = _writable_host_pair(tt, (2 + MAX_RECS_PER_CHUNK, 16))
        stage_pair = _writable_host_pair(tt, (stage_pages, STAGE_PAGE_WORDS))
        if stage_pair is not None:
            host_view, host_stage = stage_pair[0][0]
        else:
            host_view, host_stage = None, None
        entry = (device, stage, desc, desc_pair, host_view, host_stage)
        self._cards[card] = entry
        return entry

    @staticmethod
    def _descriptors(view, recs, slot):
        view[0, 0] = int(slot)
        for i, (buf, rec) in enumerate(recs, 2):
            phys = rec.stride == 0
            if phys != (rec.logical_page >= 0):
                raise ValueError('inconsistent physical KV descriptor')
            rows = PAGE_ROWS[rec.key] if phys else 0
            view[i, :8] = (int(buf.buffer_address()), rec.page_bytes, rec.stride, rec.row_start,
                           rec.row_count, rec.stage_off, int(phys), rows)

    def _launch_op(self, card: int, recs: list[tuple[object, ChunkRec]], slot: int, mode: int):
        tt = self.storage.dev.tt
        device, stage, desc, desc_pair, _, _ = self._ensure_card(card)
        if not recs:
            return
        if self._kpath is None:
            self._kpath, self._krev = _kernel_path()
        n_recs = len(recs)
        if n_recs > MAX_RECS_PER_CHUNK:
            raise ValueError(f'too many KV records in chunk: {n_recs}')
        if desc_pair is not None:
            pair, idx = desc_pair
            desc_pair[1] = 1 - idx
            view, hten = pair[idx]
            view.fill(0)
        else:
            from .weight_stream import host_u32
            view = np.zeros((2 + MAX_RECS_PER_CHUNK, 16), np.uint32)
        self._descriptors(view, recs, slot)
        tt.copy_host_to_device_tensor(hten if desc_pair is not None else host_u32(tt, view), desc)

        grid = device.compute_with_storage_grid_size()
        gx = min(11, int(grid.x))
        gy = min(6, int(grid.y))
        ncores = gx * gy
        cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(gx - 1, gy - 1))])
        ad = tt.TensorAccessorArgs(desc)
        ast = tt.TensorAccessorArgs(stage)
        ad_cra = list(getattr(ad, 'get_common_runtime_args', lambda: [])())
        ast_cra = list(getattr(ast, 'get_common_runtime_args', lambda: [])())
        cta = list(ad.get_compile_time_args()) + list(ast.get_compile_time_args())
        cra = [*ad_cra, *ast_cra, int(desc.buffer_address()), int(stage.buffer_address()),
               n_recs, int(mode), gx, ncores]
        defines = [('GRAPH_REV', self._krev), ('KV_OFFLOAD_CRA_BASE', str(len(ad_cra) + len(ast_cra)))]
        if any(rec.stride == 0 for _, rec in recs):
            defines += [('RAPIDTT_PAGED_KV', '1'), ('RAPIDTT_KV_PHYS_PAGES', str(kv_plan.TOTAL_PHYS_PAGES))]
        k = tt.KernelDescriptor(
            kernel_source=self._kpath,
            core_ranges=cores,
            compile_time_args=cta,
            runtime_args=tt.RuntimeArgs(),
            common_runtime_args=cra,
            config=tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0),
            compiler_include_paths=[str(KERNELS)],
            defines=defines,
        )
        cb = tt.CBDescriptor(4352, cores, [tt.CBFormatDescriptor(0, tt.uint32, 64)])
        tt.generic_op([desc, stage, recs[0][0]], tt.ProgramDescriptor(kernels=[k], cbs=[cb]))

    def estimate_bytes(self, n):
        return estimate_bytes(self.storage, n)[0]

    def paged_size(self, n, phys_pages):
        return plan_chunks_paged(self.storage, n, phys_pages)[1]

    def pack(self, slot: int, n: int) -> tuple[list[ChunkPlan], list[bytes], int, bool]:
        return self._pack(slot, n, None)

    def pack_paged(self, slot, n, phys_pages):
        if not 0 <= slot < self.storage.slots or phys_pages is None:
            raise ValueError('paged KV pack needs a valid slot and physical pages')
        return self._pack(slot, n, phys_pages)

    def _pack(self, slot, n, phys_pages):
        if self.stage_bytes == 0:
            self.stage_bytes = _pick_stage_bytes(self.storage)
        if phys_pages is None:
            chunks, total_bytes, has_partial = plan_chunks(self.storage, n, self.stage_bytes)
        else:
            chunks, total_bytes, has_partial = plan_chunks_paged(self.storage, n, phys_pages,
                                                               stage_bytes=self.stage_bytes)
        return chunks, self._pack_chunks(slot, chunks), total_bytes, has_partial

    def pack_boundary(self, slot, n):
        _check_boundary(self.storage, n, slot)
        if not self.stage_bytes:
            self.stage_bytes = _pick_stage_bytes(self.storage)
        chunks, size, _ = plan_boundary_chunks(self.storage, n, self.stage_bytes)
        return chunks, self._pack_chunks(slot, chunks), size

    def unpack_boundary(self, slot, n, chunks, payloads):
        _check_boundary(self.storage, n, slot)
        if not self.stage_bytes:
            self.stage_bytes = _pick_stage_bytes(self.storage)
        # Reject incomplete plans or a paged descriptor before writing a single device row.
        expected, _, _ = plan_boundary_chunks(self.storage, n, self.stage_bytes)
        if (chunks != expected or len(chunks) != len(payloads)
                or any(len(data) != ch.byte_len for ch, data in zip(chunks, payloads))):
            raise ValueError('invalid boundary snapshot')
        self.unpack(chunks, payloads, slot)

    def _pack_chunks(self, slot, chunks):
        tt = self.storage.dev.tt
        payloads: list[bytes] = []
        pages = self.storage.pages
        for chunk in chunks:
            by_card: dict[int, list[tuple[object, ChunkRec]]] = {}
            for rec in chunk.records:
                by_card.setdefault(rec.card, []).append((pages[rec.card][rec.key], rec))
            # Pack each source card (normally only card 0 — deduplicated across TP4!) into stage and read to host.
            buf_out = bytearray(chunk.byte_len)
            for card, recs in by_card.items():
                device, stage, _, _, host_view, host_stage = self._ensure_card(card)
                self._launch_op(card, recs, slot, mode=0)
                if host_stage is not None:
                    tt.copy_device_to_host_tensor(stage, host_stage, blocking=True)
                    src_u8 = host_view.view(np.uint8).ravel()
                else:
                    src_u8 = stage.cpu().to_numpy().view(np.uint8).ravel()
                for _, rec in recs:
                    end = rec.stage_off + _align64(rec.row_count * rec.page_bytes)
                    buf_out[rec.stage_off:end] = src_u8[rec.stage_off:end].tobytes()
                tt.synchronize_device(device)
            payloads.append(bytes(buf_out))
        return payloads

    def unpack_paged(self, chunks, payloads, dst_slot, dst_phys_pages):
        if not 0 <= dst_slot < self.storage.slots or dst_phys_pages is None:
            raise ValueError('paged KV unpack needs a valid slot and physical pages')
        _validate_pages(self.storage, dst_phys_pages)

        def relocate(rec):
            if rec.logical_page < 0:
                return rec
            rows = PAGE_ROWS[rec.key]
            if rec.logical_page >= len(dst_phys_pages) or rec.sub_row + rec.row_count > rows:
                raise ValueError('incomplete destination KV mapping')
            start = dst_phys_pages[rec.logical_page] * rows + rec.sub_row
            if start + rec.row_count > self.storage.pages[rec.card][rec.key].shape[0]:
                raise ValueError(f'destination page outside {rec.key}')
            return replace(rec, row_start=start)

        # Validate the entire relocation before the first write. Keep cached plans reusable.
        remapped = [ChunkPlan(tuple(map(relocate, ch.records)), ch.byte_len) for ch in chunks]
        self.unpack(remapped, payloads, dst_slot)

    def unpack(self, chunks: list[ChunkPlan], payloads: list[bytes], dst_slot: int):
        from .weight_stream import host_u32
        tt = self.storage.dev.tt
        pages = self.storage.pages
        for chunk, data in zip(chunks, payloads, strict=True):
            data_u8 = np.frombuffer(data, dtype=np.uint8)
            for card, page_map in enumerate(pages):
                recs = [(page_map[rec.key], rec) for rec in chunk.records if rec.key in page_map
                        and (card == rec.card or rec.card == HUB and rec.key not in HUB_ONLY)]
                if not recs:
                    continue
                device, stage, _, _, host_view, host_stage = self._ensure_card(card)
                if host_stage is not None:
                    dst_u8 = host_view.view(np.uint8).ravel()
                    dst_u8[:len(data_u8)] = data_u8
                    tt.copy_host_to_device_tensor(host_stage, stage)
                else:
                    stage_pages = self.stage_bytes // STAGE_PAGE_BYTES
                    tmp = np.zeros((stage_pages, STAGE_PAGE_WORDS), np.uint32)
                    tmp.view(np.uint8).ravel()[:len(data_u8)] = data_u8
                    tt.copy_host_to_device_tensor(host_u32(tt, tmp), stage)
                self._launch_op(card, recs, dst_slot, mode=1)
                tt.synchronize_device(device)

    def close(self):
        self._cards.clear()


class BoundaryStager(DeviceKVTransfer):
    """Lazy, reusable boundary DMA independent of host prefix offload and swap budgets."""

    def __init__(self, storage, draft):
        super().__init__(storage)
        self.include_draft(draft)
