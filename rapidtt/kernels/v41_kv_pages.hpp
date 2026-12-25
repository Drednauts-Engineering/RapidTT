#pragma once
#ifdef RAPIDTT_PAGED_KV
#include <stdint.h>
#ifdef ARCH_BLACKHOLE
#ifdef __riscv
#include "internal/tt-1xx/cache.h"
#endif
#endif

namespace dsa_paged {
constexpr uint32_t PAGE_TOKENS = RAPIDTT_KV_PAGE_TOKENS;
constexpr uint32_t RATIO = RAPIDTT_ATTN_CONTEXT / RAPIDTT_ATTN_PREFIX;
constexpr uint32_t PAGE_KEYS = PAGE_TOKENS / RATIO;
constexpr uint32_t PAGE_SHIFT = PAGE_KEYS == 2048u ? 11u : 12u;
constexpr uint32_t PAGE_MASK = PAGE_KEYS - 1u;
constexpr uint32_t PANEL_PAGE_SHIFT = PAGE_SHIFT - 5u;
constexpr uint32_t PANEL_PAGE_MASK = (1u << PANEL_PAGE_SHIFT) - 1u;
constexpr uint32_t INVALID = 0xffffffffu;
static_assert(PAGE_KEYS == 2048u || PAGE_KEYS == 4096u);
static_assert(RAPIDTT_KV_PHYS_PAGES > 0u);

inline void invalidate() {
#ifdef ARCH_BLACKHOLE
#ifdef __riscv
    invalidate_l1_cache();
#endif
#endif
}

inline void read_metadata(uint64_t src, uint32_t dst, uint32_t bytes) {
#ifndef __riscv
    noc_async_read(src, dst, bytes);
#else
    noc_async_read_one_packet(src, dst, bytes);
#endif
    noc_async_read_barrier();
    invalidate();
}

template <class Mem>
inline uint32_t pt_lookup_one(const Mem& pt_mem, uint32_t slot, uint32_t logical_page, uint32_t tmp_l1_64b) {
    if (slot >= RAPIDTT_SLOTS || logical_page >= 256u) return INVALID;
    read_metadata(pt_mem.get_noc_addr(slot, (logical_page & ~15u) * 4u), tmp_l1_64b, 64u);
    const auto* line = reinterpret_cast<const volatile uint32_t*>(tmp_l1_64b);
    const uint32_t pg = line[logical_page & 15u];
    return pg < RAPIDTT_KV_PHYS_PAGES ? pg : INVALID;
}

template <class Mem>
inline const volatile uint32_t* pt_load_slot(const Mem& pt_mem, uint32_t slot, uint32_t l1_1024b) {
    if (slot >= RAPIDTT_SLOTS) return nullptr;
    read_metadata(pt_mem.get_noc_addr(slot), l1_1024b, 1024u);
    return reinterpret_cast<const volatile uint32_t*>(l1_1024b);
}

// Each data mover owns its buffer for the duration of one kernel invocation.
template <class Mem>
inline const volatile uint32_t* pt_cached(const Mem& mem, uint32_t slot, uint32_t buf, uint32_t& cached_slot) {
    if (slot >= RAPIDTT_SLOTS) return nullptr;
    if (cached_slot != slot) {
        cached_slot = slot;
        return pt_load_slot(mem, slot, buf);
    }
    return reinterpret_cast<const volatile uint32_t*>(buf);
}

inline uint32_t pt_page(const volatile uint32_t* pt, uint32_t logical_key) {
    const uint32_t lp = logical_key >> PAGE_SHIFT;
    if (!pt || lp >= 256u) return INVALID;
    const uint32_t pg = pt[lp];
    return pg < RAPIDTT_KV_PHYS_PAGES ? pg : INVALID;
}

constexpr uint32_t pt_key_row(uint32_t phys_page, uint32_t logical_key) {
    return (phys_page << PAGE_SHIFT) | (logical_key & PAGE_MASK);
}

constexpr uint32_t pt_panel(uint32_t phys_page, uint32_t logical_panel) {
    return (phys_page << PANEL_PAGE_SHIFT) | (logical_panel & PANEL_PAGE_MASK);
}

// Translate once per panel. Missing mappings must still supply the same number of
// tiles to the compute kernel. The caller drains these reads before CB publication.
template <uint32_t first, uint32_t step, class Mem>
inline void read_tiles(const Mem& keys, const volatile uint32_t* pt, uint32_t key, uint32_t dst) {
    const uint32_t pg = pt_page(pt, key);
    if (pg < RAPIDTT_KV_PHYS_PAGES) {
        const uint32_t base = pt_panel(pg, key >> 5) << 2;
        for (uint32_t t = first; t < 4u; t += step)
            noc_async_read(keys.get_noc_addr(base + t), dst + t * 1088u, 1088u);
    } else {
        static_assert(MEM_ZEROS_SIZE >= 512);
        const auto zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t t = first; t < 4u; t += step) {
            const uint32_t out = dst + t * 1088u;
            noc_async_read(zeros, out, 512u);
            noc_async_read(zeros, out + 512u, 512u);
            noc_async_read(zeros, out + 1024u, 64u);
        }
    }
}
}  // namespace dsa_paged
#endif
