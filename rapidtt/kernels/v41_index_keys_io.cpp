#include "v41_graph.hpp"
#ifdef RAPIDTT_PAGED_KV
#include "v41_kv_pages.hpp"
#endif

#ifndef __riscv
#ifndef noc_async_read_one_packet
#define noc_async_read_one_packet noc_async_read
#endif
#ifndef noc_async_write_one_packet
#define noc_async_write_one_packet noc_async_write
#endif
#endif

void kernel_main() {
    constexpr uint32_t batch = RAPIDTT_KEY_BATCH, capacity = RAPIDTT_ATTN_PREFIX;
    constexpr uint32_t ratio = RAPIDTT_ATTN_CONTEXT / capacity;
    constexpr uint32_t input = batch ? 1 : 0;  // seed has no control tensor
    const auto keys = graph_mem(input, 512);
#ifdef RAPIDTT_KVFMT
    // kv_formats: one BFP8_b tile (1088 B) per 32 keys x 32 dims; MXFP4 keys are exact in it.
    constexpr uint32_t tile_bytes = 1088, per_panel = 4;
#else
    constexpr uint32_t tile_bytes = 2048, per_panel = 8;
#endif
    const auto packed = graph_mem(input + 1, tile_bytes);
#ifdef RAPIDTT_PAGED_KV
    static_assert(batch != 0, "paged tiles require controls");
    // A mixed run may end in the next physical page. Its last row owns both
    // touched panels, even when a single slot contributes more than eight rows.
    [[maybe_unused]] constexpr uint32_t max_keys = (batch + ratio - 1u) / ratio;
    const auto pt_mem = graph_mem(input + 2, 1024);
    auto tile_page = [&](uint32_t slot, uint32_t panel, uint32_t depth) {
        // CB10 is private to NCRISC. CB8 still holds all five handoff words.
        const uint32_t pg = dsa_paged::pt_lookup_one(
            pt_mem, slot, panel >> dsa_paged::PANEL_PAGE_SHIFT, get_write_ptr(10));
        return pg < RAPIDTT_KV_PHYS_PAGES ? dsa_paged::pt_panel(pg, panel) * per_panel + depth + 1u : 0u;
    };
#endif
    static_assert(MEM_ZEROS_SIZE >= 128);
#ifdef RAPIDTT_SLOT_CONTEXT
    // The keys of slot k are the entries [k*stride, (k+1)*stride) of the plane of tiles, its rows of the ring [k*RING, ..).
    constexpr uint32_t stride = uint32_t(uint64_t(RAPIDTT_SLOT_CONTEXT)*capacity/RAPIDTT_ATTN_CONTEXT);
    static_assert(stride % 32 == 0);
#endif
#ifdef RAPIDTT_DUAL_NOC
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    if constexpr (GRAPH_SIDE == 0) {
        for (uint32_t task = graph_first(); task < graph_tasks(); task += graph_stride()) {
            cb_reserve_back(8, 1);
            cb_reserve_back(9, 1);
            auto* meta = reinterpret_cast<volatile uint32_t*>(get_write_ptr(8));
            uint32_t first = 0, visible = capacity, panel_task = task;
            uint32_t slot = 0;
#if defined(RAPIDTT_SLOT_CONTEXT) && RAPIDTT_SLOTS > 1
            static_assert(batch != 0 && batch <= 32);
            {
                const uint32_t q = task >> 3;
                panel_task = task & 7u;
                noc_async_read_one_packet(graph_mem(0, 1024).get_noc_addr(q), get_write_ptr(8), 64);
                noc_async_read_barrier();
#ifdef RAPIDTT_PAGED_KV
                dsa_paged::invalidate();
#endif
                const uint32_t pos = meta[0];
                slot = meta[1];
                const bool last = pos < RAPIDTT_SLOT_CONTEXT && slot < RAPIDTT_SLOTS && !meta[3];
                visible = last ? (pos + 1u) / ratio : 0u;
#ifdef RAPIDTT_PAGED_KV
                first = visible > max_keys ? visible - max_keys : 0u;
#else
                first = visible > 8u ? visible - 8u : 0u;
#endif
            }
#else
            if constexpr (batch != 0) {
                noc_async_read_one_packet(graph_mem(0, 1024).get_noc_addr(0), get_write_ptr(8), 64);
                noc_async_read_barrier();
#ifdef RAPIDTT_PAGED_KV
                dsa_paged::invalidate();
#endif
                const uint32_t pos = meta[0];
                first = pos / ratio;
#ifdef RAPIDTT_SLOT_CONTEXT
                visible = !meta[1] && pos <= RAPIDTT_SLOT_CONTEXT - batch ? (pos + batch) / ratio : 0u;
#else
                visible = !meta[1] && pos <= RAPIDTT_ATTN_CONTEXT - batch ? (pos + batch) / ratio : 0u;
#endif
            }
#endif
            const uint32_t panel = (first >> 5) + (panel_task >> 2), depth = panel_task & 3u;
#ifdef RAPIDTT_PAGED_KV
            const uint32_t page = first < visible && (panel << 5) < visible ? tile_page(slot, panel, depth) : 0u;
#elif defined(RAPIDTT_SLOT_CONTEXT)
            const uint32_t page = first < visible && (panel << 5) < visible ?
                (slot * (stride >> 5) + panel) * per_panel + depth + 1u : 0u;
#else
            const uint32_t page = first < visible && (panel << 5) < visible ? panel * per_panel + depth + 1u : 0u;
#endif
            meta[0] = page;
            meta[1] = panel;
            meta[2] = depth;
            meta[3] = visible;
            meta[4] = slot;
            *reinterpret_cast<volatile uint32_t*>(get_write_ptr(9)) = page;
            settle(get_write_ptr(9));
            cb_push_back(8, 1);
            cb_push_back(9, 1);
            if (!page) continue;

            // NCRISC (NoC0) reads upper two faces (r = 0..15 -> dst + r*64 and +1024).
            cb_reserve_back(0, 1);
            const uint32_t dst = get_write_ptr(0);
            const uint32_t base_row = panel << 5;
            const uint32_t col_off = depth * 128u;
            for (uint32_t r = 0; r < 16; ++r) {
                const uint32_t row = base_row + r;
#ifdef RAPIDTT_KEY_RING
                static_assert(batch != 0 && RAPIDTT_KEY_RING >= 64 && !(RAPIDTT_KEY_RING & (RAPIDTT_KEY_RING-1)));
#ifdef RAPIDTT_SLOT_CONTEXT
                const uint32_t at = slot * RAPIDTT_KEY_RING + (row & (RAPIDTT_KEY_RING - 1u));
#else
                const uint32_t at = row & (RAPIDTT_KEY_RING - 1u);
#endif
#elif defined(RAPIDTT_SLOT_CONTEXT)
                const uint32_t at = slot * stride + row;
#else
                const uint32_t at = row;
#endif
                const uint64_t src = row < visible ? keys.get_noc_addr(at, col_off) : zeros;
                const uint32_t line = dst + r * 64u;
                noc_async_read_one_packet(src, line, 64);
                noc_async_read_one_packet(src + 64u, line + 1024u, 64);
            }
            noc_async_read_barrier();
            cb_push_back(0, 1);
        }
    } else {
        auto prime = [&](uint32_t& out_page) -> bool {
            cb_wait_front(8, 1);
#ifdef RAPIDTT_PAGED_KV
            dsa_paged::invalidate();
#else
            invalidate_l1_cache();
#endif
            const auto* meta = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(8));
            const uint32_t page = meta[0], panel = meta[1], depth = meta[2], visible = meta[3];
            const uint32_t slot = meta[4];
            cb_pop_front(8, 1);
            out_page = page;
            if (!page) return false;
            // BRISC (NoC1) reads lower two faces (r = 16..31 -> dst + 2048 + (r-16)*64 and +1024).
            cb_reserve_back(1, 1);
            const uint32_t dst = get_write_ptr(1) + 2048u;
            const uint32_t base_row = (panel << 5) + 16u;
            const uint32_t col_off = depth * 128u;
            for (uint32_t r = 0; r < 16; ++r) {
                const uint32_t row = base_row + r;
#ifdef RAPIDTT_KEY_RING
                static_assert(batch != 0 && RAPIDTT_KEY_RING >= 64 && !(RAPIDTT_KEY_RING & (RAPIDTT_KEY_RING-1)));
#ifdef RAPIDTT_SLOT_CONTEXT
                const uint32_t at = slot * RAPIDTT_KEY_RING + (row & (RAPIDTT_KEY_RING - 1u));
#else
                const uint32_t at = row & (RAPIDTT_KEY_RING - 1u);
#endif
#elif defined(RAPIDTT_SLOT_CONTEXT)
                const uint32_t at = slot * stride + row;
#else
                const uint32_t at = row;
#endif
                const uint64_t src = row < visible ? keys.get_noc_addr(at, col_off) : zeros;
                const uint32_t line = dst + r * 64u;
                noc_async_read_one_packet(src, line, 64);
                noc_async_read_one_packet(src + 64u, line + 1024u, 64);
            }
            noc_async_read_barrier();
            cb_push_back(1, 1);
            return true;
        };
        const uint32_t first = graph_first(), limit = graph_tasks(), stride = graph_stride();
        if (first < limit) {
            uint32_t page = 0;
            bool live = prime(page);
            for (uint32_t task = first; task < limit; task += stride) {
                const uint32_t next = task + stride;
                uint32_t next_page = 0;
                const bool next_live = next < limit ? prime(next_page) : false;
                if (live) {
#ifdef RAPIDTT_KVFMT
                    cb_wait_front(16, 1);
                    noc_async_write_one_packet(get_read_ptr(16), packed.get_noc_addr(page - 1u), tile_bytes);
                    noc_async_write_barrier();
                    cb_pop_front(16, 1);
#else
                    cb_wait_front(16, 2);
                    const uint32_t src = get_read_ptr(16);
                    noc_async_write_one_packet(src, packed.get_noc_addr(page - 1u), 2048);
                    noc_async_write_one_packet(src + 2048u, packed.get_noc_addr(page - 1u + 4u), 2048);
                    noc_async_write_barrier();
                    cb_pop_front(16, 2);
#endif
                }
                page = next_page;
                live = next_live;
            }
        }
    }
    return;
#endif

    // Cache [first, visible) once per core for batched refreshes (same controls for all tasks).
    uint32_t cached_first = 0u, cached_visible = capacity;
#if !defined(RAPIDTT_PAGED_KV) || RAPIDTT_SLOTS <= 1 || defined(RAPIDTT_KEY_CONTIG)
#ifdef RAPIDTT_KEY_CONTIG
    [[maybe_unused]] uint32_t cached_slot = 0u;
#endif
    bool have_range = (batch == 0u);
#endif

    for (uint32_t task = graph_first(); task < graph_tasks(); task += graph_stride()) {
        if constexpr (GRAPH_SIDE == 0) {
            cb_reserve_back(8, 1);
            cb_reserve_back(9, 1);
            auto* meta = reinterpret_cast<volatile uint32_t*>(get_write_ptr(8));
            uint32_t panel_task = task;
            [[maybe_unused]] uint32_t slot = 0;
#if defined(RAPIDTT_SLOT_CONTEXT) && RAPIDTT_SLOTS > 1 && !defined(RAPIDTT_KEY_CONTIG)
            static_assert(batch != 0 && batch <= 32);
            {
                const uint32_t q = task/8;
                panel_task = task%8;
                noc_async_read(graph_mem(0, 1024).get_noc_addr(q), get_write_ptr(8), 64);
                noc_async_read_barrier();
#ifdef RAPIDTT_PAGED_KV
                dsa_paged::invalidate();
#endif
                const uint32_t pos = meta[0];
                slot = meta[1];
                const bool last = pos < RAPIDTT_SLOT_CONTEXT && slot < RAPIDTT_SLOTS && !meta[3];
                cached_visible = last ? (pos+1)/ratio : 0;
#ifdef RAPIDTT_PAGED_KV
                cached_first = cached_visible > max_keys ? cached_visible - max_keys : 0u;
#else
                cached_first = cached_visible > 8 ? cached_visible-8 : 0;
#endif
            }
#else
            if constexpr (batch != 0) {
                if (!have_range) {
                    const auto ctrl = graph_mem(0, 1024);
                    noc_async_read(ctrl.get_noc_addr(0), get_write_ptr(8), 64);
                    noc_async_read_barrier();
#ifdef RAPIDTT_PAGED_KV
                    dsa_paged::invalidate();
#endif
                    const uint32_t pos = meta[0];
                    const uint32_t s = meta[1];
                    cached_first = pos / ratio;
#ifdef RAPIDTT_SLOT_CONTEXT
                    constexpr uint32_t max_pos = RAPIDTT_SLOT_CONTEXT;
#else
                    constexpr uint32_t max_pos = RAPIDTT_ATTN_CONTEXT;
#endif
#ifdef RAPIDTT_KEY_CONTIG
                    cached_slot = s;
                    if (s < RAPIDTT_SLOTS && pos < max_pos) {
#else
                    if (!s && pos < max_pos) {
#endif
                        if constexpr (batch <= 32u) {
                            cached_visible = (pos <= max_pos - batch) ? (pos + batch) / ratio : 0u;
                        } else {
                            // Fast path: check last row in batch first (1 read on full blocks).
                            noc_async_read(ctrl.get_noc_addr(batch - 1u), get_write_ptr(8), 64);
                            noc_async_read_barrier();
#ifdef RAPIDTT_PAGED_KV
                            dsa_paged::invalidate();
#endif
                            uint32_t valid_n = batch;
#ifdef RAPIDTT_PAGED_KV
                            if (meta[1] != s || meta[0] >= max_pos) {
#else
                            if (meta[1] || meta[0] >= max_pos) {
#endif
                                // Masked tail block: binary search exact valid prefix count in [1..batch-1].
                                uint32_t lo = 1u, hi = batch - 1u;
                                while (lo < hi) {
                                    const uint32_t mid = (lo + hi) >> 1u;
                                    noc_async_read(ctrl.get_noc_addr(mid), get_write_ptr(8), 64);
                                    noc_async_read_barrier();
#ifdef RAPIDTT_PAGED_KV
                                    dsa_paged::invalidate();
#endif
#ifdef RAPIDTT_PAGED_KV
                                    if (meta[1] == s && meta[0] < max_pos) lo = mid + 1u;
#else
                                    if (!meta[1] && meta[0] < max_pos) lo = mid + 1u;
#endif
                                    else hi = mid;
                                }
                                valid_n = lo;
                            }
                            cached_visible = (pos <= max_pos - valid_n) ? (pos + valid_n) / ratio : 0u;
                        }
                    } else {
                        cached_visible = 0u;
                    }
                    have_range = true;
                }
#ifdef RAPIDTT_KEY_CONTIG
                slot = cached_slot;
#endif
            }
#endif
            const uint32_t first = cached_first, visible = cached_visible;
            const uint32_t panel = first / 32u + panel_task / 4u, depth = panel_task % 4u;
#ifdef RAPIDTT_PAGED_KV
            const uint32_t page = first < visible && panel * 32u < visible ? tile_page(slot, panel, depth) : 0u;
#elif defined(RAPIDTT_SLOT_CONTEXT)
            const uint32_t page = first < visible && panel * 32u < visible ?
                (slot * (stride / 32u) + panel) * per_panel + depth + 1u : 0u;
#else
            const uint32_t page = first < visible && panel * 32u < visible ? panel * per_panel + depth + 1u : 0u;
#endif
            meta[0] = page;
            *reinterpret_cast<volatile uint32_t*>(get_write_ptr(9)) = page;
            settle(get_write_ptr(9));
            cb_push_back(8, 1);
            cb_push_back(9, 1);
            if (!page) continue;

            // Gather the FP32 tile directly in four 16x16 faces. Never read
            // stale keys beyond the group's visible prefix, even on replay.
            cb_reserve_back(0, 1);
            const uint32_t dst = get_write_ptr(0);
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t row = panel * 32u + r;
#ifdef RAPIDTT_KEY_RING
                static_assert(batch != 0 && RAPIDTT_KEY_RING >= 64 && !(RAPIDTT_KEY_RING & (RAPIDTT_KEY_RING - 1)));
#ifdef RAPIDTT_SLOT_CONTEXT
                const uint32_t at = slot * RAPIDTT_KEY_RING + (row & (RAPIDTT_KEY_RING - 1u));
#else
                const uint32_t at = row & (RAPIDTT_KEY_RING - 1u);
#endif
#elif defined(RAPIDTT_SLOT_CONTEXT)
                const uint32_t at = slot * stride + row;
#else
                const uint32_t at = row;
#endif
                const auto src = row < visible ? keys.get_noc_addr(at, depth * 128u) : get_noc_addr(MEM_ZEROS_BASE);
                const uint32_t line = dst + (r / 16u) * 2048u + (r % 16u) * 64u;
                noc_async_read(src, line, 64);
                noc_async_read(src + 64u, line + 1024u, 64);
            }
            noc_async_read_barrier();
            cb_push_back(0, 1);
        } else {
            cb_wait_front(8, 1);
#ifdef RAPIDTT_PAGED_KV
            dsa_paged::invalidate();
#endif
            const uint32_t page = *reinterpret_cast<const volatile uint32_t*>(get_read_ptr(8));
            cb_pop_front(8, 1);
            if (!page) continue;
#ifdef RAPIDTT_KVFMT
            cb_wait_front(16, 1);
            noc_async_write(get_read_ptr(16), packed.get_noc_addr(page - 1u), tile_bytes);
            noc_async_write_barrier();
            cb_pop_front(16, 1);
#else
            cb_wait_front(16, 2);
            const uint32_t src = get_read_ptr(16);
            noc_async_write(src, packed.get_noc_addr(page - 1u), 2048);
            noc_async_write(src + 2048u, packed.get_noc_addr(page - 1u + 4u), 2048);
            noc_async_write_barrier();
            cb_pop_front(16, 2);
#endif
        }
    }
}
