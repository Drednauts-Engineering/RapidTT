#include "v41_graph.hpp"
#ifdef RAPIDTT_PAGED_KV
#include "v41_kv_pages.hpp"
#endif
#include "v41_attention_rope.hpp"
#ifdef RAPIDTT_ATT_L1
#include "v41_attention_slab.hpp"
#endif

#ifndef __riscv
#ifndef noc_async_read_one_packet
#define noc_async_read_one_packet noc_async_read
#endif
#ifndef noc_async_write_one_packet
#define noc_async_write_one_packet noc_async_write
#endif
#endif

// kv_formats: gather sixteen records of one query per task. Codes of entry e go to
// words 64e of a uint32 tile and its BF16 scale image to band e (face e/4,
// rows 4(e%4)..) of a BF16 tile, so DST lanes line up for the SFPU decode.
// Missing entries (past the visible prefix, or invalid IDs) are zero.
void kernel_main() {
    constexpr uint32_t capacity = RAPIDTT_ATTN_PREFIX;
    const auto ctrl = graph_mem(0, 1024);
    const auto records = graph_mem(1, 384);
    const auto selected = graph_mem(2, 2048);
#ifdef RAPIDTT_ATT_L1
    // Zero-division exact dsa_l1::decoded address (idx < 6*512 = 3072 <= 4095).
    auto row = [](uint32_t idx) -> uint64_t {
        const uint32_t pg = (idx * 9533u) >> 20;
        const uint32_t w = idx - pg * 110u;
        const uint32_t y = (w * 5958u) >> 16;
        const uint32_t x = w - y * 11u;
        const auto c = get_virtual_coord_from_worker_logical_coord(x, y);
        return get_noc_addr(c.x, c.y, graph_arg(3) + dsa_l1::decoded * dsa_l1::page + pg * 2048u);
    };
#else
    const auto rows = graph_mem(3, 2048);
    auto row = [&](uint32_t i) { return rows.get_noc_addr(i); };
#endif
#ifdef RAPIDTT_PAGED_KV
    static_assert(capacity * dsa_paged::RATIO == RAPIDTT_ATTN_CONTEXT);
    const auto pt_mem = graph_mem(4, 1024);
    const uint32_t slots = graph_arg(5);
    uint32_t cached_slot = dsa_paged::INVALID;
    auto slot_table = [&](uint32_t slot) {
        return dsa_paged::pt_cached(pt_mem, slot, get_write_ptr(12 + GRAPH_SIDE), cached_slot);
    };
    auto read_record = [&](const volatile uint32_t* pt, uint32_t id, bool valid, uint32_t code, uint32_t scale) {
        const uint32_t pg = valid ? dsa_paged::pt_page(pt, id) : dsa_paged::INVALID;
        if (pg < RAPIDTT_KV_PHYS_PAGES) {
            const uint32_t rec = dsa_paged::pt_key_row(pg, id);
            noc_async_read_one_packet(records.get_noc_addr(rec), code, 256);
            noc_async_read_one_packet(records.get_noc_addr(rec, 256), scale, 128);
        } else {
            const auto zero = get_noc_addr(MEM_ZEROS_BASE);
            noc_async_read_one_packet(zero, code, 256);
            noc_async_read_one_packet(zero, scale, 128);
        }
    };
#else
    const uint32_t slots = graph_arg(4);
#endif
    static_assert(MEM_ZEROS_SIZE >= 256);
#ifdef RAPIDTT_DUAL_NOC
#ifndef RAPIDTT_PAGED_KV
    const auto zeros = get_noc_addr(MEM_ZEROS_BASE);
#endif
    const uint32_t batch = graph_tasks() >> 5;
    // Time-major task mapping (r = task % batch, j0 = (task / batch) * 16):
    // balances partial prefixes across all 110 cores (visible <= 288 -> max 1 live task/core).
    auto task_rj = [&](uint32_t t, uint32_t& r, uint32_t& j0) {
        if (batch == 6u) {
            const uint32_t q = (t * 10923u) >> 16;
            r = t - q * 6u;
            j0 = q << 4;
        } else {
            r = t % batch;
            j0 = (t / batch) << 4;
        }
    };
    if constexpr (GRAPH_SIDE == 0) {
        for (uint32_t task = graph_first(); task < graph_tasks(); task += graph_stride()) {
            uint32_t r, j0;
            task_rj(task, r, j0);
            cb_reserve_back(8, 1);
            cb_reserve_back(9, 1);
            const uint32_t meta_addr = get_write_ptr(8);
            auto* meta = reinterpret_cast<volatile uint32_t*>(meta_addr);
            noc_async_read_one_packet(ctrl.get_noc_addr(r), meta_addr, 64);
            noc_async_read_barrier();
#ifdef RAPIDTT_PAGED_KV
            dsa_paged::invalidate();
#endif
            const uint32_t pos = meta[0], slot = meta[1], hole = meta[4];
#ifdef RAPIDTT_SLOT_CONTEXT
            const bool valid = pos < RAPIDTT_SLOT_CONTEXT && slot < slots && hole <= pos && hole < 32;
            const uint32_t first = slot * uint32_t(uint64_t(RAPIDTT_SLOT_CONTEXT) * capacity / attn::context);
#else
            const bool valid = pos < attn::context && slot < slots && hole <= pos && hole < 32;
            const uint32_t first = slot * capacity;
#endif
            const uint32_t stored = valid ? attn::visible(pos) : 0;
            const uint32_t visible = valid ? attn::visible(pos-hole) : 0;
            const uint32_t own = hole && valid && stored != attn::visible(pos-1) ? stored : 0;
            const uint32_t n = visible > 512 ? 512 : visible;
            const uint32_t live = j0 < n ? 1 : 0;
            const bool sparse = visible > 512;
            uint32_t even_ids[8];
            if (live && sparse) {
                noc_async_read_one_packet(selected.get_noc_addr(r, j0*4), meta_addr + 64, 64);
                noc_async_read_barrier();
#ifdef RAPIDTT_PAGED_KV
                dsa_paged::invalidate();
#endif
                for (uint32_t k = 0; k < 8; ++k) even_ids[k] = meta[16 + 2*k];
            }
            meta[0] = live;
            meta[1] = sparse ? 1u : 0u;
            meta[2] = first;
            meta[3] = stored;
            meta[4] = visible;
            meta[5] = own;
            meta[6] = n;
#ifdef RAPIDTT_PAGED_KV
            meta[7] = slot;
#endif
            *reinterpret_cast<volatile uint32_t*>(get_write_ptr(9)) = live;
            settle(get_write_ptr(9));
            cb_push_back(8, 1);
            cb_push_back(9, 1);
            if (!live) continue;

#ifdef RAPIDTT_PAGED_KV
            const auto* pt = slot_table(slot);
#endif
            cb_reserve_back(0, 1);
            cb_reserve_back(1, 1);
            const uint32_t codes = get_write_ptr(0), image = get_write_ptr(1);
            for (uint32_t k = 0; k < 8; ++k) {
                const uint32_t e = 2*k, j = j0+e;
                const uint32_t id = sparse ? even_ids[k] : own && j+1 == visible ? own-1 : j;
                const uint32_t band = (e >> 2) * 512u + (e & 3u) * 128u;
#ifdef RAPIDTT_PAGED_KV
                read_record(pt, id, j < n && id < stored, codes+e*256, image+band);
#else
                if (j < n && id < stored) {
                    noc_async_read_one_packet(records.get_noc_addr(first+id), codes+e*256, 256);
                    noc_async_read_one_packet(records.get_noc_addr(first+id, 256), image+band, 128);
                } else {
                    noc_async_read_one_packet(zeros, codes+e*256, 256);
                    noc_async_read_one_packet(zeros, image+band, 128);
                }
#endif
            }
            noc_async_read_barrier();
            cb_push_back(0, 1);
            cb_push_back(1, 1);
        }
    } else {
        auto prime = [&](uint32_t t) -> bool {
            cb_wait_front(8, 1);
#ifdef RAPIDTT_PAGED_KV
            dsa_paged::invalidate();
#else
            invalidate_l1_cache();
#endif
            const auto* meta = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(8));
            const uint32_t live = meta[0];
            const bool sparse = meta[1] != 0;
#ifdef RAPIDTT_PAGED_KV
            const uint32_t stored = meta[3], visible = meta[4], own = meta[5], n = meta[6];
            const uint32_t slot = meta[7];
#else
            const uint32_t first = meta[2], stored = meta[3], visible = meta[4], own = meta[5], n = meta[6];
#endif
            uint32_t odd_ids[8];
            if (live && sparse) {
                for (uint32_t k = 0; k < 8; ++k) odd_ids[k] = meta[16 + 2*k + 1];
            }
            cb_pop_front(8, 1);
            if (!live) return false;
#ifdef RAPIDTT_PAGED_KV
            const auto* pt = slot_table(slot);
#endif
            uint32_t r_unused, j0;
            task_rj(t, r_unused, j0);
            cb_reserve_back(2, 1);
            cb_reserve_back(3, 1);
            const uint32_t codes = get_write_ptr(2), image = get_write_ptr(3);
            for (uint32_t k = 0; k < 8; ++k) {
                const uint32_t e = 2*k + 1, j = j0+e;
                const uint32_t id = sparse ? odd_ids[k] : own && j+1 == visible ? own-1 : j;
                const uint32_t band = (e >> 2) * 512u + (e & 3u) * 128u;
#ifdef RAPIDTT_PAGED_KV
                read_record(pt, id, j < n && id < stored, codes+e*256, image+band);
#else
                if (j < n && id < stored) {
                    noc_async_read_one_packet(records.get_noc_addr(first+id), codes+e*256, 256);
                    noc_async_read_one_packet(records.get_noc_addr(first+id, 256), image+band, 128);
                } else {
                    noc_async_read_one_packet(zeros, codes+e*256, 256);
                    noc_async_read_one_packet(zeros, image+band, 128);
                }
#endif
            }
            noc_async_read_barrier();
            cb_push_back(2, 1);
            cb_push_back(3, 1);
            return true;
        };
        const uint32_t first = graph_first(), limit = graph_tasks(), stride = graph_stride();
        if (first < limit) {
            bool live = prime(first);
            for (uint32_t task = first; task < limit; task += stride) {
                const uint32_t next = task + stride;
                const bool next_live = next < limit ? prime(next) : false;
                if (live) {
                    uint32_t r, j0;
                    task_rj(task, r, j0);
                    const uint32_t base_idx = r * 512u + j0;
                    // Double-buffered CB16 (4 tiles = 2 passes): overlap write(p) with TRISC pass(p+1).
                    for (uint32_t p = 0; p < 4; ++p) {
                        if (p > 0) {
                            noc_async_write_barrier();
                            cb_pop_front(16, 2);
                        }
                        cb_wait_front(16, 2);
                        const uint32_t src = get_read_ptr(16);
                        for (uint32_t k = 0; k < 4; ++k) {
                            noc_async_write_one_packet(src + (k >> 1) * 4096u + (k & 1u) * 2048u,
                                                       row(base_idx + 4u * p + k), 2048);
                        }
                    }
                    noc_async_write_barrier();
                    cb_pop_front(16, 2);
                }
                live = next_live;
            }
        }
    }
    return;
#endif
    for (uint32_t task = graph_first(); task < graph_tasks(); task += graph_stride()) {
        const uint32_t r = task/32, j0 = task%32*16;
        if constexpr (GRAPH_SIDE == 0) {
            cb_reserve_back(8, 1);
            cb_reserve_back(9, 1);
            auto* meta = reinterpret_cast<volatile uint32_t*>(get_write_ptr(8));
            noc_async_read(ctrl.get_noc_addr(r), get_write_ptr(8), 64);
            noc_async_read_barrier();
#ifdef RAPIDTT_PAGED_KV
            dsa_paged::invalidate();
#endif
            // Word 4 is the hole of a row in a drafted tree: its position in the slot minus that in the text, 0 for every other row. A leaf decodes the records
            // before its position in the text. Its own one is at its position in the slot, and replaces the last ID. The IDs are never behind the position in
            // the slot.
            const uint32_t pos = meta[0], slot = meta[1], hole = meta[4];
#ifdef RAPIDTT_SLOT_CONTEXT
            const bool valid = pos < RAPIDTT_SLOT_CONTEXT && slot < slots && hole <= pos && hole < 32;
#ifndef RAPIDTT_PAGED_KV
            const uint32_t first = slot*uint32_t(uint64_t(RAPIDTT_SLOT_CONTEXT)*capacity/attn::context);
#endif
#else
            const bool valid = pos < attn::context && slot < slots && hole <= pos && hole < 32;
            const uint32_t first = slot*capacity;
#endif
            const uint32_t stored = valid ? attn::visible(pos) : 0;
            const uint32_t visible = valid ? attn::visible(pos-hole) : 0;
            const uint32_t own = hole && valid && stored != attn::visible(pos-1) ? stored : 0;
            const uint32_t n = visible > 512 ? 512 : visible;
            const uint32_t live = j0 < n ? 1 : 0;
            meta[0] = live;
            *reinterpret_cast<volatile uint32_t*>(get_write_ptr(9)) = live;
            settle(get_write_ptr(9));
            cb_push_back(8, 1);
            cb_push_back(9, 1);
            if (!live) continue;

            const bool sparse = visible > 512;
#ifdef RAPIDTT_PAGED_KV
            const auto* pt = slot_table(slot);
#endif
            cb_reserve_back(10, 1);
            auto* ids = reinterpret_cast<volatile uint32_t*>(get_write_ptr(10));
            if (sparse) {
                noc_async_read(selected.get_noc_addr(r, j0*4), get_write_ptr(10), 64);
                noc_async_read_barrier();
#ifdef RAPIDTT_PAGED_KV
                dsa_paged::invalidate();
#endif
            }
            cb_reserve_back(0, 1);
            cb_reserve_back(1, 1);
            const uint32_t codes = get_write_ptr(0), image = get_write_ptr(1);
#ifndef RAPIDTT_PAGED_KV
            const auto zeros = get_noc_addr(MEM_ZEROS_BASE);
#endif
            for (uint32_t e = 0; e < 16; ++e) {
                const uint32_t j = j0+e, id = sparse ? ids[e] : own && j+1 == visible ? own-1 : j;
                const uint32_t band = (e/4)*512 + (e%4)*128;
#ifdef RAPIDTT_PAGED_KV
                read_record(pt, id, j < n && id < stored, codes+e*256, image+band);
#else
                if (j < n && id < stored) {
                    noc_async_read(records.get_noc_addr(first+id), codes+e*256, 256);
                    noc_async_read(records.get_noc_addr(first+id, 256), image+band, 128);
                } else {
                    noc_async_read(zeros, codes+e*256, 256);
                    noc_async_read(zeros, image+band, 128);
                }
#endif
            }
            noc_async_read_barrier();
            cb_push_back(0, 1);
            cb_push_back(1, 1);
        } else {
            cb_wait_front(8, 1);
#ifdef RAPIDTT_PAGED_KV
            dsa_paged::invalidate();
#endif
            const uint32_t live = *reinterpret_cast<const volatile uint32_t*>(get_read_ptr(8));
            cb_pop_front(8, 1);
            if (!live) continue;
            // Four passes of four entries: entry 4p+k is half k%2 of tile k/2.
            for (uint32_t p = 0; p < 4; ++p) {
                cb_wait_front(16, 2);
                const uint32_t src = get_read_ptr(16);
                for (uint32_t k = 0; k < 4; ++k)
                    noc_async_write(src+(k/2)*4096+(k%2)*2048, row(r*512+j0+4*p+k), 2048);
                noc_async_write_barrier();
                cb_pop_front(16, 2);
            }
        }
    }
}
