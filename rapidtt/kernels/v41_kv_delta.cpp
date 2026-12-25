#include "v41_graph.hpp"
#include "mcast.hpp"  // one: core (0, 0)

// The new keys and values of a step or a chunk into the windows, records and coefficients of a card. Who sends and who receives find the same pages from the
// controls of the rows. A task is an aligned piece that does not cross a page.
//
// RAPIDTT_TP_BATCH == 0: one panel. The steps, and chunks whose panels come one by one.
// RAPIDTT_TP_BATCH == 1: what several panels receive (2..8 or 16), and the windows that they keep.
//   - 16, 32 or 64 data movers (for 2, 4, and 8 or 16 panels) read parts of the controls and send what counts of them to CB0 of core (0,0), which multicasts
//     all of it once.
//   - With one slot the window is read while the controls are on their way.
//   - NCRISC (NoC 0) of the cores 0..79 has the window rows 0..79, BRISC (NoC 1) the rows 80..159.
//   - Both data movers of the cores 80..109 have the coefficients, IDs and records.
// RAPIDTT_TP_BATCH == 2: what 16 panels send, in one launch.

#ifndef RAPIDTT_TP_BATCH
#define RAPIDTT_TP_BATCH 0
#endif
#ifdef RAPIDTT_PAGED_KV
#if RAPIDTT_TP_DELTA >= 2
#include "v41_kv_pages.hpp"
#endif
#endif

static inline void tp_read_pkt(uint64_t src_noc, uint32_t dst_l1, uint32_t bytes) {
#ifdef __riscv
    noc_async_read_one_packet(src_noc, dst_l1, bytes);
#else
    noc_async_read(src_noc, dst_l1, bytes);
#endif
}

static inline void tp_write_pkt(uint32_t src_l1, uint64_t dst_noc, uint32_t bytes) {
#ifdef __riscv
    noc_async_write_one_packet(src_l1, dst_noc, bytes);
#else
    noc_async_write(src_l1, dst_noc, bytes);
#endif
}

void kernel_main() {
    constexpr bool rx = RAPIDTT_TP_RX;
    constexpr uint32_t kind = RAPIDTT_TP_DELTA;  // follower, refresh, full, paired
#if RAPIDTT_TP_BATCH == 1
    static_assert(rx, "RAPIDTT_TP_BATCH==1 is RX+hold fusion");
    // Tensors: 0 ctrl, 1 packet, 2 window, 3 coeffs, 4 holds, 5 box (chunk_matrix.mailbox),
    //          [6 selected], [7 values], [8 partial].
    // Args after tensors: [offset, panel_pages, step].
#if defined(RAPIDTT_PAGED_KV) && RAPIDTT_TP_DELTA >= 2
    static_assert(RAPIDTT_PT_TENSOR_IDX == 6u + kind, "batched v41_kv_delta RX page table index");
    static_assert(dsa_paged::RATIO == (kind == 3u ? 2u : 1u));
    const auto pt_mem = graph_mem(RAPIDTT_PT_TENSOR_IDX, 1024);
    uint32_t cached_slot = dsa_paged::INVALID;
    const uint32_t arg_base = RAPIDTT_PT_TENSOR_IDX + 1u;
#else
    const uint32_t arg_base = 6u + kind;
#endif
    const uint32_t offset = graph_arg(arg_base);
    const uint32_t panel_pages = graph_arg(arg_base + 1u);
    const uint32_t step = graph_arg(arg_base + 2u);
    const uint32_t n_rows = step << 5;  // 32 * step (<= 512)
    const uint32_t ncores = graph_stride() >> 1;  // 110
    const uint32_t cid = GRAPH_SIDE ? (graph_first() - ncores) : graph_first();

    const auto ctrl = graph_mem(0, 1024);
    const auto packet = graph_mem(1, 2048);
    const uint32_t box = graph_arg(5) + 1200u;  // disjoint 64B slot [1200..1263] in chunk_matrix.mailbox (u2a.cast)
    const uint32_t cb0_base = get_write_ptr(0);  // shared L1 CB0 on this core holds multicast ctrl table
    const uint32_t my_scratch = get_write_ptr(GRAPH_SIDE);
    const uint32_t tbl_off = (step > 8u) ? (n_rows << 3) : 2048u;

#if defined(NUM_DRAM_BANKS) && NUM_DRAM_BANKS == 8
    uint64_t pkt_bank[8];
    for (uint32_t b = 0; b < 8u; ++b) pkt_bank[b] = packet.get_noc_addr(b);
    auto pkt_addr = [&](uint32_t pg, uint32_t off) -> uint64_t {
        return pkt_bank[pg & 7u] + (uint64_t(pg >> 3) << 11) + off;
    };
#else
    auto pkt_addr = [&](uint32_t pg, uint32_t off) -> uint64_t { return packet.get_noc_addr(pg, off); };
#endif

    // 1. The controls of all rows come to core (0,0), which multicasts a table of (pos, valid|slot160).
    //    chunk_matrix.mailbox: +0 how many are there, +16 and +48 who is ready, +32 a one. All are 0 again at the end.
    const auto lo = get_virtual_coord_from_worker_logical_coord(0u, 0u);
    const auto hi = get_virtual_coord_from_worker_logical_coord(10u, 9u);
    const uint64_t root_count_addr = get_noc_addr(lo.x, lo.y, box);

    auto fill_tbl_range = [&](uint32_t r_beg, uint32_t r_end, uint32_t tmp_ctrl) {
#if defined(NUM_DRAM_BANKS) && NUM_DRAM_BANKS == 8
        uint64_t ctrl_bank[8];
        for (uint32_t b = 0; b < 8u; ++b) ctrl_bank[b] = ctrl.get_noc_addr(b);
        for (uint32_t gr = r_beg; gr < r_end; ++gr)
            tp_read_pkt(ctrl_bank[gr & 7u] + (uint64_t(gr >> 3) << 10), tmp_ctrl + ((gr - r_beg) << 6), 64u);
#else
        for (uint32_t gr = r_beg; gr < r_end; ++gr)
            tp_read_pkt(ctrl.get_noc_addr(gr), tmp_ctrl + ((gr - r_beg) << 6), 64u);
#endif
        noc_async_read_barrier();
        invalidate_l1_cache();
        auto* tbl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb0_base);
        uint32_t prev_pos = 0xffffffffu, prev_s160 = 0u;
#if defined(RAPIDTT_SLOTS) && RAPIDTT_SLOTS > 1
        uint32_t prev_slot = 0xffffffffu;
#endif
        for (uint32_t gr = r_beg; gr < r_end; ++gr) {
            const auto* m = reinterpret_cast<const volatile uint32_t*>(tmp_ctrl + ((gr - r_beg) << 6));
            const uint32_t pos = m[0], slot = m[1];
            uint32_t meta = 0u;
#ifdef RAPIDTT_SLOT_CONTEXT
            constexpr uint32_t max_pos = RAPIDTT_SLOT_CONTEXT;
#else
            constexpr uint32_t max_pos = (1u << 20);
#endif
#if defined(RAPIDTT_SLOTS) && RAPIDTT_SLOTS > 1
            if (slot < RAPIDTT_SLOTS && pos < max_pos) {
                uint32_t s160;
                if (gr > r_beg && pos == prev_pos + 1u && slot == prev_slot) {
                    s160 = (prev_s160 + 1u == 160u) ? 0u : (prev_s160 + 1u);
                } else {
                    s160 = pos % 160u;
                }
                prev_pos = pos;
                prev_slot = slot;
                prev_s160 = s160;
                meta = 0x80000000u | (slot << 8) | s160;
            }
#else
            if (slot == 0u && pos < max_pos) {
                uint32_t s160;
                if (gr > r_beg && pos == prev_pos + 1u) {
                    s160 = (prev_s160 + 1u == 160u) ? 0u : (prev_s160 + 1u);
                } else {
                    s160 = pos % 160u;
                }
                prev_pos = pos;
                prev_s160 = s160;
                meta = 0x80000000u | s160;
            }
#endif
            tbl[2u * gr] = pos;
            tbl[2u * gr + 1u] = meta;
        }
    };

    // Power-of-two aligned sender counts for step in (2, 4, 8, 16); odd step falls back to cid==0 dual-NoC.
    uint32_t n_send_nc = 1u, n_send_br = 1u;
    if (step == 8u || step == 16u) {
        n_send_nc = 32u; n_send_br = 32u;  // 64 RISCs: 4 rows (32B) or 8 rows (64B) each
    } else if (step == 4u) {
        n_send_nc = 32u; n_send_br = 0u;   // 32 RISCs: 4 rows (32B) each
    } else if (step == 2u) {
        n_send_nc = 16u; n_send_br = 0u;   // 16 RISCs: 4 rows (32B) each
    }
    const uint32_t n_tot_send = n_send_nc + n_send_br;
    const uint32_t chunk = (n_rows + n_tot_send - 1u) / n_tot_send;

#if !(defined(RAPIDTT_SLOTS) && RAPIDTT_SLOTS > 1)
    // Speculatively read window[s] behind the ctrl gather barrier on non-sender window RISCs.
    bool spec_win = false;
    if (cid < 80u) {
        const bool is_sender = (GRAPH_SIDE == 0) ? (cid < n_send_nc) : (cid < n_send_br);
        if (!is_sender) {
            const uint32_t s = GRAPH_SIDE ? (cid + 80u) : cid;
            const auto window_p = graph_mem(2, 2048);
            const uint32_t buf_p = (GRAPH_SIDE == 0) ? (my_scratch + tbl_off) : my_scratch;
            tp_read_pkt(window_p.get_noc_addr(s), buf_p, 2048u);
            spec_win = true;
        }
    }
#endif

    if constexpr (GRAPH_SIDE == 0) {
        if (cid < n_send_nc) {
            const uint32_t r_beg = cid * chunk;
            const uint32_t r_end = (r_beg + chunk < n_rows) ? (r_beg + chunk) : n_rows;
            if (r_beg < r_end) {
                fill_tbl_range(r_beg, r_end, my_scratch + tbl_off);
                if (cid != 0u) {
                    const uint32_t strip_off = r_beg << 3;
                    const uint32_t strip_bytes = (r_end - r_beg) << 3;
                    settle(cb0_base + strip_off + strip_bytes - 4u);
                    tp_write_pkt(cb0_base + strip_off, get_noc_addr(lo.x, lo.y, cb0_base + strip_off), strip_bytes);
                    noc_async_write_barrier();  // it has arrived at (0,0) before the semaphore counts it
                }
            }
        }
        if (cid == 0u) {
            auto* count_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box);
            auto* one_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 32u);
            noc_semaphore_wait(count_sem, 2u * ncores - 1u);
            noc_semaphore_set(count_sem, 0u);
            invalidate_l1_cache();
            const uint64_t mcast_tbl = get_noc_multicast_addr(lo.x, lo.y, hi.x, hi.y, cb0_base);
            mcast::write(cb0_base, mcast_tbl, n_rows << 3, ncores - 1u);
            noc_async_write_barrier();  // the data has arrived before the semaphore says so
            noc_semaphore_set(one_sem, 1u);
            const uint64_t mcast_n = get_noc_multicast_addr(lo.x, lo.y, hi.x, hi.y, box + 16u);
            const uint64_t mcast_b = get_noc_multicast_addr(lo.x, lo.y, hi.x, hi.y, box + 48u);
            mcast::flag(box + 32u, mcast_n, ncores - 1u);
            mcast::flag(box + 32u, mcast_b, ncores - 1u);
            noc_semaphore_inc(get_noc_addr(lo.x, lo.y, box + 48u), 1u);  // wake own core's BRISC
            noc_async_write_barrier();
            noc_async_atomic_barrier();
            noc_semaphore_set(one_sem, 0u);
        } else {
            auto* ready_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 16u);
            noc_semaphore_inc(root_count_addr, 1u);
            noc_async_atomic_barrier();
            noc_semaphore_wait(ready_sem, 1u);
            noc_semaphore_set(ready_sem, 0u);
            invalidate_l1_cache();
        }
    } else {
        if (cid < n_send_br) {
            const uint32_t sid = n_send_nc + cid;
            const uint32_t r_beg = sid * chunk;
            const uint32_t r_end = (r_beg + chunk < n_rows) ? (r_beg + chunk) : n_rows;
            if (r_beg < r_end) {
                fill_tbl_range(r_beg, r_end, my_scratch);
                if (cid != 0u) {
                    const uint32_t strip_off = r_beg << 3;
                    const uint32_t strip_bytes = (r_end - r_beg) << 3;
                    settle(cb0_base + strip_off + strip_bytes - 4u);
                    tp_write_pkt(cb0_base + strip_off, get_noc_addr(lo.x, lo.y, cb0_base + strip_off), strip_bytes);
                    noc_async_write_barrier();  // it has arrived at (0,0) before the semaphore counts it
                } else {
                    asm volatile("" ::: "memory");
                }
            }
        }
        auto* ready_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 48u);
        noc_semaphore_inc(root_count_addr, 1u);
        noc_async_atomic_barrier();
        noc_semaphore_wait(ready_sem, 1u);
        noc_semaphore_set(ready_sem, 0u);
        invalidate_l1_cache();
    }

    // All 220 RISCs now have the exact (pos, valid|s160) table in cb0_base[0 .. 2*n_rows-1].
    const auto* tbl = reinterpret_cast<const volatile uint32_t*>(cb0_base);

    if (cid < 80u) {
        // 160 RISCs (80 NCRISC on NOC_0 for s=0..79, 80 BRISC on NOC_1 for s=80..159):
        // exactly ONE window/hold slot per RISC — single wave, zero 2nd-slot loop.
        const uint32_t s = GRAPH_SIDE ? (cid + 80u) : cid;
        const auto window = graph_mem(2, 2048);
        const auto holds = graph_mem(4, 2048);
#if defined(RAPIDTT_SLOTS) && RAPIDTT_SLOTS > 1
        // slot0 assumes that a batch of RX has one slot. A batch that mixes slots needs holds for every slot, [slots*(step-1)*160].
#ifdef RAPIDTT_PAGED_KV
        uint32_t slot0 = RAPIDTT_SLOTS;
#else
        uint32_t slot0 = 0u;
#endif
        for (uint32_t gr = 0; gr < n_rows; ++gr) {
            const uint32_t mt = tbl[2u * gr + 1u];
            if (mt & 0x80000000u) { slot0 = (mt >> 8) & 0xffu; break; }
        }
#ifdef RAPIDTT_PAGED_KV
        if (slot0 == RAPIDTT_SLOTS) return;  // multicast complete, entire group masked
#endif
        const uint64_t win_s = window.get_noc_addr(slot0 * 160u + s);
        const uint64_t hold_s0 = holds.get_noc_addr(s);
        const uint32_t buf_base = (GRAPH_SIDE == 0) ? (my_scratch + tbl_off) : my_scratch;
        const uint32_t want = 0x80000000u | (slot0 << 8) | s;
#else
        const uint64_t win_s = window.get_noc_addr(s);
        const uint64_t hold_s0 = holds.get_noc_addr(s);
        const uint32_t buf_base = (GRAPH_SIDE == 0) ? (my_scratch + tbl_off) : my_scratch;
        const uint32_t want = 0x80000000u | s;
#endif
        int8_t hit_r[16];
        bool any_hit = false;
        for (uint32_t p = 0; p < step; ++p) {
            int8_t last_r = -1;
            const uint32_t gbase = p << 5;
            for (uint32_t r = 0; r < 32u; ++r) {
                if (tbl[2u * (gbase + r) + 1u] == want) last_r = static_cast<int8_t>(r);
            }
            hit_r[p] = last_r;
            if (last_r >= 0) any_hit = true;
        }
#if !(defined(RAPIDTT_SLOTS) && RAPIDTT_SLOTS > 1)
        if (!spec_win && hit_r[0] < 0) tp_read_pkt(win_s, buf_base, 2048u);
#else
        if (hit_r[0] < 0) tp_read_pkt(win_s, buf_base, 2048u);
#endif
        for (uint32_t p = 0; p < step; ++p) {
            if (hit_r[p] >= 0) {
                const uint32_t pg = offset + p * panel_pages + static_cast<uint32_t>(hit_r[p]);
                tp_read_pkt(pkt_addr(pg, 0u), buf_base + ((1u + p) << 11), 2048u);
            }
        }
        noc_async_read_barrier();

        uint32_t cur_l1 = buf_base;
        for (uint32_t p = 0; p < step; ++p) {
            if (hit_r[p] >= 0) cur_l1 = buf_base + ((1u + p) << 11);
            if (p + 1u < step) {
#if defined(NUM_DRAM_BANKS) && NUM_DRAM_BANKS == 8
                // 160 = 20 * 8 is bank-aligned, so p*160 + s is always on bank (s & 7).
                tp_write_pkt(cur_l1, hold_s0 + uint64_t(p) * (20u << 11), 2048u);
#else
                tp_write_pkt(cur_l1, holds.get_noc_addr(p * 160u + s), 2048u);
#endif
            } else if (any_hit) {
                tp_write_pkt(cur_l1, win_s, 2048u);
            }
        }
        noc_async_write_barrier();
    } else {
        // 60 RISCs (30 NCRISC on NOC_0 + 30 BRISC on NOC_1, wid = 0..59):
        // Handle all coeffs (+ ids + records + kind==3 partial) in parallel with the 160 window RISCs.
        const uint32_t wid = (cid - 80u) + (GRAPH_SIDE ? 30u : 0u);
        constexpr uint32_t wstride = 60u;
        const uint32_t buf = (GRAPH_SIDE == 0) ? (my_scratch + tbl_off) : my_scratch;
        const auto coeffs = graph_mem(3, 512);
#if defined(NUM_DRAM_BANKS) && NUM_DRAM_BANKS == 8
        uint64_t coef_bank[8];
        for (uint32_t b = 0; b < 8u; ++b) coef_bank[b] = coeffs.get_noc_addr(b);
        auto coef_addr = [&](uint32_t gr) -> uint64_t {
            return coef_bank[gr & 7u] + (uint64_t(gr >> 3) << 9);
        };
#else
        auto coef_addr = [&](uint32_t gr) -> uint64_t { return coeffs.get_noc_addr(gr); };
#endif
        if constexpr (kind == 0u) {
            const uint32_t n_cpg = n_rows >> 2;  // 16/32/64/128 4-row 2 KiB coeff pages
            for (uint32_t cpg = wid; cpg < n_cpg; cpg += wstride) {
                const uint32_t gr0 = cpg << 2;
                const uint32_t p = gr0 >> 5, r0 = gr0 & 31u;
                const uint32_t pkt_pg = offset + p * panel_pages + 32u + (r0 >> 2);
                noc_async_read(pkt_addr(pkt_pg, 0u), buf, 2048u);
                noc_async_read_barrier();
                for (uint32_t k = 0; k < 4u; ++k) {
                    if (tbl[2u * (gr0 + k) + 1u] >> 31)
                        noc_async_write(buf + (k << 9), coef_addr(gr0 + k), 512u);
                }
                noc_async_writes_flushed();
            }
        } else {
            const auto selected = graph_mem(6, 2048);
#if defined(NUM_DRAM_BANKS) && NUM_DRAM_BANKS == 8
            uint64_t sel_bank[8];
            for (uint32_t b = 0; b < 8u; ++b) sel_bank[b] = selected.get_noc_addr(b);
            auto sel_addr = [&](uint32_t gr) -> uint64_t {
                return sel_bank[gr & 7u] + (uint64_t(gr >> 3) << 11);
            };
#else
            auto sel_addr = [&](uint32_t gr) -> uint64_t { return selected.get_noc_addr(gr); };
#endif
            for (uint32_t gr = wid; gr < n_rows; gr += wstride) {
                if (!(tbl[2u * gr + 1u] >> 31)) continue;
                const uint32_t pos = tbl[2u * gr];
                const uint32_t p = gr >> 5, r = gr & 31u;
                const uint32_t pbase = offset + p * panel_pages;
                const bool do_ids = pos >= (kind == 3u ? 1025u : 512u);
                const bool do_rec = (kind >= 2u) && (kind != 3u || (pos & 1u));
                noc_async_read(pkt_addr(pbase + 32u + (r >> 2), (r & 3u) << 9), buf, 512u);
                if (do_ids) noc_async_read(pkt_addr(pbase + 40u + r, 0u), buf + 512u, 2048u);
                if (do_rec) {
#if defined(RAPIDTT_SLOT_CONTEXT) && RAPIDTT_SLOTS > 1
                    constexpr bool per_row = true;
#else
                    constexpr bool per_row = false;
#endif
                    const uint32_t j = (kind == 3u && !per_row) ? (r >> 1) : r;
                    noc_async_read(pkt_addr(pbase + 72u + (j >> 2), (j & 3u) << 9), buf + 2560u, 384u);
                }
                noc_async_read_barrier();
                noc_async_write(buf, coef_addr(gr), 512u);
                if (do_ids) noc_async_write(buf + 512u, sel_addr(gr), 2048u);
                if constexpr (kind >= 2u) {
                    if (do_rec) {
                        const auto values = graph_mem(7, 384);
#if defined(RAPIDTT_PAGED_KV) && RAPIDTT_TP_DELTA >= 2
                        // The first 4096 B are shared by record/ID staging and carry.
                        const uint32_t v_slot = (tbl[2u * gr + 1u] >> 8) & 0xffu;
                        const auto* pt = dsa_paged::pt_cached(pt_mem, v_slot, buf + 4096u, cached_slot);
                        const uint32_t index = kind == 3u ? pos >> 1 : pos;
                        const uint32_t pg = dsa_paged::pt_page(pt, index);
                        if (pg == dsa_paged::INVALID) {
                            noc_async_writes_flushed();
                            continue;
                        }
                        const uint32_t v_row = dsa_paged::pt_key_row(pg, index);
#elif defined(RAPIDTT_SLOT_CONTEXT) && RAPIDTT_SLOTS > 1
                        constexpr uint32_t v_stride = (kind == 3u) ? (RAPIDTT_SLOT_CONTEXT / 2u) : RAPIDTT_SLOT_CONTEXT;
                        const uint32_t v_slot = (tbl[2u * gr + 1u] >> 8) & 0xffu;
                        const uint32_t v_row = v_slot * v_stride + (kind == 3u ? (pos >> 1) : pos);
#else
                        const uint32_t v_row = kind == 3u ? (pos >> 1) : pos;
#endif
                        noc_async_write(buf + 2560u, values.get_noc_addr(v_row), 384u);
                    }
                }
                noc_async_writes_flushed();
            }
            if constexpr (kind == 3u) {
                if (wid < 17u) {
                    int32_t last_gr = -1;
                    for (uint32_t gr = 0; gr < n_rows; ++gr) {
                        if ((tbl[2u * gr + 1u] >> 31) && !(tbl[2u * gr] & 1u) && ((tbl[2u * gr] >> 1) % 17u) == wid)
                            last_gr = static_cast<int32_t>(gr);
                    }
                    if (last_gr >= 0) {
                        const uint32_t gr = static_cast<uint32_t>(last_gr);
                        const uint32_t p = gr >> 5, r = gr & 31u;
#if defined(RAPIDTT_SLOT_CONTEXT) && RAPIDTT_SLOTS > 1
                        const uint32_t pg = offset + p * panel_pages + 80u + (r << 1);
#else
                        const uint32_t pg = offset + p * panel_pages + 76u + ((r >> 1) << 1);
#endif
                        noc_async_read(pkt_addr(pg, 0u), buf, 2048u);
                        noc_async_read(pkt_addr(pg + 1u, 0u), buf + 2048u, 2048u);
                        noc_async_read_barrier();
                        const auto partial = graph_mem(8, 4096);
#if defined(RAPIDTT_SLOTS) && RAPIDTT_SLOTS > 1
                        const uint32_t p_slot = (tbl[2u * gr + 1u] >> 8) & 0xffu;
                        noc_async_write(buf, partial.get_noc_addr(p_slot * 17u + wid, 0u), 4096u);
#else
                        noc_async_write(buf, partial.get_noc_addr(wid, 0u), 4096u);
#endif
                        noc_async_writes_flushed();
                    }
                }
            }
        }
        noc_async_write_barrier();
    }

#elif RAPIDTT_TP_BATCH == 2
#ifdef RAPIDTT_PAGED_KV
    static_assert(!rx, "RAPIDTT_TP_BATCH==2 is batched lookup TX");
    if constexpr (!kind) return;  // prepare already emitted the whole packet
#else
    static_assert(!rx && kind > 0u, "RAPIDTT_TP_BATCH==2 is batched lookup TX");
#endif
    // Tensors: 0 ctrl, 1 packet, 2 window, 3 coeffs, 4 selected, [5 values], [6 carry_blk].
    // Args after tensors: [offset, panel_pages, carry_stride].
#if defined(RAPIDTT_PAGED_KV) && RAPIDTT_TP_DELTA >= 2
    static_assert(RAPIDTT_PT_TENSOR_IDX == 4u + kind, "batched v41_kv_delta TX page table index");
    static_assert(dsa_paged::RATIO == (kind == 3u ? 2u : 1u));
    const auto pt_mem = graph_mem(RAPIDTT_PT_TENSOR_IDX, 1024);
    uint32_t cached_slot = dsa_paged::INVALID;
    const uint32_t arg_base = RAPIDTT_PT_TENSOR_IDX + 1u;
#else
    const uint32_t arg_base = 4u + kind;
#endif
    const uint32_t offset = graph_arg(arg_base);
    const uint32_t panel_pages = graph_arg(arg_base + 1u);
    [[maybe_unused]] const uint32_t carry_stride = graph_arg(arg_base + 2u);

    const auto ctrl = graph_mem(0, 1024);
    const auto packet = graph_mem(1, 2048);
    const auto selected = graph_mem(4, 2048);
    const uint32_t scratch = get_write_ptr(GRAPH_SIDE);

#if defined(NUM_DRAM_BANKS) && NUM_DRAM_BANKS == 8
    uint64_t ctrl_bank[8], pkt_bank[8], sel_bank[8];
    for (uint32_t b = 0; b < 8u; ++b) {
        ctrl_bank[b] = ctrl.get_noc_addr(b);
        pkt_bank[b] = packet.get_noc_addr(b);
        sel_bank[b] = selected.get_noc_addr(b);
    }
    auto ctrl_addr = [&](uint32_t r) -> uint64_t {
        return ctrl_bank[r & 7u] + (uint64_t(r >> 3) << 10);
    };
    auto pkt_addr = [&](uint32_t pg, uint32_t off) -> uint64_t {
        return pkt_bank[pg & 7u] + (uint64_t(pg >> 3) << 11) + off;
    };
    auto sel_addr = [&](uint32_t r) -> uint64_t {
        return sel_bank[r & 7u] + (uint64_t(r >> 3) << 11);
    };
#else
    auto ctrl_addr = [&](uint32_t r) -> uint64_t { return ctrl.get_noc_addr(r); };
    auto pkt_addr = [&](uint32_t pg, uint32_t off) -> uint64_t { return packet.get_noc_addr(pg, off); };
    auto sel_addr = [&](uint32_t r) -> uint64_t { return selected.get_noc_addr(r); };
#endif

    for (uint32_t gr = graph_first(); gr < graph_tasks(); gr += graph_stride()) {
        noc_async_read(ctrl_addr(gr), scratch, 64u);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const auto* m = reinterpret_cast<const volatile uint32_t*>(scratch);
        const uint32_t pos = m[0];
#ifdef RAPIDTT_SLOT_CONTEXT
        const uint32_t slot = m[1];
        if (slot >= RAPIDTT_SLOTS || pos >= RAPIDTT_SLOT_CONTEXT) continue;
#elif defined(RAPIDTT_SLOTS) && RAPIDTT_SLOTS > 1
        const uint32_t slot = m[1];
        if (slot >= RAPIDTT_SLOTS || pos >= (1u << 20)) continue;
#else
        if (m[1] || pos >= (1u << 20)) continue;
#endif
        const uint32_t p = gr >> 5, r = gr & 31u;
        const uint32_t pbase = offset + p * panel_pages;
        const bool do_ids = pos >= (kind == 3u ? 1025u : 512u);
#ifdef RAPIDTT_PAGED_KV
        bool do_rec = (kind >= 2u) && (kind != 3u || (pos & 1u));
#else
        const bool do_rec = (kind >= 2u) && (kind != 3u || (pos & 1u));
#endif
        const bool do_carry = (kind == 3u) && !(pos & 1u);
        if (!do_ids && !do_rec && !do_carry) continue;

        if (do_ids) noc_async_read(sel_addr(gr), scratch + 64u, 2048u);
        if constexpr (kind >= 2u) {
            if (do_rec) {
                const auto values = graph_mem(5, 384);
#if defined(RAPIDTT_PAGED_KV) && RAPIDTT_TP_DELTA >= 2
                // Carry ends at 6656 B. The final 1 KiB of this RISC's 8 KiB is private.
                const auto* pt = dsa_paged::pt_cached(pt_mem, slot, scratch + 7168u, cached_slot);
                const uint32_t index = kind == 3u ? pos >> 1 : pos;
                const uint32_t pg = dsa_paged::pt_page(pt, index);
                do_rec = pg != dsa_paged::INVALID;
                const uint32_t v_row = dsa_paged::pt_key_row(pg, index);
#elif defined(RAPIDTT_SLOT_CONTEXT) && RAPIDTT_SLOTS > 1
                constexpr uint32_t v_stride = (kind == 3u) ? (RAPIDTT_SLOT_CONTEXT / 2u) : RAPIDTT_SLOT_CONTEXT;
                const uint32_t v_row = slot * v_stride + (kind == 3u ? (pos >> 1) : pos);
#else
                const uint32_t v_row = kind == 3u ? (pos >> 1) : pos;
#endif
#ifdef RAPIDTT_PAGED_KV
                if (do_rec) noc_async_read(values.get_noc_addr(v_row), scratch + 2112u, 384u);
#else
                noc_async_read(values.get_noc_addr(v_row), scratch + 2112u, 384u);
#endif
            }
        }
        if constexpr (kind == 3u) {
            if (do_carry) {
                const auto carry = graph_mem(6, 4096);
                noc_async_read(carry.get_noc_addr(p * carry_stride + ((pos >> 1) % 17u), 0u), scratch + 2560u, 4096u);
            }
        }
        noc_async_read_barrier();

        if (do_ids) noc_async_write(scratch + 64u, pkt_addr(pbase + 40u + r, 0u), 2048u);
        if constexpr (kind >= 2u) {
            if (do_rec) {
#if defined(RAPIDTT_SLOT_CONTEXT) && RAPIDTT_SLOTS > 1
                const uint32_t j = r;
#else
                const uint32_t j = (kind == 3u) ? (r >> 1) : r;
#endif
                noc_async_write(scratch + 2112u, pkt_addr(pbase + 72u + (j >> 2), (j & 3u) << 9), 384u);
            }
        }
        if constexpr (kind == 3u) {
            if (do_carry) {
#if defined(RAPIDTT_SLOT_CONTEXT) && RAPIDTT_SLOTS > 1
                const uint32_t cpg = pbase + 80u + (r << 1);
#else
                const uint32_t cpg = pbase + 76u + ((r >> 1) << 1);
#endif
                noc_async_write(scratch + 2560u, pkt_addr(cpg, 0u), 2048u);
                noc_async_write(scratch + 4608u, pkt_addr(cpg + 1u, 0u), 2048u);
            }
        }
        noc_async_writes_flushed();
    }
    noc_async_write_barrier();

#else
    // One panel, for one slot or several.
    constexpr uint32_t lanes = kind == 3 ? 6 : 2+kind;
    static_assert(rx || kind > 0);
    const uint32_t batch = graph_tasks()/(rx ? lanes : lanes-2);
    const auto packet = graph_mem(1, 2048);
#if defined(RAPIDTT_PAGED_KV) && RAPIDTT_TP_DELTA >= 2
    static_assert(dsa_paged::RATIO == (kind == 3 ? 2u : 1u));
    static_assert(RAPIDTT_PT_TENSOR_IDX == 4u + kind);
    const auto pt_mem = graph_mem(RAPIDTT_PT_TENSOR_IDX, 1024);
    constexpr uint32_t start = RAPIDTT_PT_TENSOR_IDX + 1;
#else
    constexpr uint32_t start = 4+kind;
#endif
    const uint32_t offset = graph_arg(start);
#ifdef RAPIDTT_TP_CONTROLS
    const uint32_t table = graph_arg(start+1);
    invalidate_l1_cache();
#else
    const auto ctrl = graph_mem(0, 1024);
#endif
    const uint32_t ids = batch + (batch+3)/4;
    const uint32_t records = ids + batch;
#if defined(RAPIDTT_SLOT_CONTEXT) && RAPIDTT_SLOTS > 1
    constexpr bool per_row = true;
    const uint32_t carry = records + (batch+3)/4;
#else
    constexpr bool per_row = false;
    const uint32_t carry = records + (batch+7)/8;
#endif
#ifdef RAPIDTT_SLOT_CONTEXT
#if !defined(RAPIDTT_PAGED_KV) || RAPIDTT_TP_DELTA < 2
    // Records (paired: S/2 per slot, else S), carries (17) and window rows (160) of one slot.
    constexpr uint32_t stride = kind == 3 ? RAPIDTT_SLOT_CONTEXT/2 : RAPIDTT_SLOT_CONTEXT;
#endif
#endif
    const uint32_t buf = get_write_ptr(GRAPH_SIDE);
    for (uint32_t t = graph_first(); t < graph_tasks(); t += graph_stride()) {
        const uint32_t r = t%batch, lane = t/batch + (rx ? 0 : 2);
#if defined(RAPIDTT_PAGED_KV) && RAPIDTT_TP_DELTA >= 2
        dsa_paged::invalidate();
#endif
#ifdef RAPIDTT_TP_CONTROLS
        const auto* meta = reinterpret_cast<const volatile uint32_t*>(table+64*r);
#else
        noc_async_read(ctrl.get_noc_addr(r), buf, 64);
        noc_async_read_barrier();
        const auto* meta = reinterpret_cast<const volatile uint32_t*>(buf);
#endif
        const uint32_t pos = meta[0];
#ifdef RAPIDTT_SLOT_CONTEXT
        const uint32_t slot = meta[1];
        if (slot >= RAPIDTT_SLOTS || pos >= RAPIDTT_SLOT_CONTEXT) continue;
#else
        if (meta[1] || pos >= (1u << 20)) continue;
        constexpr uint32_t slot = 0, stride = 0;
#endif
        uint32_t page = r, off = 0, bytes = 2048;
        uint64_t local;
        if (lane == 0) {
            local = graph_mem(2, 2048).get_noc_addr(slot*160 + pos%160);
        } else if (lane == 1) {
            page = batch + r/4;
            off = r%4*512;
            bytes = 512;
            local = graph_mem(3, 512).get_noc_addr(r);
        } else if (lane == 2) {
            // Direct rows have no defined top-k. Neither card reads those IDs.
            if (pos < (kind == 3 ? 1025u : 512u)) continue;
            page = ids+r;
            local = graph_mem(4, 2048).get_noc_addr(r);
        } else if (lane == 3) {
            if (kind == 3 && !(pos & 1)) continue;
            // Either start parity has one odd position per complete pair of
            // physical rows. 384-byte records fit disjoint 512-byte slots.
            const uint32_t j = kind == 3 && !per_row ? r/2 : r;
            page = records + j/4;
            off = j%4*512;
            bytes = 384;
#if defined(RAPIDTT_PAGED_KV) && RAPIDTT_TP_DELTA >= 2
            // This lane uses [0,384) for data and [512,576) for the table line.
            const uint32_t rec_idx = kind == 3 ? pos >> 1 : pos;
            const uint32_t pg = dsa_paged::pt_lookup_one(pt_mem, slot, rec_idx >> dsa_paged::PAGE_SHIFT, buf + 512u);
            if (pg >= RAPIDTT_KV_PHYS_PAGES) continue;
            local = graph_mem(5, 384).get_noc_addr(dsa_paged::pt_key_row(pg, rec_idx));
#else
            local = graph_mem(5, 384).get_noc_addr(slot*stride + (kind == 3 ? pos/2 : pos));
#endif
        } else {
            // Preserve *every* even projection, not just the last carry:
            // acceptance can end on any even row in a speculative block.
            if (pos & 1) continue;
            page = carry + (per_row ? r : r/2)*2 + (lane-4);
#ifdef RAPIDTT_CHUNK_CARRY
            // Wide TX snapshots already contain just this slot's 17 rows.
            static_assert(!rx && kind == 3);
            local = graph_mem(6, 4096).get_noc_addr(pos/2%17, (lane-4)*2048);
#else
            local = graph_mem(6, 4096).get_noc_addr(slot*17 + pos/2%17, (lane-4)*2048);
#endif
        }
        const uint64_t remote = packet.get_noc_addr(offset+page, off);
        noc_async_read(rx ? remote : local, buf, bytes);
        noc_async_read_barrier();
        noc_async_write(buf, rx ? local : remote, bytes);
        noc_async_write_barrier();
    }
#endif
}
