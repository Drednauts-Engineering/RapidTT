#include "v41_graph.hpp"
#ifdef HOT_GAMMA
#include "v41_l1_gammas.hpp"
#endif
#include "v41_rope.hpp"
#include "mcast.hpp"  // one: core (0, 0)

#ifndef __riscv
#ifndef noc_async_read_one_packet
#define noc_async_read_one_packet noc_async_read
#endif
#ifndef noc_async_write_one_packet
#define noc_async_write_one_packet noc_async_write
#endif
#endif

#ifndef RAPIDTT_PREP_BATCH
#define RAPIDTT_PREP_BATCH 0
#endif
#ifndef RAPIDTT_PREP_SKIP_LOCAL
#define RAPIDTT_PREP_SKIP_LOCAL 0
#endif

void kernel_main() {
    auto mod160 = [](uint32_t x) -> uint32_t {
        const uint32_t q = x >> 5;
        const uint32_t r = q - ((q * 52429u) >> 18) * 5u;
        return (r << 5) | (x & 31u);
    };
    constexpr uint32_t lookup = RAPIDTT_DSA_QR;
    const auto ctrl = graph_mem(0, 1024);
#ifdef RAPIDTT_DSA_SEED
    constexpr bool seed = true;
#else
    constexpr bool seed = false;
#endif
    const auto merged = graph_mem(1, seed ? 512*4 : 34560*4);
#ifdef HOT_GAMMA
    const auto kvnorm = hot_page<5120>(graph_arg(2));
#else
    const auto kvnorm = graph_mem(2, dsa_row::head*4).get_noc_addr(0);
#endif
    [[maybe_unused]] const auto window = graph_mem(3, dsa_row::head*4);
    [[maybe_unused]] const auto coeffs = graph_mem(4, dsa_row::coeffs*4);
#if RAPIDTT_DSA_QR
#ifdef HOT_GAMMA
    const auto qnorm = hot_page<5120>(graph_arg(5));
#else
    const auto qnorm = graph_mem(5, dsa_row::rank*4).get_noc_addr(0);
#endif
    const auto qr = graph_mem(6, dsa_row::rank*4);
#endif

#if RAPIDTT_PREP_BATCH
    // Several panels at once: a task is a row with its K and V and its query, on all 110 cores.
    // Core (0,0) reads the scales and multicasts them into CB10 of all cores. A row is read in one piece of 7,168 B.
    // Tensors: ..., 5+2*lookup wire, 6+2*lookup box (chunk_matrix.mailbox); args: [slots, offset, panel_pages].
    const auto wire = graph_mem(5+2*lookup, 2048);
    const uint32_t box = graph_arg(6+2*lookup) + 1200u;  // disjoint 64B slot [1200..1263] in chunk_matrix.mailbox (u2a.cast)
    const uint32_t slots = graph_arg(7+2*lookup);
    const uint32_t offset = graph_arg(8+2*lookup);
    const uint32_t panel_pages = graph_arg(9+2*lookup);
    const uint32_t first = graph_first(), stride = graph_stride(), tasks = graph_tasks();
    if (first >= tasks) return;

    if constexpr (GRAPH_SIDE == 0) {
        // Core 0 reads the scales and multicasts them into CB10 of all cores.
        constexpr uint32_t norm_tiles = 1 + 2*lookup;
        cb_reserve_back(10, norm_tiles);
        const uint32_t nb = get_write_ptr(10);
        const auto lo = get_virtual_coord_from_worker_logical_coord(0u, 0u);
        const auto hi = get_virtual_coord_from_worker_logical_coord(10u, 9u);
        const uint64_t root_count_addr = get_noc_addr(lo.x, lo.y, box);
        if (first == 0u) {
            noc_async_read(kvnorm, nb, dsa_row::head*4);
#if RAPIDTT_DSA_QR
            noc_async_read(qnorm, nb + 4096u, dsa_row::rank*4);
#endif
            noc_async_read_barrier();
            auto* count_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box);
            auto* one_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 32u);
            noc_semaphore_wait(count_sem, stride - 1u);
            noc_semaphore_set(count_sem, 0u);
            mcast::write(nb, get_noc_multicast_addr(lo.x, lo.y, hi.x, hi.y, nb),
                                      dsa_row::head*4, stride - 1u);
#if RAPIDTT_DSA_QR
            mcast::write(nb + 4096u, get_noc_multicast_addr(lo.x, lo.y, hi.x, hi.y, nb + 4096u),
                                      dsa_row::rank*4, stride - 1u);
#endif
            noc_async_write_barrier();  // the data has arrived before the semaphore says so
            noc_semaphore_set(one_sem, 1u);
            mcast::flag(box + 32u, get_noc_multicast_addr(lo.x, lo.y, hi.x, hi.y, box + 16u),
                                        stride - 1u);
            noc_async_write_barrier();
            noc_semaphore_set(one_sem, 0u);
        } else {
            auto* ready_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 16u);
            noc_semaphore_inc(root_count_addr, 1u);
            noc_async_atomic_barrier();
            noc_semaphore_wait(ready_sem, 1u);
            noc_semaphore_set(ready_sem, 0u);
        }
        cb_push_back(10, norm_tiles);

        // Hoist 8-bank DRAM tables for ctrl & merged.
#if defined(NUM_DRAM_BANKS) && NUM_DRAM_BANKS == 8
        uint64_t ctrl_bank[8], merged_bank[8];
        for (uint32_t b = 0; b < 8u; ++b) {
            ctrl_bank[b] = ctrl.get_noc_addr(b);
            merged_bank[b] = merged.get_noc_addr(b, 32768u*4u);
        }
        auto ctrl_addr = [&](uint32_t r, uint32_t off) -> uint64_t {
            return ctrl_bank[r & 7u] + (uint64_t(r >> 3) << 10) + off;
        };
        auto merged_addr = [&](uint32_t r) -> uint64_t {
            return merged_bank[r & 7u] + uint64_t(r >> 3) * (34560u * 4u);
        };
#else
        auto ctrl_addr = [&](uint32_t r, uint32_t off) -> uint64_t { return ctrl.get_noc_addr(r, off); };
        auto merged_addr = [&](uint32_t r) -> uint64_t { return merged.get_noc_addr(r, 32768u*4u); };
#endif
        for (uint32_t gr = first; gr < tasks; gr += stride) {
            cb_reserve_back(8, 1);
            cb_reserve_back(0, 2);
            const uint32_t p = get_write_ptr(0);
            noc_async_read(ctrl_addr(gr, 0u), get_write_ptr(8), 64u);
            noc_async_read(ctrl_addr(gr, dsa_row::phase_offset), p + 256u, 256u);
            noc_async_read(merged_addr(gr), p + dsa_row::coeffs*4u, (dsa_row::rank + dsa_row::head)*4u);
            noc_async_read_barrier();
            invalidate_l1_cache();
            dsa_row::interleave(p);
            settle(p+63*4);
            cb_push_back(8, 1);
            cb_push_back(0, 2);
        }
    } else {
        constexpr uint32_t out_tiles = lookup ? 3u : 1u;
#if defined(NUM_DRAM_BANKS) && NUM_DRAM_BANKS == 8
        uint64_t wire_bank[8];
        for (uint32_t b = 0; b < 8u; ++b) wire_bank[b] = wire.get_noc_addr(b);
        auto wire_addr = [&](uint32_t pg, uint32_t off) -> uint64_t {
            return wire_bank[pg & 7u] + (uint64_t(pg >> 3) << 11) + off;
        };
#if RAPIDTT_DSA_QR
        uint64_t qr_bank[8];
        for (uint32_t b = 0; b < 8u; ++b) qr_bank[b] = qr.get_noc_addr(b);
        auto qr_addr = [&](uint32_t r) -> uint64_t {
            return qr_bank[r & 7u] + uint64_t(r >> 3) * (dsa_row::rank * 4u);
        };
#endif
#else
        auto wire_addr = [&](uint32_t pg, uint32_t off) -> uint64_t { return wire.get_noc_addr(pg, off); };
#if RAPIDTT_DSA_QR
        auto qr_addr = [&](uint32_t r) -> uint64_t { return qr.get_noc_addr(r); };
#endif
#endif
        for (uint32_t gr = first; gr < tasks; gr += stride) {
            cb_wait_front(8, 1);
            invalidate_l1_cache();
            const auto* meta = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(8));
            const uint32_t pos = meta[0], slot = meta[1];
            cb_pop_front(8, 1);
            cb_wait_front(16, out_tiles);
            const uint32_t base = get_read_ptr(16);
            if (pos < RAPIDTT_ATTN_CONTEXT && slot < slots) {
                const uint32_t panel = gr >> 5;
                const uint32_t r = gr & 31u;
                const uint32_t wbase = offset + panel * panel_pages;
                const uint32_t coeff_src = base;
                const uint32_t kv_src = lookup ? (base + 2u * 4096u + dsa_row::coeffs*4u) : (base + dsa_row::coeffs*4u);
                noc_async_write(kv_src, wire_addr(wbase + r, 0u), 2048u);
                noc_async_write(coeff_src, wire_addr(wbase + 32u + (r >> 2), (r & 3u) * 512u), 512u);
#if RAPIDTT_DSA_QR
                noc_async_write(base + dsa_row::coeffs*4u, qr_addr(gr), dsa_row::rank*4u);
#endif
#if !RAPIDTT_PREP_SKIP_LOCAL
                noc_async_write(kv_src, window.get_noc_addr(slot*160u + pos%160u), dsa_row::head*4u);
                noc_async_write(coeff_src, coeffs.get_noc_addr(gr), dsa_row::coeffs*4u);
#endif
                noc_async_writes_flushed();
            }
            cb_pop_front(16, out_tiles);
        }
        noc_async_write_barrier();
    }
#else
    // One panel: the steps, and the chunks whose panels come one by one.
#ifdef RAPIDTT_TP
    const auto wire = graph_mem(5+2*lookup, 2048);
    const uint32_t slots = graph_arg(6+2*lookup), offset = graph_arg(7+2*lookup);
#else
    const uint32_t slots = graph_arg(5+2*lookup);
#endif
#ifdef RAPIDTT_DUAL_NOC
    const uint32_t ctrl_buf = get_write_ptr(8);
    for (uint32_t task = graph_first(); task < graph_tasks(); task += graph_stride()) {
        const uint32_t r = seed ? task : (task >> 1);
        const bool kv = seed || (task & 1u);
        if constexpr (GRAPH_SIDE == 0) {
            // NCRISC (NoC0): signal kv to TRISC, then read first half of input payload.
            cb_reserve_back(9, 1);
            *reinterpret_cast<volatile uint32_t*>(get_write_ptr(9)) = kv;
            settle(get_write_ptr(9));
            cb_push_back(9, 1);
            cb_reserve_back(0, 2+lookup);
            const uint32_t x = get_write_ptr(0) + dsa_row::coeffs*4;
            if (kv) {
                noc_async_read_one_packet(merged.get_noc_addr(r, seed ? 0 : 34048*4), x, 512*4);
            } else {
#if RAPIDTT_DSA_QR
                noc_async_read_one_packet(merged.get_noc_addr(r, 32768*4), x, 1280*4);
#else
                noc_async_read_one_packet(merged.get_noc_addr(r, 32768*4), x, 640*4);
#endif
            }
            noc_async_read_barrier();
            cb_push_back(0, 2+lookup);
        } else {
            // BRISC (NoC1): read ctrl + phase + second half of payload directly (zero CB8 hop),
            // interleave phase into p[0..511], push CB1, then drain CB16 -> DRAM/wire.
            cb_reserve_back(1, 2+lookup);
            const uint32_t p = get_write_ptr(1), x = p + dsa_row::coeffs*4;
            noc_async_read_one_packet(ctrl.get_noc_addr(r), ctrl_buf, 64);
            noc_async_read_one_packet(ctrl.get_noc_addr(r, dsa_row::phase_offset), p + 256, 256);
            if (kv) {
                noc_async_read_one_packet(kvnorm, x + 512*4, 512*4);
            } else {
#if RAPIDTT_DSA_QR
                noc_async_read_one_packet(qnorm, x + 1280*4, 1280*4);
#else
                noc_async_read_one_packet(merged.get_noc_addr(r, (32768 + 640)*4), x + 640*4, 640*4);
#endif
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            const auto* meta = reinterpret_cast<const volatile uint32_t*>(ctrl_buf);
            const uint32_t pos = meta[0], slot = meta[1];
            dsa_row::interleave(p);
            settle(p+63*4);
            cb_push_back(1, 2+lookup);

            cb_wait_front(16, 1+lookup);
            const uint32_t out_p = get_read_ptr(16), out_x = out_p + dsa_row::coeffs*4;
            if (pos < RAPIDTT_ATTN_CONTEXT && slot < slots) {
                if (kv) {
#ifdef RAPIDTT_TILED_DRAFT
                    noc_async_write_one_packet(out_x, window.get_noc_addr(r), 512*4);
#else
                    noc_async_write_one_packet(out_x, window.get_noc_addr(slot*160u + mod160(pos)), 512*4);
#endif
                } else {
                    noc_async_write_one_packet(out_p, coeffs.get_noc_addr(r), dsa_row::coeffs*4);
#if RAPIDTT_DSA_QR
                    noc_async_write_one_packet(out_x, qr.get_noc_addr(r), 1280*4);
#endif
                }
#ifdef RAPIDTT_TP
                if (kv) noc_async_write_one_packet(out_x, wire.get_noc_addr(offset+r), 2048);
                else noc_async_write_one_packet(out_p, wire.get_noc_addr(offset + (graph_tasks() >> 1) + (r >> 2), (r & 3u)*512u), 512);
#endif
                noc_async_write_barrier();
            }
            cb_pop_front(16, 1+lookup);
        }
    }
#ifdef RAPIDTT_DSA_TELLS
    // The records of this core are in the packet: say so on the cores that send it, in this launch (v41_direct_send.cpp, board::ready).
    if constexpr (GRAPH_SIDE == 1) {
        constexpr uint32_t at = 8+2*lookup;
        for (uint32_t i = 0; i < RAPIDTT_DSA_TELLS; ++i)
            noc_semaphore_inc(get_noc_addr(graph_arg(at+1+2*i), graph_arg(at+2+2*i), graph_arg(at)), 1);
        noc_async_atomic_barrier();
    }
#endif
    return;
#endif
    for (uint32_t task = graph_first(); task < graph_tasks(); task += graph_stride()) {
        const uint32_t r = seed ? task : task/2;
        const bool kv = seed || task%2;
        if constexpr (GRAPH_SIDE == 0) {
            // CB9 identifies the independent reduction for compute. CB8
            // carries the slot and position to the writer, not through DST.
            cb_reserve_back(9, 1);
            *reinterpret_cast<volatile uint32_t*>(get_write_ptr(9)) = kv;
            settle(get_write_ptr(9));
            cb_push_back(9, 1);
            cb_reserve_back(8, 1);
            cb_reserve_back(0, 2+lookup);
            const uint32_t p = get_write_ptr(0), x = p+dsa_row::coeffs*4;
            noc_async_read(ctrl.get_noc_addr(r), get_write_ptr(8), 64);
            noc_async_read(ctrl.get_noc_addr(r, dsa_row::phase_offset), p+256, 256);
            if (kv) {
                noc_async_read(merged.get_noc_addr(r, seed ? 0 : 34048*4), x, 512*4);
                noc_async_read(kvnorm, x+512*4, 512*4);
            } else {
                noc_async_read(merged.get_noc_addr(r, 32768*4), x, 1280*4);
#if RAPIDTT_DSA_QR
                noc_async_read(qnorm, x+1280*4, 1280*4);
#endif
            }
            noc_async_read_barrier();
            dsa_row::interleave(p);
            settle(p+63*4);
            cb_push_back(8, 1);
            cb_push_back(0, 2+lookup);
        } else {
            cb_wait_front(8, 1);
            const auto* meta = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(8));
            const uint32_t pos = meta[0], slot = meta[1];
            cb_pop_front(8, 1);
            cb_wait_front(16, 1+lookup);
            const uint32_t p = get_read_ptr(16), x = p+dsa_row::coeffs*4;
            if (pos < RAPIDTT_ATTN_CONTEXT && slot < slots) {
                if (kv) {
#ifdef RAPIDTT_TILED_DRAFT
                    // The five proposal rows have private pages, not ring entries.
                    noc_async_write(x, window.get_noc_addr(r), 512*4);
#else
                    noc_async_write(x, window.get_noc_addr(slot*160+pos%160), 512*4);
#endif
                } else {
                    noc_async_write(p, coeffs.get_noc_addr(r), dsa_row::coeffs*4);
#if RAPIDTT_DSA_QR
                    noc_async_write(x, qr.get_noc_addr(r), 1280*4);
#endif
                }
#ifdef RAPIDTT_TP
                if (kv) noc_async_write(x, wire.get_noc_addr(offset+r), 2048);
                else noc_async_write(p, wire.get_noc_addr(offset+graph_tasks()/2 + r/4, r%4*512), 512);
#endif
                noc_async_write_barrier();
            }
            cb_pop_front(16, 1+lookup);
        }
    }
#endif
}
