// The data movement of a core that scans 640 columns in each step of the Markov chain (draft_head.py): the product of the
// last token's embedding (K = 256, 20 stripes of BFP4 pages) is added to the logits, and the best three go to the core that
// sends them to the other card. Nothing of a step goes through DRAM. If the rank has one card, a core has two such windows
// (MARKOV_WINDOWS): the weights of both stay in L1, and it scans one after the other.
//   - DM0 (RISCV_0, NoC0): the embedding, 512 B (CB 0), and the left halves of the weights (CB 1)
//   - DM1 (RISCV_1, NoC1): the logits, 2,560 B (CB 2), and the right halves (CB 4), then the best three from CB 17
#include "v41_graph.hpp"
#include "internal/firmware_common.h"
#include "mcast.hpp"  // apart: one sender per row
#ifdef ARCH_BLACKHOLE
#include "internal/tt-1xx/cache.h"
#endif
#ifndef __riscv
#ifndef noc_async_read_one_packet
#define noc_async_read_one_packet noc_async_read
#endif
#ifndef noc_async_write_one_packet
#define noc_async_write_one_packet noc_async_write
#endif
#ifndef noc_async_read_set_trid
#define noc_async_read_set_trid(trid) ((void)(trid))
#endif
#ifndef noc_async_read_barrier_with_trid
#define noc_async_read_barrier_with_trid(trid) ((void)(trid), noc_async_read_barrier())
#endif
#endif

#ifndef MARKOV_SYNC_MULTI
#define MARKOV_SYNC_MULTI 0
#endif
#ifndef MARKOV_ROW_BASE
#define MARKOV_ROW_BASE 0
#endif
#ifndef MARKOV_RESIDENT
#define MARKOV_RESIDENT 0
#endif
#ifndef MARKOV_WINDOWS
#define MARKOV_WINDOWS 1
#endif

namespace {
inline uint32_t marg(uint32_t i) { return get_common_arg_val<uint32_t>(MARKOV_CRA_BASE + i); }
}  // namespace

void kernel_main() {
    constexpr uint32_t width = SAMPLE_WIDTH;
    constexpr uint32_t parts = SAMPLE_PARTS;
    constexpr uint32_t window = 640, windows = MARKOV_WINDOWS, span = windows * window;
    static_assert(parts * span == width && parts <= 108);

    const uint32_t idx = get_absolute_logical_y() * 11u + get_absolute_logical_x();
    // Without draft_head.SYNC_CORES: (6,0) is number 6 and (1,1) number 12.
    const uint32_t part = idx - (idx > 6u ? 1u : 0u) - (idx > 12u ? 1u : 0u);
    if (part >= parts) return;
    const uint32_t base = part * span;

    constexpr uint32_t stripes = span / 32;
    constexpr uint32_t pitch = 4608;  // 8 BFP4_B tiles per 256-col K block
    constexpr uint32_t half = pitch / 2;
    constexpr uint32_t psteps = MARKOV_PERSISTENT_STEPS;
    constexpr uint32_t depth = psteps > 1 ? 8u : 4u;
    constexpr uint32_t slots = MARKOV_RESIDENT ? stripes : (psteps > 1 ? 10u : 6u);
    constexpr uint32_t stage_trid = 15;
    static_assert(depth <= slots && depth <= 13);
    static_assert(psteps == 1 || stripes % slots == 0);
    static_assert(MARKOV_RESIDENT || windows == 1);

    const uint32_t first_stripe = part * stripes;
    constexpr auto xa = TensorAccessorArgs<0, 0>();
    const uint32_t head_addr = marg(3);
    const auto w_acc = TensorAccessor(xa, head_addr, pitch);

    if constexpr (GRAPH_SIDE == 0) {
        // DM0 (RISCV_0, NoC0): overlap token/embed -> CB 0 with left-half BFP4 weight stream -> CB 1.
        const uint32_t w_base = get_write_ptr(1);
        const uint32_t lx = get_absolute_logical_x();
        const uint32_t ly = get_absolute_logical_y();
        const uint32_t mid_addr = marg(7);
        const uint32_t box_addr = marg(8);
        auto* wake_flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box_addr + 480);
        // The first core of a row (lx == 0) passes it on to the right on NoC 0.
        auto row_mcast = [&](uint32_t x0, uint32_t x1, uint32_t src_a, uint32_t dst_a, uint32_t nb) {
            const auto v0 = get_virtual_coord_from_worker_logical_coord(x0, ly);
            if (x0 == x1) {
                noc_async_write_one_packet(src_a, get_noc_addr(v0.x, v0.y, dst_a), nb);
            } else {
                const auto v1 = get_virtual_coord_from_worker_logical_coord(x1, ly);
                mcast::write(src_a, get_noc_multicast_addr(v0.x, v0.y, v1.x, v1.y, dst_a),
                                          nb, x1 - x0 + 1u);
            }
        };
        auto fwd_row = [&](uint32_t src_a, uint32_t dst_a, uint32_t nb) {
            if (ly == 0u) {
                row_mcast(1u, 5u, src_a, dst_a, nb);
                row_mcast(7u, 10u, src_a, dst_a, nb);
            } else if (ly == 1u) {
                row_mcast(2u, 6u, src_a, dst_a, nb);
                row_mcast(7u, 10u, src_a, dst_a, nb);
            } else if (ly < (parts + 1u) / 11u) {
                row_mcast(1u, 6u, src_a, dst_a, nb);
                row_mcast(7u, 10u, src_a, dst_a, nb);
            } else {
                constexpr uint32_t last = (parts + 1u) % 11u;
                row_mcast(1u, last > 6 ? 6u : last, src_a, dst_a, nb);
                if constexpr (last > 6) row_mcast(7u, last, src_a, dst_a, nb);
            }
        };
        for (uint32_t step = 0; step < psteps; ++step) {
#if MARKOV_RESIDENT
            if (step == 0u) {
                cb_reserve_back(1, stripes * 8u);
                for (uint32_t s = 0; s < depth; ++s) {
                    noc_async_read_set_trid(s + 1);
                    noc_async_read(w_acc.get_noc_addr(first_stripe + s, 0), w_base + s * pitch, half);
                }
            }
#else
            cb_reserve_back(1, depth * 8);
            for (uint32_t s = 0; s < depth; ++s) {
                noc_async_read_set_trid(s + 1);
                noc_async_read(w_acc.get_noc_addr(first_stripe + s, 0), w_base + s * pitch, half);
            }
#endif
            // Wait for RX (if lx == 0) or row leader (if lx > 0) to deliver 512B emb[tok[step]] + wake_flag.
            noc_semaphore_wait(wake_flag, step + 1u);
#ifdef ARCH_BLACKHOLE
            invalidate_l1_cache();
#endif
            if (lx == 0u) {
                fwd_row(mid_addr, mid_addr, 512u);
                noc_async_write_barrier();
                fwd_row(box_addr + 480u, box_addr + 480u, 4u);
                noc_async_write_barrier();
            }
            cb_reserve_back(0, 8);
            const auto* emb_src = reinterpret_cast<const volatile uint32_t*>(mid_addr);
            auto* emb_dst = reinterpret_cast<uint32_t*>(get_write_ptr(0));
#pragma GCC unroll 4
            for (uint32_t w = 0; w < 128u; ++w) emb_dst[w] = emb_src[w];
            if (step + 1u == psteps) noc_semaphore_set(wake_flag, 0);
            cb_push_back(0, 8);
#if MARKOV_RESIDENT
            if (step == 0u) {
                uint32_t issued = depth, slot = depth, id_issue = 1, id_push = 1;
                for (uint32_t pushed = 0; pushed < stripes; ++pushed) {
                    noc_async_read_barrier_with_trid(id_push);
                    cb_push_back(1, 8);
                    if (++id_push > depth) id_push = 1;
                    if (issued < stripes) {
                        noc_async_read_set_trid(id_issue);
                        noc_async_read(w_acc.get_noc_addr(first_stripe + issued, 0), w_base + slot * pitch, half);
                        ++issued;
                        ++slot;
                        if (++id_issue > depth) id_issue = 1;
                    }
                }
                noc_async_read_set_trid(0);
            }
#else
            uint32_t issued = depth, slot = depth, id_issue = 1, id_push = 1;
            for (uint32_t pushed = 0; pushed < stripes; ++pushed) {
                noc_async_read_barrier_with_trid(id_push);
                cb_push_back(1, 8);
                if (++id_push > depth) id_push = 1;
                if (issued < stripes) {
                    cb_reserve_back(1, depth * 8);
                    noc_async_read_set_trid(id_issue);
                    noc_async_read(w_acc.get_noc_addr(first_stripe + issued, 0), w_base + slot * pitch, half);
                    ++issued;
                    if (++slot == slots) slot = 0;
                    if (++id_issue > depth) id_issue = 1;
                }
            }
            noc_async_read_set_trid(0);
#endif
        }
    } else {
        // DM1 (RISCV_1, NoC1): overlap logits -> CB 2 with right-half BFP4 weight stream -> CB 4, then emit top-3.
        const auto log_acc = TensorAccessor(xa, marg(0), width * 4);
        const uint32_t w_base = get_write_ptr(4);
        const uint32_t tx_x = marg(5);
        const uint32_t tx_y = marg(6);
        const uint32_t mid_addr = marg(7);
        const uint32_t box_addr = marg(8);
        const auto tx_c = get_virtual_coord_from_worker_logical_coord(tx_x, tx_y);
        const uint64_t tx_mid_dst = get_noc_addr(tx_c.x, tx_c.y, mid_addr + part * windows * 32);
        const uint64_t tx_sem_dst = get_noc_addr(tx_c.x, tx_c.y, box_addr + 480);
        for (uint32_t scan = 0; scan < psteps * windows; ++scan) {
            const uint32_t step = scan / windows, w = scan % windows;
            const uint32_t row = (psteps > 1u || MARKOV_SYNC_MULTI) ? (MARKOV_ROW_BASE + step) : marg(4);
            cb_reserve_back(2, 1);
            noc_async_read_set_trid(stage_trid);
            noc_async_read_one_packet(log_acc.get_noc_addr(row, (base + w * window) * 4), get_write_ptr(2), window * 4);

#if MARKOV_RESIDENT
            if (scan == 0u) {
                cb_reserve_back(4, stripes * 8u);
                for (uint32_t s = 0; s < depth; ++s) {
                    noc_async_read_set_trid(s + 1);
                    noc_async_read(w_acc.get_noc_addr(first_stripe + s, half), w_base + s * pitch + half, half);
                }
                uint32_t issued = depth, slot = depth, id_issue = 1, id_push = 1;
                bool logits_pushed = false;
                for (uint32_t pushed = 0; pushed < stripes; ++pushed) {
                    noc_async_read_barrier_with_trid(id_push);
                    cb_push_back(4, 8);
                    if (++id_push > depth) id_push = 1;
                    if (issued < stripes) {
                        noc_async_read_set_trid(id_issue);
                        noc_async_read(w_acc.get_noc_addr(first_stripe + issued, half), w_base + slot * pitch + half, half);
                        ++issued;
                        ++slot;
                        if (++id_issue > depth) id_issue = 1;
                    } else if (!logits_pushed) {
                        noc_async_read_barrier_with_trid(stage_trid);
                        cb_push_back(2, 1);
                        logits_pushed = true;
                    }
                }
                if (!logits_pushed) {
                    noc_async_read_barrier_with_trid(stage_trid);
                    cb_push_back(2, 1);
                }
                noc_async_read_set_trid(0);
            } else {
                noc_async_read_barrier_with_trid(stage_trid);
                cb_push_back(2, 1);
                noc_async_read_set_trid(0);
            }
#else
            cb_reserve_back(4, depth * 8);
            for (uint32_t s = 0; s < depth; ++s) {
                noc_async_read_set_trid(s + 1);
                noc_async_read(w_acc.get_noc_addr(first_stripe + s, half), w_base + s * pitch + half, half);
            }

            uint32_t issued = depth, slot = depth, id_issue = 1, id_push = 1;
            bool logits_pushed = false;
            for (uint32_t pushed = 0; pushed < stripes; ++pushed) {
                noc_async_read_barrier_with_trid(id_push);
                cb_push_back(4, 8);
                if (++id_push > depth) id_push = 1;
                if (issued < stripes) {
                    cb_reserve_back(4, depth * 8);
                    noc_async_read_set_trid(id_issue);
                    noc_async_read(w_acc.get_noc_addr(first_stripe + issued, half), w_base + slot * pitch + half, half);
                    ++issued;
                    if (++slot == slots) slot = 0;
                    if (++id_issue > depth) id_issue = 1;
                } else if (!logits_pushed) {
                    noc_async_read_barrier_with_trid(stage_trid);
                    cb_push_back(2, 1);
                    logits_pushed = true;
                }
            }
            if (!logits_pushed) {
                noc_async_read_barrier_with_trid(stage_trid);
                cb_push_back(2, 1);
            }
            noc_async_read_set_trid(0);
#endif

            cb_wait_front(17, 1);
#ifdef ARCH_BLACKHOLE
            invalidate_l1_cache();
#endif
            const uint32_t addr = get_read_ptr(17);
            auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
            p[2] = p[64];
            p[3] = p[65];
            p[4] = p[128];
            p[5] = p[129];
            noc_async_write_one_packet(addr, tx_mid_dst + w * 32, 24);
            noc_async_write_barrier();
            noc_semaphore_inc(tx_sem_dst, 1);
            noc_async_atomic_barrier();
            cb_pop_front(17, 1);
        }
    }
}
