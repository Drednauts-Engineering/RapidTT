#include "v41_attention_products.hpp"
#include "v41_attention_slab.hpp"
#include "mcast.hpp"  // one: core (0, 0)
#include "v41_attention_heads.hpp"
#if defined(RAPIDTT_CRUSH_ROTATE) || defined(RAPIDTT_CRUSH_BUNDLE)
#include "v41_rope.hpp"
#endif

#ifndef __riscv
#ifndef noc_async_read_one_packet
#define noc_async_read_one_packet noc_async_read
#endif
#ifndef noc_async_write_one_packet
#define noc_async_write_one_packet noc_async_write
#endif
#endif

// One launch for one or all parts of the card, on 11x10 cores. Every row has the workers of v41_attention_heads.hpp, and all 110 take part in stage 0:
// - Stage 0: the pages of each slot's window come into CB10 of the first 80 cores, one for each NoC and slot. Meanwhile Q is rotated (CB13 -> CB24/25 ->
//   dsa_l1::q). It is read back only after the panels of the live keys have become tiles (CB6/7 -> CB20/21 -> dsa_l1::keys). The coefficients are fetched with
//   Q.
// - Stage 1 (QK): the columns < live. Q and K come in chunks of 4 tiles, P goes straight to CB2 of the softmax.
// - Stage 2 (softmax): 4 workers in a row for each part, one strip of four heads each. P goes to dsa_l1::p.
// - Stage 3 (PV): the workers with columns. V is read ahead, P comes in chunks of 4 tiles.
// - The last two columns have the phases in CB13. A column goes from DST straight to BF16 (CB22/23) and from there to dsa_l1::middle: no other core rotates it
//   back. Four semaphores of 16 B in signals(g), one after the other:
//   Stage 0 Barrier 1: slot 0 (row tree) -> slot 1 (root) -> slot 2 (window and Q ready)
//   Stage 0 Barrier 2: slot 0 (row tree) -> slot 1 (root) -> slot 3 (mcast keys ready)
//   Stages 1..3: slot 2 (Softmax->QK), slot 0 (QK->Softmax), slot 1 (Softmax->PV).
namespace crush {
// Places of cores (0..109) and in the slab of L1 (0..4095) without a division, for which the RISC-V has no instruction.
inline uint64_t worker_addr(uint32_t idx, uint32_t addr) {
    const uint32_t y = (idx * 5958u) >> 16;
    const uint32_t x = idx - y * 11u;
    const auto c = get_virtual_coord_from_worker_logical_coord(x, y);
    return get_noc_addr(c.x, c.y, addr);
}

inline uint64_t l1_at(uint32_t base, uint32_t plane, uint32_t idx, uint32_t bytes) {
    const uint32_t pg = (idx * 9533u) >> 20;
    const uint32_t w = idx - pg * 110u;
    return worker_addr(w, base + plane * dsa_l1::page + pg * bytes);
}

inline uint64_t l1_keys(uint32_t base, uint32_t panel, uint32_t k) {
    return l1_at(base, dsa_l1::kv, panel * 16u + k, dsa_l1::page);
}

inline uint64_t l1_tile(uint32_t base, uint32_t plane, uint32_t idx) {
    return l1_at(base, plane, idx, 2048u);
}

inline void signal_slot(uint32_t first, uint32_t count, uint32_t slot, uint32_t shift = 0) {
    const uint32_t sem = graph_arg(3) + slot * 16;
    for (uint32_t j = 0; j < count; ++j) {
        const uint32_t idx = first + ((j + shift) % count);
        noc_semaphore_inc(worker_addr(idx, sem), 1);
    }
}

inline void await_count(uint32_t n, uint32_t slot) {
    auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(graph_arg(3) + slot * 16);
    noc_semaphore_wait(p, n);
    noc_semaphore_set(p, 0);
}

inline void sync_sides() {
    if constexpr (!GRAPH_SIDE) {
        cb_reserve_back(8, 1);
        cb_push_back(8, 1);
    } else {
        cb_wait_front(8, 1);
        cb_pop_front(8, 1);
    }
}

#if defined(RAPIDTT_CRUSH_ROTATE) || defined(RAPIDTT_CRUSH_BUNDLE)
inline void sync_br_to_nc() {
    if constexpr (GRAPH_SIDE) {
        cb_reserve_back(11, 1);
        cb_push_back(11, 1);
    } else {
        cb_wait_front(11, 1);
        cb_pop_front(11, 1);
    }
}
#endif

#ifdef RAPIDTT_CRUSH_BUNDLE
// Task t within this launch: dsa_l1::raw starts at the requested piece, but scratch q and p always start at zero.
constexpr uint32_t query_row(uint32_t t) { return t / (16 * parts); }
constexpr uint32_t query_tile(uint32_t t) {
    return parts == 1 ? t : t / 16 % parts * dsa_l1::part + query_row(t) * 16 + t % 16;
}

struct RowInfo {
    uint16_t pos_page, lpos_base;
    uint16_t slot, owner;                  // owner: the slot's index among the live slots, for CB10
    uint32_t local, n;

    // A ring of 160 physical pages. The last visible entry can stand beyond a hole in the ring.
    bool needs(uint32_t page) const {
        const uint32_t delta = page < lpos_base ? page + 160 - lpos_base : page - lpos_base;
        return page == pos_page || delta + 1 < local;
    }
};

// 2-level row-tree + 11x10 multicast barrier on NCRISC (NoC 0), strictly preserving signals(g)==0.
inline void barrier_all(uint32_t i, uint32_t mcast_slot, uint32_t one_addr) {
    const uint32_t y = (i * 5958u) >> 16;
    const uint32_t x = i - y * 11u;
    const uint32_t sem0 = graph_arg(3) + 0 * 16;
    const uint32_t sem1 = graph_arg(3) + 1 * 16;
    const uint32_t sem_m = graph_arg(3) + mcast_slot * 16;
    if (x != 0) {
        noc_semaphore_inc(worker_addr(y * 11u, sem0), 1);
    } else {
        const auto lo = get_virtual_coord_from_worker_logical_coord(0, 0);
        const auto hi = get_virtual_coord_from_worker_logical_coord(10, 9);
        await_count(10, 0);
        if (y != 0) {
            noc_semaphore_inc(worker_addr(0, sem1), 1);
        } else {
            await_count(9, 1);
            noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr), 1);
            const uint64_t maddr = get_noc_multicast_addr(lo.x, lo.y, hi.x, hi.y, sem_m);
            mcast::flag(one_addr, maddr, 109);
            noc_async_write_barrier();
        }
    }
    if (i != 0) {
        await_count(1, mcast_slot);
    }
}

struct PanelTask {
    uint8_t panel;
    uint8_t r;
    uint8_t col;
};
#endif

inline void header(uint32_t n) {
    cb_reserve_back(9, 1);
    *reinterpret_cast<volatile uint32_t*>(get_write_ptr(9)) = n;
    settle(get_write_ptr(9));
    cb_push_back(9, 1);
}

// Tiles k0..k0+3 of every part stand together in CB0/3, those of the first part first: queries here, scores in load_p_stream.
inline void load_qk_stream(uint32_t row, uint32_t p, uint32_t col, bool need_q) {
    (void)col;
    constexpr uint32_t q_cb = GRAPH_SIDE ? 3 : 0;
    constexpr uint32_t k_cb = GRAPH_SIDE ? 4 : 1;
    const uint32_t slab = graph_arg(1);
    const uint32_t q_first = 16 * row;
    uint32_t q_base = 0;
    if (need_q) {
        cb_reserve_back(q_cb, 20 * parts);
        q_base = get_write_ptr(q_cb);
    }
    for (uint32_t k0 = 0; k0 < 16; k0 += 4) {
        cb_reserve_back(k_cb, 4);
        const uint32_t k_base = get_write_ptr(k_cb);
        for (uint32_t j = GRAPH_SIDE; j < 4; j += 2) {
            const uint32_t k = k0 + j;
            if (need_q) {
                CRUSH_EACH(part, parts) {
                    noc_async_read_one_packet(l1_tile(slab, dsa_l1::q, part * dsa_l1::part + q_first + k),
                                              q_base + (k0 * (parts - 1) + part * 4 + k) * 2048, 2048);
                }
            }
            noc_async_read_one_packet(l1_keys(slab, row * 20 + p, k), k_base + j * 4096, 4096);
        }
        noc_async_read_barrier();
        if (need_q) cb_push_back(q_cb, 4 * parts);
        cb_push_back(k_cb, 4);
    }
    // Pad unused 4 slots of the 20-tile CB0/3 so total Q push = 20 (matches wrap for PV CB0/3).
    if (need_q) cb_push_back(q_cb, 4 * parts);
}

inline void load_p_stream(uint32_t first, uint32_t live) {
    constexpr uint32_t cb = GRAPH_SIDE ? 3 : 0;
    const uint32_t slab = graph_arg(1);
    for (uint32_t k0 = 0; k0 < live; k0 += 4) {
        cb_reserve_back(cb, 4 * parts);
        const uint32_t base = get_write_ptr(cb);
        bool issued = false;
        for (uint32_t j = GRAPH_SIDE; j < 4; j += 2) {
            const uint32_t k = k0 + j;
            if (k >= live) break;
            CRUSH_EACH(part, parts) {
                noc_async_read_one_packet(l1_tile(slab, dsa_l1::p, part * 160 + first + k), base + (part * 4 + j) * 2048, 2048);
            }
            issued = true;
        }
        if (issued) noc_async_read_barrier();
        cb_push_back(cb, 4 * parts);
    }
}

inline void load_v(uint32_t row, uint32_t col, uint32_t depth) {
    constexpr uint32_t cb = GRAPH_SIDE ? 4 : 1;
    const uint32_t slab = graph_arg(1);
    for (uint32_t k0 = 0; k0 < depth; k0 += 4) {
        cb_reserve_back(cb, 4);
        const uint32_t base = get_write_ptr(cb);
        bool issued = false;
        for (uint32_t j = GRAPH_SIDE; j < 4; j += 2) {
            const uint32_t k = k0 + j;
            if (k >= depth) break;
            noc_async_read_one_packet(l1_keys(slab, row * 20 + k, col), base + j * 4096, 4096);
            issued = true;
        }
        if (issued) noc_async_read_barrier();
        cb_push_back(cb, 4);
    }
}

inline void write_softmax_p(uint32_t row, uint32_t strip, uint32_t live) {
    constexpr uint32_t wcb = GRAPH_SIDE ? 18 : 19;
    const uint32_t slab = graph_arg(1);
    const uint32_t start = (strip * 5) % live;
    // A tile of scores has the four strips of a part.
    const uint32_t first = 20 * row + (parts > 1 ? strip / 4 * 160 : 0), part = parts > 1 ? strip % 4 : strip;
    cb_wait_front(wcb, pages);
    const uint32_t wbase = get_read_ptr(wcb);
    bool wr = false;
    for (uint32_t i = GRAPH_SIDE; i < live; i += 2) {
        const uint32_t p = i + start < live ? i + start : i + start - live;
        const auto dst = l1_tile(slab, dsa_l1::p, first + p) + part * 256;
        noc_async_write_one_packet(wbase + (1 + 2 * p) * 256, dst, 256);
        noc_async_write_one_packet(wbase + (2 + 2 * p) * 256, dst + 1024, 256);
        wr = true;
    }
    if (wr) noc_async_write_barrier();
    cb_pop_front(wcb, pages);
    sync_sides();
    if constexpr (GRAPH_SIDE) {
        signal_slot(row * wide, columns, 1, strip * 4);
    }
}

#ifdef RAPIDTT_CRUSH_ROTATE
// The last column of a worker is the only one that can need the inverse rotation. Reuse the empty Q input CB.
inline void ask_phase(uint32_t row, uint32_t col) {
    cb_reserve_back(13, 1);
    const uint32_t offset = dsa_row::phase_offset + (col - 14) * 64;
    const uint32_t to = get_write_ptr(13) + 512;
    const auto ctrl = graph_mem(0, 1024);
    noc_async_read_one_packet(ctrl.get_noc_addr(row, offset), to, 64);
    noc_async_read_one_packet(ctrl.get_noc_addr(row, offset + 128), to + 64, 64);
}

// Two faces of eight (cos,sin) pairs, each line repeated for four heads. The SFPU reuses these for every four heads.
inline void phases() {
    auto* words = reinterpret_cast<volatile uint32_t*>(get_write_ptr(13));
    for (uint32_t i = 0; i < 16; ++i) {
        const uint32_t c = words[128 + i], s = words[144 + i];
        const uint32_t offset = i / 8 * 64 + i % 8 * 2;
        for (uint32_t j = 0; j < 4; ++j) {
            words[offset + j * 16] = c;
            words[offset + j * 16 + 1] = s;
        }
    }
    settle(get_write_ptr(13)+127*4);
    cb_push_back(13, 1);
}

// Half of a worker's column on each NoC. Lines for head h are 32 bytes apart within each of the two faces of the tile;
// their destination has room for all batch_m rows (including zero padding) between the faces.
inline void write_column(uint32_t row, uint32_t col) {
    constexpr uint32_t out = GRAPH_SIDE ? 22 : 23, batch_m = RAPIDTT_ATT_L1, stride = batch_m * 32;
    static_assert(batch <= batch_m && batch_m <= 8 && dsa_l1::page == 4096);
    cb_wait_front(out, parts);
    stamp(19);
    const uint32_t src = get_read_ptr(out), slab = graph_arg(1);
    for (uint32_t j = 0; j < 8; ++j) {
        const uint32_t h = ((j + col) & 7) * 2 + GRAPH_SIDE;
        CRUSH_EACH(part, parts) {
            const uint32_t offset = (((piece + part) * 16 + h) * 32 + 2 * col) * stride;
            const uint32_t page = offset / dsa_l1::page, turn = dsa_l1::parts > 1 ? page / 110 : 0;
            const uint64_t dst = worker_addr(page - 110 * turn, slab + (dsa_l1::h + turn) * dsa_l1::page + offset % dsa_l1::page + row * 32);
            const uint32_t line = src + part * 2048 + h * 32;
            noc_async_write_one_packet(line, dst, 32);
            noc_async_write_one_packet(line + 512, dst + stride, 32);
            if constexpr (batch < batch_m) {
                if (row + 1 == batch) {
                    noc_async_write_one_packet(MEM_ZEROS_BASE, dst + 32, (batch_m - batch) * 32);
                    noc_async_write_one_packet(MEM_ZEROS_BASE, dst + stride + 32, (batch_m - batch) * 32);
                }
            }
        }
    }
    noc_async_write_barrier();
    cb_pop_front(out, parts);
}
#endif
}  // namespace crush

void kernel_main() {
    using namespace crush;
    stamp(0);
    const uint32_t i = graph_first();
    const uint32_t slab = graph_arg(1);
    const uint32_t cb2_base = get_write_ptr(2);
    uint32_t n = 0;

#ifdef RAPIDTT_CRUSH_BUNDLE
    {
        const uint32_t cb10_base = get_write_ptr(10);
        const uint32_t cb12_base = get_write_ptr(12);
        const uint32_t cb13_base = get_write_ptr(13);
        const auto coeff_mem = graph_mem(6, 512);
        const auto win_mem = graph_mem(7, 2048);

        // Both halves of the rotation input have transaction 1. Issue the window requests before waiting for either half.
        if (i < queries) {
            noc_async_read_set_trid(1);
            for (uint32_t t = i, to = cb13_base; t < queries; t += 110, to += 4096) {
                if constexpr (!GRAPH_SIDE) {
                    cb_reserve_back(13, t / 110 + 1);
                    noc_async_read_one_packet(coeff_mem.get_noc_addr(query_row(t)), to, 512);
                } else {
                    noc_async_read_one_packet(l1_tile(slab, dsa_l1::raw, piece * dsa_l1::part + query_tile(t)), to + 512u, 2048);
                }
            }
            noc_async_read_set_trid(0);
        }
        stamp(1);
        invalidate_l1_cache();
        const auto* rows = reinterpret_cast<const volatile uint32_t*>(graph_arg(4));  // v41_attention_controls.cpp
        stamp(3);
        constexpr uint32_t max_panels = piece ? 0 : RAPIDTT_CRUSH_BUNDLE;
        RowInfo views[batch];
        // Each of the 160 readers has one page number. A slot can occur in many rows in any order. Fetch the union of
        // what they see, including their own positions, once. A second row of the same slot can need a different page.
        const uint32_t page = i * 2 + GRAPH_SIDE;
        // Owner 7 exists only for eight distinct live slots. With four panels per row, fetch their windows
        // in two groups. Wait for the first group alone before starting its panel reads (independent of Q).
        const bool groups = batch == 8 && max_panels == 4 && rows[7*16+10] == 7;
        bool split = groups;
        if (groups && i < 80) noc_async_read_set_trid(2);
        uint32_t fetched = 0;
        for (uint32_t r = 0; r < batch; ++r) {
            if (groups && i < 80 && r == 4) noc_async_read_set_trid(3);
            const auto* src = rows+16*r;
            auto& v = views[r];
            v.pos_page = src[8];
            v.lpos_base = src[9];
            v.slot = src[1];
            v.owner = src[10];
            v.local = src[11];
            const uint32_t visible = attn::visible(src[12]);
            v.n = v.local ? v.local + (visible > 512 ? 512 : visible) : 0;
            if (v.n <= 96) split = false;
            if (max_panels && i < 80 && v.n && !(fetched & (1u << v.owner)) && v.needs(page)) {
                noc_async_read_one_packet(win_mem.get_noc_addr(v.slot * 160 + page), cb10_base + v.owner * 4096 + GRAPH_SIDE * 2048, 2048);
                fetched |= 1u << v.owner;
            }
        }
        if (groups && i < 80) noc_async_read_set_trid(0);
        if (i < wide * batch) n = views[i / wide].n;

        PanelTask tasks[8];
        uint32_t my_panels = 0, rem = queries % 110u;
        if (split) {
            // All 128 jobs: four rows at a time, then the other four. Every worker with two jobs has
            // one in each group, so it can start the first without waiting for the second group's windows.
            for (uint32_t t = i >= rem ? i - rem : i + 110u - rem; t < 128; t += 110) {
                tasks[my_panels++] = {static_cast<uint8_t>((t >> 4) & 3),
                                      static_cast<uint8_t>((t >> 6) * 4 + ((t >> 2) & 3)),
                                      static_cast<uint8_t>((t & 3) * 4)};
            }
        } else {
            for (uint32_t panel = 0; panel < max_panels; ++panel) {
                const uint32_t first = panel * 32u;
                bool any = false;
                for (uint32_t r = 0; r < batch; ++r) {
                    if (first >= views[r].n) continue;
                    any = true;
                    const uint32_t diff = i >= rem ? i - rem : i + 110u - rem;
                    if (diff < 4u) {
                        tasks[my_panels++] = {static_cast<uint8_t>(panel), static_cast<uint8_t>(r),
                                              static_cast<uint8_t>(diff * 4u)};
                    }
                    rem += 4u;
                    if (rem >= 110u) rem -= 110u;
                }
                if (!any) break;
            }
        }

        if (i < queries) {
            noc_async_read_barrier_with_trid(1);
            sync_br_to_nc();
        }
        stamp(2);
        if constexpr (!GRAPH_SIDE) {
            header((my_panels << 16) | n);
            if (i < queries) cb_push_back(13, queries / 110 + (i < queries % 110));
        }
        stamp(4);
        // Dual-NoC Q-rotate drain -> dsa_l1::q.
        uint32_t q_written = 0;
        for (uint32_t t = i; t < queries; t += 110) {
            constexpr uint32_t q_out_cb = GRAPH_SIDE ? 25 : 24;
            cb_wait_front(q_out_cb, q_written + 1);
            const uint32_t src = get_read_ptr(q_out_cb) + q_written * 4096;
            const uint32_t tile = query_tile(t), qr = tile >> 4, qhead = tile & 15u;     // a row of a part
            for (uint32_t k = GRAPH_SIDE; k < 16; k += 2) {
                const uint64_t dst_base = l1_tile(slab, dsa_l1::q, qr * 16u + k);
                noc_async_write_one_packet_set_state<false>(dst_base, 64);
                const uint32_t lo_addr = static_cast<uint32_t>(dst_base) + qhead * 64u;
                noc_async_write_one_packet_with_state<false>(src + 512u + k * 128u, lo_addr);
                noc_async_write_one_packet_with_state<false>(src + 576u + k * 128u, lo_addr + 1024u);
            }
            ++q_written;
        }
        stamp(7);

        // Publish Q and the first (or only) group of windows after both NoCs have finished them.
        if (q_written) {
            noc_async_write_barrier();
            cb_pop_front(GRAPH_SIDE ? 25 : 24, q_written);
        }
        // Later pieces find all KV tiles in the slab. Only the final barrier (slot 3) is needed, for Q.
        if constexpr (max_panels) {
            if (fetched) {
                if (split) noc_async_read_barrier_with_trid(2);
                else noc_async_read_barrier();
            }
            stamp(21);
            sync_br_to_nc();
            if constexpr (!GRAPH_SIDE) barrier_all(i, 2, cb12_base);
            sync_sides();
            stamp(22);
        }
        constexpr uint32_t in_cb = GRAPH_SIDE ? 7 : 6;
        constexpr uint32_t out_cb = GRAPH_SIDE ? 21 : 20;
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        const uint32_t j_shift = ((i * 7u) & 15u) * 2u;
        auto issue_panel_read = [&](const PanelTask& t) {
            cb_reserve_back(in_cb, 4);
            const uint32_t dst = get_write_ptr(in_cb);
            const auto& view = views[t.r];
            const uint32_t first = static_cast<uint32_t>(t.panel) * 32u;
            const uint32_t col_off = static_cast<uint32_t>(t.col) * 128u;
            if (first >= view.local) {
#if RAPIDTT_ATTN_PREFIX
                const uint32_t dec_base = static_cast<uint32_t>(t.r) * 512u + first - view.local;
                const uint32_t rem_valid = view.n > first ? view.n - first : 0u;
                for (uint32_t s = 0; s < 32; s += 2) {
                    const uint32_t j = ((s + j_shift) & 30u) | GRAPH_SIDE;
                    const uint32_t row_dst = dst + j * 512u;
                    if (j < rem_valid) {
                        noc_async_read_one_packet(l1_tile(slab, dsa_l1::decoded, dec_base + j) + col_off, row_dst, 512);
                    } else {
                        noc_async_read_one_packet(zeros, row_dst, 512);
                    }
                }
#else
                for (uint32_t j = GRAPH_SIDE; j < 32; j += 2) {
                    noc_async_read_one_packet(zeros, dst + j * 512u, 512);
                }
#endif
            } else {
                uint32_t page0 = view.lpos_base + first;
                if (page0 >= 160u) page0 -= 160u;
                const uint32_t loc_end = view.local - first;
                const uint32_t dec_off = static_cast<uint32_t>(t.r) * 512u;
                for (uint32_t s = 0; s < 32; s += 2) {
                    const uint32_t j = ((s + j_shift) & 30u) | GRAPH_SIDE;
                    const uint32_t row_dst = dst + j * 512u;
                    if (j < loc_end) {
                        const uint32_t pos_page = view.pos_page;
                        uint32_t page;
                        if (j + 1u == loc_end) {
                            page = pos_page;
                        } else {
                            page = page0 + j;
                            if (page >= 160u) page -= 160u;
                        }
                        const uint64_t src = worker_addr(page >> 1, cb10_base + view.owner * 4096 + (page & 1u) * 2048 + col_off);
                        noc_async_read_one_packet(src, row_dst, 512);
#if RAPIDTT_ATTN_PREFIX
                    } else if (first + j < view.n) {
                        noc_async_read_one_packet(l1_tile(slab, dsa_l1::decoded, dec_off + first + j - view.local) + col_off, row_dst, 512);
#endif
                    } else {
                        noc_async_read_one_packet(zeros, row_dst, 512);
                    }
                }
            }
        };
        auto read_panel = [&](const PanelTask& t) {
            issue_panel_read(t);
            noc_async_read_barrier();
            cb_push_back(in_cb, 4);
        };

        // Stage 0B: queue up to two panels, then write(t) + read(t+2) + fast_tilize(t+1).
        if (split) {
            const bool early = tasks[0].r < 4;
            if (early) issue_panel_read(tasks[0]);
            if (fetched) noc_async_read_barrier_with_trid(3);
            sync_br_to_nc();
            if constexpr (!GRAPH_SIDE) barrier_all(i, 2, cb12_base);
            sync_sides();
            stamp(23);
            if (early) {
                noc_async_read_barrier();
                cb_push_back(in_cb, 4);
            } else {
                read_panel(tasks[0]);
            }
        } else if (my_panels > 0) read_panel(tasks[0]);
        stamp(5);
        if (my_panels > 1) read_panel(tasks[1]);
        stamp(6);

        for (uint32_t t = 0; t < my_panels; ++t) {
            if (t > 0) {
                noc_async_write_barrier();
                cb_pop_front(out_cb, 4);
            }
            cb_wait_front(out_cb, 4);
            const uint32_t src = get_read_ptr(out_cb);
            const uint32_t p_idx = static_cast<uint32_t>(tasks[t].r) * 20u + tasks[t].panel;
            for (uint32_t k = GRAPH_SIDE; k < 4; k += 2) {
                noc_async_write_one_packet(src + 4096u * k, l1_keys(slab, p_idx, tasks[t].col + k), 4096);
            }
            if (t + 2 < my_panels) {
                read_panel(tasks[t + 2]);
            }
        }
        if (my_panels > 0) {
            noc_async_write_barrier();
            cb_pop_front(out_cb, 4);
        }

        // Every key must have reached the slab before QK begins.
        stamp(8);
        sync_br_to_nc();
        if constexpr (!GRAPH_SIDE) {
            barrier_all(i, 3, cb12_base);
        }
        sync_sides();
        stamp(9);
    }
    if (i >= wide * batch) {
        noc_async_atomic_barrier();
        return;
    }
    const uint32_t row = i / wide, col = i % wide;
    if (!n) {
        noc_async_atomic_barrier();
        return;
    }
#else
    if (i >= wide * batch) return;
    const uint32_t row = i / wide, col = i % wide;
    if constexpr (!GRAPH_SIDE) {
        cb_reserve_back(8, 1);
        const uint32_t addr = get_write_ptr(8);
        noc_async_read(graph_mem(0, 1024).get_noc_addr(row), addr, 64);
        noc_async_read_barrier();
        auto* ctrl = reinterpret_cast<volatile uint32_t*>(addr);
        const tiled::View v(ctrl, graph_arg(4));
#ifdef RAPIDTT_SLOT_CONTEXT
        n = v.pos < RAPIDTT_SLOT_CONTEXT ? v.n : 0u;
#else
        n = v.n;
#endif
        ctrl[0] = n;
        settle(addr);
        cb_push_back(8, 1);
        header(n);
    } else {
        cb_wait_front(8, 1);
        n = *reinterpret_cast<volatile uint32_t*>(get_read_ptr(8));
        cb_pop_front(8, 1);
    }
    if (!n) return;
#endif

    const uint32_t live = (n + 31) / 32;
    const uint32_t qk_workers = live < wide ? live : wide;

    // At t=0 of Stage 1: the Softmax cols reserve CB2, prefetch sinks (trid=6), and signal slot 2 to QK.
    if constexpr (!GRAPH_SIDE) {
        if (col >= soft) {
            cb_reserve_back(2, pages);
            noc_async_read_set_trid(6);
            const uint32_t before = parts > 1 ? (col - soft) / 4 * 64 : 0;       // sinks of the parts before
            noc_async_read(graph_mem(2, 256).get_noc_addr(0, graph_arg(5) + before), cb2_base, 64);
            noc_async_read_set_trid(0);
            signal_slot(row * wide, qk_workers, 2, col - soft);
        }
    }

    // Phase 1: QK across all col < live, 4-tile streamed Q+K, direct-push P -> Softmax CB2.
    if (col < live) {
        bool first_p = true;
        for (uint32_t p = col; p < live; p = next_panel(p, col)) {
            load_qk_stream(row, p, col, first_p);
            first_p = false;
        }
        stamp(10);
        if constexpr (GRAPH_SIDE) {
            await_count(strips, 2);
            for (uint32_t p = col; p < live; p = next_panel(p, col)) {
                const uint32_t part0 = first_part(p, col), count = count_parts(p);
                cb_wait_front(16, parts);
                const uint32_t src = get_read_ptr(16);
                const uint32_t d0 = cb2_base + (1 + 2 * p) * 256;
                const uint32_t d1 = cb2_base + (2 + 2 * p) * 256;
                for (uint32_t j = 0; j < 4 * count; ++j) {
                    const uint32_t strip = (j + col) & (4 * count - 1);
                    const uint32_t part = parts > 1 ? strip & 3u : strip, tile = parts > 1 ? src + strip / 4 * 2048 : src;
                    noc_async_write_one_packet_set_state<false>(worker_addr(row * wide + soft + part0 * 4 + strip, 0), 256);
                    noc_async_write_one_packet_with_state<false>(tile + part * 256, d0);
                    noc_async_write_one_packet_with_state<false>(tile + 1024 + part * 256, d1);
                }
                noc_async_write_barrier();
                cb_pop_front(16, parts);
            }
            signal_slot(row * wide + soft, strips, 0, col & (strips - 1));
            stamp(11);
        }
    }

    // Overlap V prefetch: right after QK, or, on a Softmax col
    // that has a column of V, inside normalize().
    auto values = [&]() {
#ifdef RAPIDTT_CRUSH_ROTATE
        if (!GRAPH_SIDE && col + 2 >= columns) ask_phase(row, col + 16 - columns);
#endif
        for (uint32_t c = col; c < 16; c += columns) load_v(row, c, live);
#ifdef RAPIDTT_CRUSH_ROTATE
        if (!GRAPH_SIDE && col + 2 >= columns) phases();  // the first read barrier in load_v also waits for ctrl
#endif
        stamp(12);
    };
    if (col < soft && col < columns) values();

    // Phase 2: 4-way parallel Softmax for every part (direct CB2 receive -> dsa_l1::p write).
    if (col >= soft) {
        if constexpr (!GRAPH_SIDE) {
            noc_async_read_barrier_with_trid(6);
            const uint32_t part = parts > 1 ? (col - soft) & 3u : col - soft;
            auto* sink = reinterpret_cast<volatile uint32_t*>(cb2_base);
            for (uint32_t h = 4; h > 0; --h) {
                const uint32_t x = sink[part * 4 + h - 1];
                for (uint32_t j = 0; j < 16; ++j) sink[(h - 1) * 16 + j] = x;
            }
            await_count(qk_workers, 0);
            stamp(13);
            cb_push_back(2, pages);
        }
        sync_sides();
        if (col < columns) values();
        write_softmax_p(row, col - soft, live);
        stamp(14);
    }

    // Phase 3: PV (4-tile streamed Dual-NoC P reads overlapped with matmul_tiles).
    if (col < columns) {
        if constexpr (!GRAPH_SIDE) await_count(strips, 1);
        sync_sides();
        stamp(15);
        load_p_stream(20 * row, live);
        stamp(16);
#ifdef RAPIDTT_CRUSH_ROTATE
        for (uint32_t c = col; c < 16; c += columns) write_column(row, c);
#else
        if constexpr (GRAPH_SIDE) {
            static_assert(parts == 1);
            cb_wait_front(16, 1);
            const auto dst = dsa_l1::tile(slab, dsa_l1::pv, 16 * row + col);
            noc_async_write_one_packet(get_read_ptr(16), dst, 2048);
            noc_async_write_barrier();
            cb_pop_front(16, 1);
        }
#endif
    }

    // Drain any deferred atomic semaphore increments before kernel completion.
    noc_async_atomic_barrier();
    stamp(20);
}
