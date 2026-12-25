#include "v41_chunk_io_fence.hpp"
#include "mcast.hpp"  // one: the eleven senders of a row take turns (rows are on different NoCs)
// The router of 1,024 rows: reads and writes, and the sums over five parts of K.
// - The two data movers of a core have different work: one reads x from the start, the other one loads the weights and writes. In the second row of a part they
//   change their NoCs. 11 cores multicast the weights on each NoC, 12 blocks (384 KiB) on each. All 110 cores read x meanwhile.
// - cb_x has room for two times four tiles. Neighbours start at other banks.
// - The panels 22..31 are divided between two cores above each other, with 6 tiles each.
// - Every part sums once, all at the same time:
//     job==0: sp=0 has g=0 (4 tiles), sp=1 g=1 (4), sp=2 g=2 (4)
//     job==1: sp=3 has g=0/2 (4 tiles), sp=4 g=1 (2), with lines of their own in the mailbox (+112..+192)
// tensors: 0 x, 1 w (480 x 8192 B), 2 logits (M x 384 FP32), 3 mailbox;
// args: 4 panels, 5 debug_addr, 6 request_addr
namespace nrt {
struct FastDram {
    static_assert(NUM_DRAM_BANKS == 8);
    uint64_t base[8];
    uint32_t stride8;
    template<typename Acc>
    inline void init(const Acc& acc) {
        for (uint32_t b = 0; b < 8; ++b) base[b] = acc.get_noc_addr(b, 0);
        stride8 = static_cast<uint32_t>(acc.get_noc_addr(8, 0) - base[0]);
    }
    inline uint64_t at(uint32_t page, uint32_t rem) const {
        return base[page & 7u] + (page >> 3) * stride8 + rem;
    }
};
}  // namespace nrt

void kernel_main() {
    static_assert(noc_index == GRAPH_SIDE);
    constexpr uint32_t lanes = 22, stripes = 12, splits = 5;
    const uint32_t w_id = graph_first(), split = w_id / lanes, lane = w_id % lanes;
    const uint32_t lx = lane % 11u, row_in_split = lane / 11u;
    const uint32_t panels = graph_arg(4);
    const uint32_t bank_rot = (lane + split * 3u) & 31u;
    // row 0 (lane 0..10):  BRISC (NoC1) = t=0 pure x-reader, NCRISC (NoC0) = W-load + Writer
    // row 1 (lane 11..21): NCRISC (NoC0) = t=0 pure x-reader, BRISC (NoC1) = W-load + Writer
    const bool is_reader = (row_in_split == 0u) ? (GRAPH_SIDE == 1) : (GRAPH_SIDE == 0);

    if (is_reader) {
        nrt::FastDram x_fd;
        x_fd.init(graph_mem(0, 5120 * 4));
        auto read_quarter = [&](uint32_t p, uint32_t q) {
            const uint32_t col_off = (split * 1024u + q * 256u) * 4u;
            for (uint32_t qh = 0; qh < 2u; ++qh) {
                cb_reserve_back(0, 4);
                const uint32_t dst = get_write_ptr(0);
                {
                    const uint32_t rbase = 32u * p + qh * 16u;
                    for (uint32_t ri = 0; ri < 16u; ++ri) {
                        const uint32_t r = (ri + bank_rot) & 15u;
                        noc_async_read_one_packet(x_fd.at(rbase + r, col_off), dst + r * 1024u, 1024u);
                    }
                }
                noc_async_read_barrier();
                cb_push_back(0, 4);
            }
        };
        const bool is_paired = (lx < 10u);
        const uint32_t njobs = is_paired ? 2u : 1u;
        for (uint32_t job = 0; job < njobs; ++job) {
            const uint32_t p = (job == 0u) ? lane : (lx + 22u);
            const uint32_t q_start = (job == 0u) ? 0u : (row_in_split * 2u);
            const uint32_t q_end   = (job == 0u) ? 4u : (q_start + 2u);
            for (uint32_t q = q_start; q < q_end; ++q) read_quarter(p, q);
        }
    } else {
        // W-load (12 blocks on NoC0 via row 0 + 12 blocks on NoC1 via row 1) then Writer.
        const uint32_t box = graph_arg(3);
        {
            // Assign 24 blocks evenly: row 0 (lane 0..10) owns 0..10 + 22 (on lane 10);
            //                          row 1 (lane 11..21) owns 11..21 + 23 (on lane 21).
            uint32_t blks[2] = {lane, (lane == 10u) ? 22u : 23u};
            const uint32_t blk_cnt = (lx == 10u) ? 2u : 1u;
            auto* count_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 0u);
            auto* ready_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 16u);
            auto* one_sem   = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 32u);
            const auto lo = get_virtual_coord_from_worker_logical_coord(0u, 2u * split);
            const auto hi = get_virtual_coord_from_worker_logical_coord(10u, 2u * split + 1u);
            const uint64_t root_count_addr = get_noc_addr(lo.x, lo.y, box + 0u);
            const uint64_t mcast_ready_addr = get_noc_multicast_addr(lo.x, lo.y, hi.x, hi.y, box + 16u);

            auto barrier_22 = [&]() {
                if (lane == 0u) {
                    noc_semaphore_wait(count_sem, lanes - 1u);
                    noc_semaphore_set(count_sem, 0u);
                    noc_semaphore_set(one_sem, 1u);
                    mcast::flag(box + 32u, mcast_ready_addr, lanes - 1u);
                    noc_async_write_barrier();
                    noc_semaphore_set(one_sem, 0u);
                } else {
                    noc_semaphore_inc(root_count_addr, 1u);
                    noc_async_atomic_barrier();
                    noc_semaphore_wait(ready_sem, 1u);
                    noc_semaphore_set(ready_sem, 0u);
                }
            };

            nrt::FastDram w_fd;
            w_fd.init(graph_mem(1, 8192));
            cb_reserve_back(3, 384);
            const uint32_t wbase = get_write_ptr(3);
            for (uint32_t bi = 0; bi < blk_cnt; ++bi) {
                const uint32_t blk = blks[bi];
                const uint32_t g = blk >> 3, kg = blk & 7u;
                const uint32_t dst_blk = wbase + (g * 128u + kg * 16u) * 2048u;
                for (uint32_t s = 0; s < 4u; ++s) {
                    const uint32_t grp = (4u * g + s) * 5u + split;
                    const uint32_t pg = (grp << 3) | ((kg + grp) & 7u);
                    for (uint32_t kk = 0; kk < 4u; ++kk)
                        noc_async_read_one_packet(w_fd.at(pg, kk * 2048u), dst_blk + (kk * 4u + s) * 2048u, 2048u);
                }
            }
            noc_async_read_barrier();
            barrier_22();
            {
                // The trees of the eleven senders in this row meet, so they take turns.
                auto* turn = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 208u);
                if (lx) {
                    noc_semaphore_wait(turn, 1u);
                    noc_semaphore_set(turn, 0u);
                }
                for (uint32_t bi = 0; bi < blk_cnt; ++bi) {
                    const uint32_t blk = blks[bi];
                    const uint32_t g = blk >> 3, kg = blk & 7u;
                    const uint32_t addr0 = wbase + (g * 128u + kg * 16u) * 2048u;
                    for (uint32_t off = 0; off < 32768u; off += 8192u) {
                        const uint64_t maddr = GRAPH_SIDE
                            ? get_noc_multicast_addr(hi.x, hi.y, lo.x, lo.y, addr0 + off)
                            : get_noc_multicast_addr(lo.x, lo.y, hi.x, hi.y, addr0 + off);
                        mcast::write(addr0 + off, maddr, 8192u, lanes - 1u);
                    }
                }
                noc_async_write_barrier();
                if (lx < 10u) {
                    const auto next = get_virtual_coord_from_worker_logical_coord(lx + 1u, 2u * split + row_in_split);
                    noc_semaphore_inc(get_noc_addr(next.x, next.y, box + 208u), 1u);
                    noc_async_atomic_barrier();
                }
            }
            barrier_22();
            cb_push_back(3, 384);
        }

        nrt::FastDram out_fd, req_fd;
        out_fd.init(graph_mem(2, stripes * 128u));  // logits: (M, 384) FP32 = 1536 B/row
        req_fd.init(graph_mem(6, 2048));
        const uint32_t ht_base = get_write_ptr(5);
        const uint32_t lt_base = get_write_ptr(6);
        const auto peer = get_virtual_coord_from_worker_logical_coord(lx, 2u * split + (1u - row_in_split));
        const uint32_t fold_base = get_write_ptr(11);
        auto* fold_arr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 160u);
        uint32_t col_x[5], col_y[5];
        for (uint32_t s = 0; s < splits; ++s) {
            const auto c = get_virtual_coord_from_worker_logical_coord(lx, 2u * s + row_in_split);
            col_x[s] = c.x;
            col_y[s] = c.y;
        }

        auto patch_bad = [](uint32_t base, uint32_t ntiles, uint32_t bad) {
            if (!bad) return;
            for (uint32_t n = 0; n < ntiles; ++n) {
                const uint32_t tile_addr = base + n * 4096u;
                for (uint32_t r = 0; r < 32u; ++r) {
                    if (!(bad >> r & 1u)) continue;
                    auto* y = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_addr + 2048u * (r >> 4) + 64u * (r & 15u));
                    for (uint32_t i = 0; i < 16u; ++i) { y[i] = 0x7fc00000u; y[256u + i] = 0x7fc00000u; }
                }
            }
            asm volatile("fence rw, rw" ::: "memory");
        };

        // All sum at the same time: owner_list[i] has the sum of the groups i, go_off_list[i] says where its line in the mailbox is.
        auto parallel_fold = [&](uint32_t p, uint32_t ng, const uint32_t* g_list, const uint32_t* own_list,
                                 const uint32_t* go_list, const uint32_t* cb_list,
                                 const uint32_t* nh_list, const uint32_t* hoff_list, uint32_t bad) {
            uint32_t bases[3];
            int32_t my_idx = -1;
            for (uint32_t i = 0; i < ng; ++i) {
                cb_wait_front(cb_list[i], 4);
                bases[i] = get_read_ptr(cb_list[i]);
                patch_bad(bases[i], 2u * nh_list[i], bad);
                if (own_list[i] == split) my_idx = static_cast<int32_t>(i);
            }
            if (my_idx >= 0) {
                const uint32_t go_off = go_list[my_idx];
                for (uint32_t s = 0; s < splits; ++s) {
                    if (s == split) continue;
                    noc_semaphore_inc(get_noc_addr(col_x[s], col_y[s], box + go_off), 1u);
                }
                noc_async_atomic_barrier();
            }
            for (uint32_t k = 0; k < ng; ++k) {
                const uint32_t i = (k + split) % ng;
                const uint32_t own = own_list[i];
                if (own == split) continue;
                auto* fold_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + go_list[i]);
                noc_semaphore_wait(fold_go, 1u);
                noc_semaphore_set(fold_go, 0u);
                const uint32_t r_idx = (split < own) ? split : (split - 1u);
                const uint32_t dst_l1 = fold_base + r_idx * 16384u;
                const uint32_t nh = nh_list[i];
                for (uint32_t h = 0; h < nh; ++h)
                    noc_async_write_one_packet(bases[i] + h * 8192u, get_noc_addr(col_x[own], col_y[own], dst_l1 + h * 8192u), 8192u);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(col_x[own], col_y[own], box + 160u), 1u);
                noc_async_atomic_barrier();
            }
            if (my_idx >= 0) {
                const uint32_t my_g = g_list[my_idx];
                const uint32_t nh = nh_list[my_idx];
                const uint32_t h_off = hoff_list[my_idx];
                noc_semaphore_wait(fold_arr, splits - 1u);
                noc_semaphore_set(fold_arr, 0u);
                cb_reserve_back(11, 16);
                cb_push_back(11, 16);
                for (uint32_t h = 0; h < nh; ++h) {
                    cb_wait_front(12, 2);
                    const uint32_t ubase = get_read_ptr(12);
                    const uint32_t col_off = (4u * my_g + 2u * (h_off + h)) * 128u;
                    for (uint32_t ri = 0; ri < 32u; ++ri) {
                        const uint32_t r = (ri + bank_rot) & 31u;
                        noc_async_write_one_packet(ubase + r * 256u, out_fd.at(32u * p + r, col_off), 256u);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(12, 2);
                }
            }
            for (uint32_t i = 0; i < ng; ++i) cb_pop_front(cb_list[i], 4);
        };

        const bool is_paired = (lx < 10u);
        const uint32_t njobs = is_paired ? 2u : 1u;
        for (uint32_t job = 0; job < njobs; ++job) {
            const uint32_t p = (job == 0u) ? lane : (lx + 22u);
            const uint32_t q_start = (job == 0u) ? 0u : (row_in_split * 2u);
            const uint32_t q_end   = (job == 0u) ? 4u : (q_start + 2u);
            uint32_t bad = 0u;
            for (uint32_t q = q_start; q < q_end; ++q) {
                for (uint32_t t = 0; t < 8u; ++t) {
                    cb_wait_front(4, 1);
                    invalidate_l1_cache();
                    const auto* s = reinterpret_cast<const volatile uint16_t*>(get_read_ptr(4));
                    for (uint32_t j = 0; j < 4u; ++j)
                        if (s[(j >> 1) * 64u + (j & 1u)] & 0x7fffu) bad |= 1u << (4u * t + j);
                    cb_pop_front(4, 1);
                }
                cb_wait_front(8, 8);
                const uint32_t ap = get_read_ptr(8);
                const uint32_t rbase = p * 160u + split * 32u + 8u * q;
                for (uint32_t ki = 0; ki < 8u; ++ki) {
                    const uint32_t kk = (ki + bank_rot) & 7u;
                    noc_async_write_one_packet(ap + kk * 2048u, req_fd.at(rbase + kk, 0u), 2048u);
                }
                noc_async_writes_flushed();
                cb_pop_front(8, 8);
            }
            if (job == 1u) {
                auto* rdy_sem  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 48u);
                auto* arr_sem  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 64u);
                auto* my_bad   = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 80u);
                auto* peer_bad = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 96u);
                noc_semaphore_set(my_bad, bad);
                asm volatile("fence rw, rw" ::: "memory");
                noc_semaphore_inc(get_noc_addr(peer.x, peer.y, box + 48u), 1u);
                noc_async_atomic_barrier();
                noc_semaphore_wait(rdy_sem, 1u);
                noc_semaphore_set(rdy_sem, 0u);
                const uint32_t half_off = row_in_split * (16u * 2048u);
                for (uint32_t off = 0; off < 32768u; off += 8192u) {
                    noc_async_write_one_packet(ht_base + half_off + off, get_noc_addr(peer.x, peer.y, ht_base + half_off + off), 8192u);
                    noc_async_write_one_packet(lt_base + half_off + off, get_noc_addr(peer.x, peer.y, lt_base + half_off + off), 8192u);
                }
                noc_async_write_one_packet(box + 80u, get_noc_addr(peer.x, peer.y, box + 96u), 4u);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(peer.x, peer.y, box + 64u), 1u);
                noc_async_atomic_barrier();
                noc_semaphore_wait(arr_sem, 1u);
                noc_semaphore_set(arr_sem, 0u);
                invalidate_l1_cache();
                bad |= *peer_bad;
                noc_semaphore_set(my_bad, 0u);
                noc_semaphore_set(peer_bad, 0u);
                cb_reserve_back(9, 1);
                cb_push_back(9, 1);
            }
            if (job == 0u) {
                static constexpr uint32_t gl[3] = {0u, 1u, 2u};
                static constexpr uint32_t ol[3] = {0u, 1u, 2u};
                static constexpr uint32_t go[3] = {112u, 128u, 144u};
                static constexpr uint32_t cl[3] = {10u, 13u, 16u};
                static constexpr uint32_t nl[3] = {2u, 2u, 2u};
                static constexpr uint32_t hl[3] = {0u, 0u, 0u};
                parallel_fold(p, 3u, gl, ol, go, cl, nl, hl, bad);
            } else if (row_in_split == 0u) {
                static constexpr uint32_t gl[2] = {0u, 1u};
                static constexpr uint32_t ol[2] = {3u, 4u};
                static constexpr uint32_t go[2] = {176u, 192u};
                static constexpr uint32_t cl[2] = {10u, 13u};
                static constexpr uint32_t nl[2] = {2u, 1u};
                static constexpr uint32_t hl[2] = {0u, 0u};
                parallel_fold(p, 2u, gl, ol, go, cl, nl, hl, bad);
            } else {
                static constexpr uint32_t gl[2] = {2u, 1u};
                static constexpr uint32_t ol[2] = {3u, 4u};
                static constexpr uint32_t go[2] = {176u, 192u};
                static constexpr uint32_t cl[2] = {16u, 13u};
                static constexpr uint32_t nl[2] = {2u, 1u};
                static constexpr uint32_t hl[2] = {0u, 1u};
                parallel_fold(p, 2u, gl, ol, go, cl, nl, hl, bad);
            }
        }
        noc_async_write_barrier();
    }
}
