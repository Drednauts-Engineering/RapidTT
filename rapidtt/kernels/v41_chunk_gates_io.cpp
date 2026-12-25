#include "v41_chunk_io_fence.hpp"
#include "v41_attention_slab.hpp"
#include "v41_hyper_gates.hpp"
#include "v41_input_cast.hpp"
// The gates of 512 rows in one launch: the products, their sums and the function of the gates.
//   Phase 1: both data movers read the streams from L1 and the weights from DRAM. The products stay in this core's L1 (CB16).
//   Barrier: core 0 waits until all cores have their products, and multicasts bias and scale. BRISC goes on by CB11.
//   Phase 2: every core takes the 40 products of its rows from the L1 of the others, reads the sums of the squares with their check, sums, computes the gates
//   and writes them.
// tensors: 0 w, 1 sumsq, 2 slab, 3 scale, 4 bias, 5 gates_out, 6 mailbox;
// args:    7 row0, 8 rows;
// data:    9 s1, 10 p1_first, 11 p1_step, 12 j1, 13 s2, 14 p2, 15 j2, 16 g0, 17 g_cnt,
//          18..37 packed[20] ((c1<<4|sl1)<<16 | (c0<<4|sl0)) for the panel of phase 2
namespace nhc {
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
}  // namespace nhc

void kernel_main() {
    static_assert(noc_index == GRAPH_SIDE);
    constexpr uint32_t splits = 40, tiles = 16, max_batch = 6;
    const uint32_t w = graph_first();
    using namespace hyper_gates;
    constexpr uint32_t fold_pages = 5;
    const uint32_t slab = graph_arg(2);
    const uint32_t box = graph_arg(6);
    const uint32_t row0 = graph_arg(7), rows = graph_arg(8);
    const uint32_t s1 = graph_arg(9), p1_first = graph_arg(10), p1_step = graph_arg(11), j1 = graph_arg(12);
    const uint32_t s2 = graph_arg(13), p2 = graph_arg(14), j2 = graph_arg(15);
    const uint32_t r_start = graph_arg(16), r_cnt = graph_arg(17);
    const uint32_t w_npeers = graph_arg(38);
    const uint32_t n_out = j1 + j2;
    const uint32_t part_base = get_write_ptr(16);
    const uint32_t cb1_base = get_write_ptr(1);
    const uint32_t cb5_base = get_write_ptr(5);

    const uint32_t core_x = w % 11u;
    const bool is_w_side = (core_x < 6u) ? (GRAPH_SIDE == 1) : (GRAPH_SIDE == 0);

    // ---- Phase 1: the streams on both NoCs, and the weights by multicast ----
    if (j1 || j2) {
        if (!is_w_side) {
            if (j1) {
                const uint32_t cnt_e = (j1 + 1u) >> 1;
                for (uint32_t e = 0; e < cnt_e; ++e) {
                    const uint32_t p = p1_first + (2u * e) * p1_step;
                    cb_reserve_back(0, tiles);
                    const uint32_t dst = get_write_ptr(0);
                    for (uint32_t r = 0; r < 32u; ++r) {
                        const uint32_t i = (r + w) & 31u;
                        noc_async_read_one_packet(dsa_l1::at(slab, 0, s1 * rows + 32u * p + i, 1024), dst + i * 1024u, 1024u);
                    }
                    noc_async_read_barrier();
                    cb_push_back(0, tiles);
                }
            }
            if (j2) {
                cb_reserve_back(0, tiles);
                cb_reserve_back(5, tiles);
                const uint32_t dst_x = get_write_ptr(0);
                const uint32_t dst_w = get_write_ptr(5);
                for (uint32_t r = 0; r < 32u; ++r) {
                    const uint32_t i = (r + w) & 31u;
                    noc_async_read_one_packet(dsa_l1::at(slab, 0, s2 * rows + 32u * p2 + i, 1024), dst_x + i * 1024u, 1024u);
                }
                nhc::FastDram wt_fd;
                wt_fd.init(graph_mem(0, 1536));
                for (uint32_t k = 0; k < tiles; ++k) {
                    noc_async_read_one_packet(wt_fd.at(s2 * tiles + k, 0), dst_w + 2048u * k, 1280u);
                    noc_async_read_one_packet(wt_fd.at(s2 * tiles + k, 1280u), dst_w + 2048u * k + 1536u, 256u);
                }
                noc_async_read_barrier();
                cb_push_back(0, tiles);
                cb_push_back(5, tiles);
            }
        } else {
            if (j1) {
                const uint32_t cnt_o = j1 >> 1;
                cb_reserve_back(1, tiles);
                const uint32_t wbase = get_write_ptr(1);
                nhc::FastDram wt_fd;
                wt_fd.init(graph_mem(0, 1536));
                for (uint32_t k = 0; k < tiles; ++k) {
                    noc_async_read_one_packet(wt_fd.at(s1 * tiles + k, 0), wbase + 2048u * k, 1280u);
                    noc_async_read_one_packet(wt_fd.at(s1 * tiles + k, 1280u), wbase + 2048u * k + 1536u, 256u);
                }
                if (cnt_o > 0u) {
                    const uint32_t p = p1_first + p1_step;
                    cb_reserve_back(4, tiles);
                    const uint32_t dst = get_write_ptr(4);
                    for (uint32_t r = 0; r < 32u; ++r) {
                        const uint32_t i = (r + w) & 31u;
                        noc_async_read_one_packet(dsa_l1::at(slab, 0, s1 * rows + 32u * p + i, 1024), dst + i * 1024u, 1024u);
                    }
                    noc_async_read_barrier();
                    cb_push_back(1, tiles);
                    cb_push_back(4, tiles);
                } else {
                    noc_async_read_barrier();
                    cb_push_back(1, tiles);
                }
                for (uint32_t o = 1u; o < cnt_o; ++o) {
                    const uint32_t p = p1_first + (2u * o + 1u) * p1_step;
                    cb_reserve_back(4, tiles);
                    const uint32_t dst = get_write_ptr(4);
                    for (uint32_t r = 0; r < 32u; ++r) {
                        const uint32_t i = (r + w) & 31u;
                        noc_async_read_one_packet(dsa_l1::at(slab, 0, s1 * rows + 32u * p + i, 1024), dst + i * 1024u, 1024u);
                    }
                    noc_async_read_barrier();
                    cb_push_back(4, tiles);
                }
            }
        }
    }

    // Pre-decode the 40 peer L1 cb16 base addresses before waiting on barrier
    uint64_t split_base[splits];
    if (r_cnt) {
        for (uint32_t k = 0; k < splits; k += 2u) {
            const uint32_t packed = graph_arg(18u + (k >> 1));
            const uint32_t e0 = packed & 0xffffu, e1 = packed >> 16;
            const uint32_t c0 = e0 >> 4, sl0 = e0 & 0xfu;
            const uint32_t c1 = e1 >> 4, sl1 = e1 & 0xfu;
            const auto xy0 = get_virtual_coord_from_worker_logical_coord(c0 % 11u, c0 / 11u);
            const auto xy1 = get_virtual_coord_from_worker_logical_coord(c1 % 11u, c1 / 11u);
            split_base[k]      = get_noc_addr(xy0.x, xy0.y, part_base + sl0 * 4096u);
            split_base[k + 1u] = get_noc_addr(xy1.x, xy1.y, part_base + sl1 * 4096u);
        }
    }
    const uint32_t rot = w % splits;
    const uint32_t row_bytes = r_cnt * 64u;
    const uint32_t split_stride = (r_cnt <= 4u) ? 256u : 512u;

#if !GRAPH_SIDE
    // ---- Phase 1 -> Phase 2 Global Barrier + Bias/Scale Multicast (NCRISC, NoC0) ----
    cb_reserve_back(11, 1);
    const uint32_t scr = get_write_ptr(11);
    {
        pcast::Cast<11, 10> B{box + 1040u, 0u, 0u, w};
        if (B.root()) {
            noc_async_read_one_packet(graph_mem(4, gate_words * 4).get_noc_addr(0), scr, gate_words * 4);
            noc_async_read_one_packet(graph_mem(3, 64).get_noc_addr(0), scr + 128u, 64);
            if (n_out) cb_wait_front(16, n_out);
            noc_async_read_barrier();
            B.wait_peers();
            B.publish(scr, 192u);
        } else {
            if (n_out) cb_wait_front(16, n_out);
            B.announce();
            B.collect();
        }
    }
    cb_push_back(11, 1);  // Release local BRISC into Phase 2

    if (r_cnt) {
        invalidate_l1_cache();
        uint32_t bias_c[32], scale_c[3];
        {
            const auto* bp = reinterpret_cast<const volatile uint32_t*>(scr);
            const auto* sp = reinterpret_cast<const volatile uint32_t*>(scr + 128u);
            for (uint32_t i = 0; i < 32u; ++i) bias_c[i] = bp[i];
            for (uint32_t i = 0; i < 3u; ++i) scale_c[i] = sp[i];
        }
        nhc::FastDram sumsq_fd;
        sumsq_fd.init(graph_mem(1, 256));

        const uint32_t off0 = ((r_start & 31u) >> 4) * 2048u + (r_start & 15u) * 64u;
        cb_reserve_back(8, fold_pages);
        const uint32_t dst0 = get_write_ptr(8);
        for (uint32_t i = 0; i < splits; ++i) {
            const uint32_t k = (i + rot >= splits) ? (i + rot - splits) : (i + rot);
            noc_async_read_one_packet(split_base[k] + off0, dst0 + (k >> 3) * 4096u + (k & 7u) * split_stride, row_bytes);
        }
        for (uint32_t rr = 0; rr < r_cnt; ++rr)
            noc_async_read_one_packet(sumsq_fd.at(row0 + r_start + rr, 0), scr + 256u + rr * 192u, 192u);
        noc_async_read_barrier();
        cb_push_back(8, fold_pages);

        cb_wait_front(18, 2);
        invalidate_l1_cache();
        const uint32_t lo_base = get_read_ptr(18);
        const uint32_t hi_base = lo_base + 4096u;
        for (uint32_t rr = 0; rr < r_cnt; ++rr) {
            cb_reserve_back(10, 1);
            auto* tile = reinterpret_cast<volatile uint32_t*>(get_write_ptr(10));
            const auto* lo = reinterpret_cast<const volatile uint32_t*>(lo_base) + rr * 16u;
            const auto* hi = reinterpret_cast<const volatile uint32_t*>(hi_base) + rr * 16u;
            const auto* lanes = reinterpret_cast<const volatile uint32_t*>(scr + 256u + rr * 192u);
            const bool is_bad = (lanes[32] & 0x7fffffffu) != 0u;
            if (__builtin_expect(!is_bad, 1)) {
                for (uint32_t r = 0; r < streams; ++r) {
                    for (uint32_t k = 0; k < 8u; ++k) {
                        const uint32_t i = even(r, k), jj = 8u + streams * r + (k & 3u);
                        tile[i] = lo[k];
                        tile[i + 1u] = (jj < 16u) ? lo[jj] : hi[jj - 16u];
                        tile[bias_at + i] = bias_c[k];
                        tile[bias_at + i + 1u] = bias_c[jj];
                        tile[scale_at + i] = scale_c[k >> 2];
                        tile[scale_at + i + 1u] = scale_c[2];
                    }
                }
            } else {
                for (uint32_t r = 0; r < streams; ++r) {
                    for (uint32_t k = 0; k < 8u; ++k) {
                        const uint32_t i = even(r, k), jj = 8u + streams * r + (k & 3u);
                        tile[i] = 0x7fc00000u;
                        tile[i + 1u] = 0x7fc00000u;
                        tile[bias_at + i] = bias_c[k];
                        tile[bias_at + i + 1u] = bias_c[jj];
                        tile[scale_at + i] = scale_c[k >> 2];
                        tile[scale_at + i + 1u] = scale_c[2];
                    }
                }
            }
            for (uint32_t l = 0; l < 32u; ++l) tile[scratch + 2u * l] = lanes[l];
            cb_push_back(10, 1);
        }
        cb_pop_front(18, 2);
    }
    if (n_out) cb_pop_front(16, n_out);
#else
    // ---- Phase 2 (BRISC, NoC1): wait for global barrier via cb11, gather hi splits, batch drain gates ----
    cb_wait_front(11, 1);
    if (r_cnt) {
        nhc::FastDram gates_fd;
        gates_fd.init(graph_mem(5, gate_words * 4));

        const uint32_t off1 = ((r_start & 31u) >> 4) * 2048u + 1024u + (r_start & 15u) * 64u;
        cb_reserve_back(9, fold_pages);
        const uint32_t dst1 = get_write_ptr(9);
        for (uint32_t i = 0; i < splits; ++i) {
            const uint32_t k = (i + rot >= splits) ? (i + rot - splits) : (i + rot);
            noc_async_read_one_packet(split_base[k] + off1, dst1 + (k >> 3) * 4096u + (k & 7u) * split_stride, row_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(9, fold_pages);

        cb_wait_front(19, r_cnt);
        const uint32_t g_base = get_read_ptr(19);
        invalidate_l1_cache();
        for (uint32_t rr = 0; rr < r_cnt; ++rr) {
            auto* tile = reinterpret_cast<volatile uint32_t*>(g_base + rr * 4096u);
            auto* out = tile + scratch;
            for (uint32_t k = 0; k < 8u; ++k) out[k] = tile[even(0, k)];
            for (uint32_t r = 0; r < streams; ++r)
                for (uint32_t k = 0; k < streams; ++k) out[8u + streams * r + k] = tile[even(r, k) + 1u];
            for (uint32_t k = 24u; k < gate_words; ++k) out[k] = 0u;
            noc_async_write_one_packet((uint32_t)out, gates_fd.at(row0 + r_start + rr, 0), gate_words * 4);
        }
        noc_async_writes_flushed();
        cb_pop_front(19, r_cnt);
        noc_async_write_barrier();
    }
    cb_pop_front(11, 1);
#endif
}
