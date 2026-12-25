#include "v41_chunk_io_fence.hpp"
#include "v41_chunk_expert_partial.hpp"
#include "v41_expert_fold.hpp"

namespace u6rank {
struct FastDram {
    static_assert(NUM_DRAM_BANKS == 8);
    uint64_t base[8];
    uint32_t stride8;
    // noc: the NoC that reads or writes with these addresses. Each bank has an endpoint per NoC, and both NoCs must not meet on one.
    template<typename Acc>
    inline void init(const Acc& acc, uint8_t noc = noc_index) {
        for (uint32_t b = 0; b < 8u; ++b) base[b] = acc.get_noc_addr(b, 0u, noc);
        stride8 = static_cast<uint32_t>(acc.get_noc_addr(8u, 0u, noc) - base[0]);
    }
    inline uint64_t at(uint32_t page, uint32_t rem = 0u) const {
        return base[page & 7u] + (page >> 3) * stride8 + rem;
    }
};
}  // namespace u6rank

// 1. A core has tasks [t_lo, t_hi) behind each other, and reads the words of a row once for all of them.
// 2. Both data movers fill CB0, one of them hands it on. They meet in lines of their own in its first pad.
// 3. BRISC writes the results of the task before while it waits for the reads of this one.
void kernel_main() {
    using namespace expert_fold;
    constexpr uint32_t output = 4 + owner;
    constexpr uint32_t reply_pitch = pitch;
    constexpr uint32_t dst_pitch = reply_pitch;
    const uint32_t W = graph_stride(), w = graph_first(), T = graph_tasks();
    const uint32_t q_div = T / W, q_rem = T - q_div * W;
    const uint32_t t_lo = w * q_div + (w < q_rem ? w : q_rem);
    const uint32_t n_tasks = q_div + (w < q_rem ? 1u : 0u);
    if (!n_tasks) return;

    const uint32_t cb0_base = get_write_ptr(0);
    // [14336, 14464): r_sync (written only by NCRISC); [14464, 14528): w_sync (written only by BRISC).
    // Strictly inside unused CB0[0] pad [14336, 16192) (payload <= 6*2048 = 12288, meta_at = 16192).
    auto* r_sync = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb0_base + 14336u);
    auto* w_sync = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb0_base + 14464u);

#if !GRAPH_SIDE
    const auto route = graph_mem(0, 128);
    const auto map0 = graph_mem(1, 64);
    // [0] for the reads of this half, [1] for those that it leaves to the other half, which is on the other NoC.
    u6rank::FastDram packet_f[2], y0_f[2], reply_f[2];
    for (uint8_t other = 0; other < 2; ++other) {
        const uint8_t noc = noc_index ^ other;
        packet_f[other].init(graph_mem(2, pitch), noc);
        y0_f[other].init(graph_mem(3, width * 4), noc);
        if constexpr (owner) {
            reply_f[other].init(graph_mem(4, reply_pitch), noc);
        }
    }
    const uint32_t rank = graph_arg(output + 1), limit = 32 * slots;

    uint32_t loaded_row = 0xffffffffu;
    uint32_t c_ids[16], c_idx0[16], c_idx1[16];
    uint32_t c_count = 0u, c_orig = 0u;
    bool c_dead = false, c_bad = false;
    // Per-row precomputed term list: kind 0=y0(idx0[6+s]), 1=peer(s), 2=reply
    uint8_t term_kind[8];
    uint32_t term_arg[8];

    // Zero sync lines before pushing k==0 (guaranteed visible before BRISC wakes on CB16[0]).
    r_sync[17] = 0u;
    w_sync[0] = 0u;
    asm volatile("" ::: "memory");

    for (uint32_t k = 0; k < n_tasks; ++k) {
        const uint32_t t = t_lo + k;
        const uint32_t row = t / strips, col = (t - row * strips) * lanes;
        const uint32_t frame = (row >> 5) * (1u + 320u * slots);
        cb_reserve_back(0, tiles);
        const uint32_t base = get_write_ptr(0), meta = base + meta_at * 4u;
        auto* ids_out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta);

        if (row != loaded_row) {
            noc_async_read_one_packet(route.get_noc_addr(row), meta, 64);
            noc_async_read_one_packet(map0.get_noc_addr(row), meta + 64u, 64);
#ifndef EP_SOLO
            noc_async_read_one_packet(packet_f[0].at(frame, (row & 31u) * 64u), meta + 128u, 64);
#endif
            noc_async_read_barrier();
            invalidate_l1_cache();
            const auto* m_src = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(meta);
            for (uint32_t i = 0; i < 16u; ++i) {
                c_ids[i] = m_src[i];
                c_idx0[i] = m_src[16u + i];
#ifdef EP_SOLO
                c_idx1[i] = missing;    // a hub without a leaf: there is no packet, and nothing to read in its place
#else
                c_idx1[i] = m_src[32u + i];
#endif
            }
            loaded_row = row;
            c_orig = 0u;
            c_dead = (c_ids[13] != 0u);
            c_bad = (c_ids[12] != 0u);
            c_count = c_bad ? missing : 0u;
            for (uint32_t s = 0; s < slots && !c_bad && !c_dead; ++s) {
                const uint32_t id = c_ids[s];
                if (id >= 384u) { c_bad = true; c_count = missing; break; }
                if ((id & 1u) != rank) continue;
                const uint32_t a = c_idx0[s], b = c_idx1[s];
                ++c_orig;
                const bool first = (a != missing);
                if ((first && b != missing) || (first ? a : b) >= limit) {
                    c_bad = true; c_count = missing; break;
                }
                term_kind[c_count] = first ? 0u : 1u;
                term_arg[c_count] = first ? c_idx0[6u + s] : s;
                ++c_count;
            }
            if (owner && !c_bad && c_orig < slots) {
                term_kind[c_count] = 2u;
                term_arg[c_count] = 0u;
                ++c_count;
            }
        }

        const uint32_t count = c_count;
        uint32_t n_odd = 0u;
        const bool dual = (k > 0u);
        if (count != missing) {
            const uint32_t row_off_base = ((row & 31u) * slots);
            const uint32_t rep_off = (row * width + col) * 4u;
            const uint32_t col_b = col * 4u;
            for (uint32_t j = 0; j < count; ++j) {
                uint64_t addr;
                const bool other = dual && (j & 1u);
                const uint8_t kd = term_kind[j];
                if (kd == 0u) {
                    addr = y0_f[other].at(term_arg[j], col_b);
                } else if (kd == 1u) {
                    const uint32_t s = term_arg[j];
                    const uint32_t p_off = (row_off_base + s) * (width * 4u) + col_b;
                    addr = packet_f[other].at(frame + 1u + p_off / pitch, p_off % pitch);
                } else {
                    if constexpr (owner) {
                        addr = reply_f[other].at(rep_off / reply_pitch, rep_off % reply_pitch);
                    } else {
                        addr = 0u;
                    }
                }
                const uint32_t dst_a = base + j * bytes;
                if (other) {
                    r_sync[n_odd * 3u + 0u] = static_cast<uint32_t>(addr);
                    r_sync[n_odd * 3u + 1u] = static_cast<uint32_t>(addr >> 32);
                    r_sync[n_odd * 3u + 2u] = dst_a;
                    ++n_odd;
                } else {
                    noc_async_read_one_packet(addr, dst_a, bytes);
                }
            }
        }
        if (dual) {
            r_sync[16] = n_odd;
            asm volatile("" ::: "memory");
            r_sync[17] = k;
        }
        noc_async_read_barrier();
        if (dual) {
            while (true) {
                invalidate_l1_cache();
                if (w_sync[0] >= k) break;
            }
        }
        ids_out[0] = count;
        cb_push_back(0, tiles);
    }
#else
    u6rank::FastDram dst_f;
    dst_f.init(graph_mem(output, dst_pitch));
    auto drain_task = [&](uint32_t t) {
        const uint32_t row = t / strips, col = (t - row * strips) * lanes;
        cb_wait_front(16, 1);
        const uint32_t off = (row * width + col) * 4u;
        noc_async_write_one_packet(get_read_ptr(16), dst_f.at(off / dst_pitch, off % dst_pitch), bytes);
        noc_async_writes_flushed();
        cb_pop_front(16, 1);
    };
    // Task k == 0: drain CB16[0] first so NCRISC's zeroing of r_sync/w_sync is guaranteed visible.
    drain_task(t_lo);
    // 1-task shifted Dual-NoC pipeline with opportunistic CB16 drain overlapped during r_sync wait.
    uint32_t drained_k = 1u;  // next task index k to drain from CB16
    for (uint32_t k = 1u; k < n_tasks; ++k) {
        while (true) {
            invalidate_l1_cache();
            if (r_sync[17] >= k) break;
            if (drained_k < k && cb_pages_available_at_front(16, 1)) {
                drain_task(t_lo + drained_k);
                ++drained_k;
            }
        }
        const uint32_t n_odd = r_sync[16];
        for (uint32_t i = 0; i < n_odd; ++i) {
            const uint64_t addr = (static_cast<uint64_t>(r_sync[i * 3u + 1u]) << 32) | r_sync[i * 3u + 0u];
            noc_async_read_one_packet(addr, r_sync[i * 3u + 2u], bytes);
        }
        if (n_odd) noc_async_read_barrier();
        asm volatile("" ::: "memory");
        w_sync[0] = k;

        if (k >= 2u && drained_k < k) {
            drain_task(t_lo + drained_k);
            ++drained_k;
        }
    }
    while (drained_k < n_tasks) {
        drain_task(t_lo + drained_k);
        ++drained_k;
    }
    noc_async_write_barrier();
#endif
}
