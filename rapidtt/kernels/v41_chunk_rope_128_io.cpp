#include "v41_graph.hpp"
// The rotation of 128 queries: scatters them as tiles of 32 queries by 32 features, head by head.
// Eight rows of one head at a time:
//   - The tasks follow the heads: half as many reads of the coefficients, writes of 512 B, and neighbours that take other rows and banks.
//   - BRISC (NoC 1) turns them by copies of 64 B within its L1 (reads and writes in turn, on two command buffers) into CB17, which has room for two, and writes
//     32 times 512 B.

static inline void window_rot_read(uint64_t src_noc, uint32_t dst_l1, uint32_t bytes) {
#ifdef __riscv
    noc_async_read_one_packet(src_noc, dst_l1, bytes);
#else
    noc_async_read(src_noc, dst_l1, bytes);
#endif
}

static inline void window_local64_init() {
#ifdef __riscv
    noc_async_read_one_packet_set_state(get_noc_addr(0u), 64u);
#endif
}

static inline void window_local64(uint32_t src_l1, uint32_t dst_l1) {
#ifdef __riscv
    noc_async_read_one_packet_with_state(src_l1, dst_l1);
#else
    noc_async_read(get_noc_addr(src_l1), dst_l1, 64u);
#endif
}

static inline void window_local_wr64_init() {
#ifdef __riscv
    noc_async_write_one_packet_set_state(get_noc_addr(0u), 64u);
#endif
}

static inline void window_local_wr64(uint32_t src_l1, uint32_t dst_l1) {
#ifdef __riscv
    noc_async_write_one_packet_with_state(src_l1, get_noc_addr(dst_l1));
#else
    noc_async_write(src_l1, get_noc_addr(dst_l1), 64u);
#endif
}

static inline void window_rot_write_sz(uint32_t src_l1, uint64_t dst_noc, uint32_t bytes) {
#ifdef __riscv
    noc_async_write_one_packet(src_l1, dst_noc, bytes);
#else
    noc_async_write(src_l1, dst_noc, bytes);
#endif
}

void kernel_main() {
    const auto coeff = graph_mem(0, 512);
    const auto raw = graph_mem(1, CHUNK_RAW_COLS*4);
    const auto q = graph_mem(2, 2048);
    constexpr uint32_t N_SUB = 2u, G_SHIFT = 3u, K_SHIFT = 10u, HI_OFF = 512u, TMP_SHIFT = 14u;      // for 8 rows

    const uint32_t first = graph_first(), stride = graph_stride(), tasks = graph_tasks();
    if (first >= tasks) return;
    const uint32_t rg_num = tasks >> 4;
    if constexpr (!GRAPH_SIDE) {
#if defined(NUM_DRAM_BANKS) && NUM_DRAM_BANKS == 8
        uint64_t coeff_bank[8], raw_bank[8];
        for (uint32_t b = 0; b < 8u; ++b) {
            coeff_bank[b] = coeff.get_noc_addr(b);
            raw_bank[b] = raw.get_noc_addr(b);
        }
        auto coeff_addr = [&](uint32_t r) -> uint64_t {
            return coeff_bank[r & 7u] + (uint64_t(r >> 3) << 9);
        };
        auto raw_addr = [&](uint32_t r, uint32_t off) -> uint64_t {
            return raw_bank[r & 7u] + uint64_t(r >> 3) * (CHUNK_RAW_COLS * 4u) + off;
        };
#else
        auto coeff_addr = [&](uint32_t r) -> uint64_t { return coeff.get_noc_addr(r); };
        auto raw_addr = [&](uint32_t r, uint32_t off) -> uint64_t { return raw.get_noc_addr(r, off); };
#endif
        for (uint32_t t = first; t < tasks; t += stride) {
            const uint32_t h = t / rg_num, rg = t - h * rg_num;
            const uint32_t r0 = rg << G_SHIFT;
            const uint32_t h_byte = h << 11;
            for (uint32_t sub = 0u; sub < N_SUB; ++sub) {
                const uint32_t rs = r0 + (sub << 2);
                cb_reserve_back(0, 3);
                const uint32_t x = get_write_ptr(0);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    const uint32_t dst_d = x + d * 2560u;
                    window_rot_read(coeff_addr(rs + d), dst_d, 512u);
                    window_rot_read(raw_addr(rs + d, h_byte), dst_d + 512u, 2048u);
                }
                noc_async_read_barrier();
                cb_push_back(0, 3);
            }
        }
    } else {
#if defined(NUM_DRAM_BANKS) && NUM_DRAM_BANKS == 8
        uint64_t q_bank[8];
        for (uint32_t b = 0; b < 8u; ++b) q_bank[b] = q.get_noc_addr(b);
        auto q_addr = [&](uint32_t pg, uint32_t off) -> uint64_t {
            return q_bank[pg & 7u] + (uint64_t(pg >> 3) << 11) + off;
        };
#else
        auto q_addr = [&](uint32_t pg, uint32_t off) -> uint64_t { return q.get_noc_addr(pg, off); };
#endif
        window_local64_init();
        const uint32_t tmp_base = get_write_ptr(17);  // 2 x 16 KiB
        uint32_t slot = 0u;
        uint32_t done_cnt = 0u;
        for (uint32_t t = first; t < tasks; t += stride) {
            const uint32_t h = t / rg_num, rg = t - h * rg_num;
            const uint32_t r0 = rg << G_SHIFT;
            const uint32_t panel = r0 >> 5;
            const uint32_t r_loc = r0 & 31u;
            const uint32_t r_half = r_loc >> 4;
            const uint32_t r_off = (r_loc & 15u) << 6;
            const uint32_t p_base = (panel << 9) + (h << 5) + r_half;
            const uint32_t dst_buf = tmp_base + (slot << TMP_SHIFT);
            for (uint32_t sub = 0u; sub < N_SUB; ++sub) {
                cb_wait_front(16, 3);
                if (sub == 0u && done_cnt >= 2u) noc_async_writes_flushed();
                const uint32_t base_src = get_read_ptr(16) + 512u;
                const uint32_t sub_off = sub << 8;
                // Re-init WR_CMD_BUF after previous task's DRAM writes clobbered target/size.
                if (sub == 0u) window_local_wr64_init();
                for (uint32_t k = 0u; k < 16u; ++k) {
                    const uint32_t s0 = base_src + (k << 7);
                    const uint32_t d_lo = dst_buf + (k << K_SHIFT) + sub_off;
                    const uint32_t d_hi = d_lo + HI_OFF;
                    window_local64(s0 + 0u,       d_lo + 0u);
                    window_local_wr64(s0 + 64u,   d_hi + 0u);
                    window_local64(s0 + 2560u,    d_lo + 64u);
                    window_local_wr64(s0 + 2624u, d_hi + 64u);
                    window_local64(s0 + 5120u,    d_lo + 128u);
                    window_local_wr64(s0 + 5184u, d_hi + 128u);
                    window_local64(s0 + 7680u,    d_lo + 192u);
                    window_local_wr64(s0 + 7744u, d_hi + 192u);
                }
                noc_async_read_barrier();
                noc_async_write_barrier();
                cb_pop_front(16, 3);
            }
            const uint32_t stag = rg + h;
            for (uint32_t kk = 0u; kk < 16u; ++kk) {
                const uint32_t k = (kk + stag) & 15u;
                const uint64_t dst = q_addr(p_base + (k << 1), r_off);
                const uint32_t src_k = dst_buf + (k << K_SHIFT);
                window_rot_write_sz(src_k,          dst,         HI_OFF);
                window_rot_write_sz(src_k + HI_OFF, dst + 1024u, HI_OFF);
            }
            slot ^= 1u;
            ++done_cnt;
        }
        noc_async_write_barrier();
    }
}
