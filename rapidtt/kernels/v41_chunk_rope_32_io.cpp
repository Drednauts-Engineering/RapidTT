#include "v41_graph.hpp"
// Scatters the rotated queries by features, for 16 heads.
// Four heads at a time:
//   - NCRISC (NoC 0) reads the coefficients (512 B) and the queries of four heads (8 KiB) into CB0, which has room for two.
//   - BRISC (NoC 1) turns them by copies of 64 B within its L1 (reads and writes in turn, on two command buffers) into CB17, which has room for two, and writes
//     32 times 256 B.

static inline void rot_read(uint64_t src_noc, uint32_t dst_l1, uint32_t bytes) {
#ifdef __riscv
    noc_async_read_one_packet(src_noc, dst_l1, bytes);
#else
    noc_async_read(src_noc, dst_l1, bytes);
#endif
}

static inline void rot_local64_init() {
#ifdef __riscv
    noc_async_read_one_packet_set_state(get_noc_addr(0u), 64u);
#endif
}

static inline void rot_local64(uint32_t src_l1, uint32_t dst_l1) {
#ifdef __riscv
    noc_async_read_one_packet_with_state(src_l1, dst_l1);
#else
    noc_async_read(get_noc_addr(src_l1), dst_l1, 64u);
#endif
}

static inline void rot_local_wr64_init() {
#ifdef __riscv
    noc_async_write_one_packet_set_state(get_noc_addr(0u), 64u);
#endif
}

static inline void rot_local_wr64(uint32_t src_l1, uint32_t dst_l1) {
#ifdef __riscv
    noc_async_write_one_packet_with_state(src_l1, get_noc_addr(dst_l1));
#else
    noc_async_write(src_l1, get_noc_addr(dst_l1), 64u);
#endif
}

static inline void rot_write_256(uint32_t src_l1, uint64_t dst_noc) {
#ifdef __riscv
    noc_async_write_one_packet(src_l1, dst_noc, 256u);
#else
    noc_async_write(src_l1, dst_noc, 256u);
#endif
}

void kernel_main() {
    const auto coeff = graph_mem(0, 512);
    const auto raw = graph_mem(1, CHUNK_RAW_COLS*4);
    const auto q = graph_mem(2, 2048);
    const uint32_t first = graph_first(), stride = graph_stride(), tasks = graph_tasks();
    if (first >= tasks) return;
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
            const uint32_t r = t >> 2, h0 = (t & 3u) << 2;
            cb_reserve_back(0, 3);
            const uint32_t x = get_write_ptr(0);
            rot_read(coeff_addr(r), x, 512u);
            rot_read(raw_addr(r, h0 << 11), x + 512u, 8192u);
            noc_async_read_barrier();
            cb_push_back(0, 3);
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
        rot_local64_init();
        const uint32_t tmp_base = get_write_ptr(17);  // 2 x 8 KiB ping-pong coalesce buffers
        uint32_t slot = 0u;
        uint32_t done_cnt = 0u;
        for (uint32_t t = first; t < tasks; t += stride) {
            const uint32_t r = t >> 2, h0 = (t & 3u) << 2;
            cb_wait_front(16, 3);
            if (done_cnt >= 2u) noc_async_writes_flushed();
            const uint32_t base_src = get_read_ptr(16) + 512u;
            const uint32_t dst_buf = tmp_base + (slot << 13);
            // Re-init WR_CMD_BUF every task because rot_write_256 updates WR_CMD_BUF for DRAM banks/256B.
            rot_local_wr64_init();
            // Interleaved 1:1 NOC_1 RD_CMD_BUF (d_lo) + WR_CMD_BUF (d_hi) local 64B DMA transpose:
            for (uint32_t k = 0; k < 16u; ++k) {
                const uint32_t s0 = base_src + (k << 7);
                const uint32_t d_lo = dst_buf + (k << 9);
                const uint32_t d_hi = d_lo + 256u;
                rot_local64(s0 + 0u,       d_lo + 0u);
                rot_local_wr64(s0 + 64u,   d_hi + 0u);
                rot_local64(s0 + 2048u,    d_lo + 64u);
                rot_local_wr64(s0 + 2112u, d_hi + 64u);
                rot_local64(s0 + 4096u,    d_lo + 128u);
                rot_local_wr64(s0 + 4160u, d_hi + 128u);
                rot_local64(s0 + 6144u,    d_lo + 192u);
                rot_local_wr64(s0 + 6208u, d_hi + 192u);
            }
            noc_async_read_barrier();
            noc_async_write_barrier();
            cb_pop_front(16, 3);
            // Bank-staggered 32 x 256B coalesced DRAM writes on NOC_1 write channel.
            const uint32_t pg_base = r << 4;
            const uint32_t h_off = h0 << 6;
            const uint32_t stag = r + h0;
            for (uint32_t kk = 0; kk < 16u; ++kk) {
                const uint32_t k = (kk + stag) & 15u;
                const uint64_t dst = q_addr(pg_base + k, h_off);
                const uint32_t src_k = dst_buf + (k << 9);
                rot_write_256(src_k,        dst);
                rot_write_256(src_k + 256u, dst + 1024u);
            }
            slot ^= 1u;
            ++done_cnt;
        }
        noc_async_write_barrier();
    }
}
