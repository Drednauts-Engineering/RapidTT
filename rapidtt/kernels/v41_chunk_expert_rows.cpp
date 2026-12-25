#include "v41_graph.hpp"
// The rows of every expert as tiles. A core has tasks behind each other. While it writes one tile it reads the rows of the next one, and turns them into tiles
// by copies within its L1.
// How many tasks a data mover gets depends on its place: the way to the DRAM is longer in some rows of the grid, and for NoC 1.
// Scratch: 256 B (IDs) + 16384 B (rows) + 2*16384 B (tiles) = 49,408 B of 66,560 B.
#ifdef ARCH_BLACKHOLE
#define U4P_READ(a, d, n) noc_async_read_one_packet((a), (d), (n))
#define U4P_WRITE(s, a, n) noc_async_write_one_packet((s), (a), (n))
#define U4P_FLUSHED() noc_async_writes_flushed()
#else
#define U4P_READ(a, d, n) noc_async_read((a), (d), (n))
#define U4P_WRITE(s, a, n) noc_async_write((s), (a), (n))
#define U4P_FLUSHED() noc_async_write_barrier()
#endif

static inline uint32_t u4p_weight(uint32_t idx, uint32_t W) {
    if (W != 220u) return 1u;
    if (idx < 110u) {
        // NCRISC (NOC_0): row ry = idx / 11 (physical y = 2..11).
        static constexpr uint8_t nc_row_w[10] = {7, 7, 8, 9, 9, 11, 12, 12, 12, 12};
        return nc_row_w[idx / 11u];
    }
    // BRISC (NOC_1): col = (idx - 110) % 11 (physical x = 1..6, 11..15).
    const uint32_t col = (idx - 110u) % 11u;
    return col < 7u ? 12u : 10u;
}

void kernel_main() {
    const auto x = graph_mem(0, 10240), meta = graph_mem(1, 256), packed = graph_mem(2, 2048);
    const uint32_t ids = get_write_ptr(GRAPH_SIDE);
    const uint32_t stage = ids + 256u;
    const uint32_t tile_base = stage + 16384u;
    U4P_READ(graph_mem(3, 1024).get_noc_addr(0, 960), ids, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t live = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ids)[8];
    const uint32_t total = live * 20u;
    if (!total) return;

    const uint32_t w = graph_first(), W = graph_stride();
    uint32_t pref = 0u, wt_sum = 0u, my_wt = 1u;
    if (W == 220u) {
        for (uint32_t u = 0; u < 220u; ++u) {
            const uint32_t wu = u4p_weight(u, 220u);
            if (u < w) pref += wu;
            else if (u == w) my_wt = wu;
            wt_sum += wu;
        }
    } else {
        pref = w;
        my_wt = 1u;
        wt_sum = W;
    }
    const uint32_t i_lo = (total * pref) / wt_sum;
    const uint32_t i_hi = (total * (pref + my_wt)) / wt_sum;
    if (i_lo >= i_hi) return;

    uint32_t loaded_p = 0xffffffffu;
    uint16_t row_src[32];
    uint32_t cur_buf = 0u;
    uint32_t done = 0u;

    for (uint32_t i = i_lo; i < i_hi; ++i) {
        const uint32_t p = i / 20u, k = i - p * 20u;
        if (p != loaded_p) {
            U4P_READ(meta.get_noc_addr(p), ids, 256);
            noc_async_read_barrier();
            invalidate_l1_cache();
            const auto* rows = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ids);
            for (uint32_t r = 0; r < 32u; ++r) {
                const uint32_t slot = rows[2u * r + 1u];
                if (slot != 0xffffffffu) {
                    const uint32_t sl = slot & 65535u;
                    // Exact division by 6 for all sl < 32768 (6 * 4096 = 24576).
                    row_src[r] = static_cast<uint16_t>((sl * 10923u) >> 16);
                } else {
                    row_src[r] = 0xffffu;
                }
            }
            loaded_p = p;
        }
        const uint32_t koff = k * 512u;
        for (uint32_t r = 0; r < 32u; ++r) {
            const uint32_t src_r = row_src[r];
            if (src_r == 0xffffu) {
                U4P_READ(get_noc_addr(MEM_ZEROS_BASE), stage + r * 512u, 256);
                U4P_READ(get_noc_addr(MEM_ZEROS_BASE), stage + r * 512u + 256u, 256);
            } else {
                U4P_READ(x.get_noc_addr(src_r, koff), stage + r * 512u, 512);
            }
        }
        noc_async_read_barrier();

        // Ensure tile[cur_buf] written 2 iterations ago has flushed out of L1 before overwriting.
        if (done >= 2u) U4P_FLUSHED();
        const uint32_t tl = tile_base + (cur_buf << 14);
        for (uint32_t row = 0; row < 32u; row += 8u) {
            noc_async_read_one_packet_set_state(get_noc_addr(stage), 32);
            for (uint32_t r = row; r < row + 8u; ++r) {
                const uint32_t r_base = stage + r * 512u;
                const uint32_t r_hi = (r >> 4) * 32u + (r & 15u);
                for (uint32_t f = 0; f < 16u; ++f) {
                    const uint32_t off = (f >> 1) * 64u + r_hi + (f & 1u) * 16u;
                    noc_async_read_one_packet_with_state<false>(r_base + f * 32u, tl + off * 32u);
                }
            }
            noc_async_read_inc_num_issued(128);
            noc_async_read_barrier();
        }

        const uint32_t base_page = i * 8u;
        for (uint32_t j = 0; j < 8u; ++j)
            U4P_WRITE(tl + j * 2048u, packed.get_noc_addr(base_page + j), 2048);
        cur_buf ^= 1u;
        ++done;
    }
    noc_async_write_barrier();
}
