// The input of the experts, turned by H32: y = x . blockdiag(H32).
// - Without EXPERT_ROT_FAST: rows, read and written in pieces of 64 B (expert_store.rotate_program).
// - EXPERT_ROT_FAST: the tiles of a chunk (chunk_experts._rotate_on). Four tiles at a time are read on NoC 0, two groups ahead, and written as rows of 256 B on NoC 1.
#include "v41_graph.hpp"

#ifndef EXPERT_ROT_FAST
#define EXPERT_ROT_FAST 0
#endif
#ifndef EXPERT_ROT_G
#define EXPERT_ROT_G 4u
#endif

#if EXPERT_ROT_FAST
namespace tfmt_rot {
struct FastDram {
    static_assert(NUM_DRAM_BANKS == 8);
    uint64_t base[8];
    uint32_t stride8;
    template<typename Acc>
    inline void init(const Acc& acc) {
        for (uint32_t b = 0; b < 8u; ++b) base[b] = acc.get_noc_addr(b, 0u);
        stride8 = static_cast<uint32_t>(acc.get_noc_addr(8u, 0u) - base[0]);
    }
    inline uint64_t at(uint32_t page, uint32_t rem = 0u) const {
        return base[page & 7u] + (page >> 3) * stride8 + rem;
    }
};
}  // namespace tfmt_rot

void kernel_main() {
    constexpr uint32_t G = EXPERT_ROT_G;
    static_assert(G == 4u || G == 8u);
    const uint32_t rows = graph_arg(3), cols = graph_arg(4);
    const uint32_t blocks = cols / 32u;
    const uint32_t sb_per_rg = blocks / G;
    const uint32_t total_sb = ((rows + 31u) / 32u) * sb_per_rg;
    const uint32_t w = graph_first(), W = graph_stride();
    if (w >= total_sb) return;

    // Tasks behind each other for a core: neighbours are in the same rows of the DRAM.
    const uint32_t q_div = total_sb / W, q_rem = total_sb - q_div * W;
    const uint32_t sb_lo = w * q_div + (w < q_rem ? w : q_rem);
    const uint32_t cnt = q_div + (w < q_rem ? 1u : 0u);
    if (!cnt) return;

#if !GRAPH_SIDE
    cb_reserve_back(1, 1);
    noc_async_read_one_packet(graph_mem(2, 2048u).get_noc_addr(0u), get_write_ptr(1), 2048u);
    noc_async_read_barrier();
    cb_push_back(1, 1);

    tfmt_rot::FastDram x_f;
    x_f.init(graph_mem(0, 2048u));
    const uint32_t cb0_page = get_local_cb_interface(0).fifo_page_size;
    const uint32_t cb0_lim = get_local_cb_interface(0).fifo_limit;
    const uint32_t cb0_sz = get_local_cb_interface(0).fifo_size;
    const uint32_t sb_bytes = G * cb0_page;

    auto issue_sb = [&](uint32_t sb, uint32_t dst_ptr, uint32_t trid) {
        const uint32_t rg = sb / sb_per_rg;
        const uint32_t gb = sb - rg * sb_per_rg;
        const uint32_t t0 = rg * blocks + gb * G;
        noc_async_read_set_trid(trid);
        for (uint32_t k = 0; k < G; ++k) {
            uint32_t p = dst_ptr + k * 2048u;
            if (p >= cb0_lim) p -= cb0_sz;
            noc_async_read_one_packet(x_f.at(t0 + k), p, 2048u);
        }
    };

    if (cnt == 1u) {
        cb_reserve_back(0, G);
        issue_sb(sb_lo, get_write_ptr(0), 1u);
        noc_async_read_barrier_with_trid(1u);
        noc_async_read_set_trid(0u);
        cb_push_back(0, G);
        return;
    }

    // 2-deep trid=1/2 pipelined tile reads (CB0 depth = 3*G tiles).
    cb_reserve_back(0, 2u * G);
    uint32_t ptr0 = get_write_ptr(0);
    uint32_t ptr1 = ptr0 + sb_bytes;
    if (ptr1 >= cb0_lim) ptr1 -= cb0_sz;
    issue_sb(sb_lo, ptr0, 1u);
    issue_sb(sb_lo + 1u, ptr1, 2u);
    for (uint32_t i = 0; i < cnt; ++i) {
        const uint32_t cur_trid = (i & 1u) ? 2u : 1u;
        noc_async_read_barrier_with_trid(cur_trid);
        cb_push_back(0, G);
        if (i + 2u < cnt) {
            cb_reserve_back(0, 2u * G);
            uint32_t pa = get_write_ptr(0);
            uint32_t pb = pa + sb_bytes;
            if (pb >= cb0_lim) pb -= cb0_sz;
            issue_sb(sb_lo + i + 2u, pb, cur_trid);
        }
    }
    noc_async_read_set_trid(0u);
#else
    tfmt_rot::FastDram y_f;
    y_f.init(graph_mem(1, cols * 2u));
    constexpr uint32_t n_sub = G / 4u;
    for (uint32_t i = 0; i < cnt; ++i) {
        const uint32_t sb = sb_lo + i;
        const uint32_t rg = sb / sb_per_rg;
        const uint32_t gb = sb - rg * sb_per_rg;
        const uint32_t r0 = rg * 32u;
        const uint32_t n_rows = rows - r0 < 32u ? rows - r0 : 32u;
        for (uint32_t b = 0; b < n_sub; ++b) {
            const uint32_t col_b = (gb * G + b * 4u) * 64u;
            cb_wait_front(16, 4);
            const uint32_t src = get_read_ptr(16);
            for (uint32_t r = 0; r < n_rows; ++r)
                noc_async_write_one_packet(src + r * 256u, y_f.at(r0 + r, col_b), 256u);
            noc_async_writes_flushed();
            cb_pop_front(16, 4);
        }
    }
    noc_async_write_barrier();
#endif
}

#elif defined(EXPERT_ROT_PAIR)
// Adjacent 32-column tiles of a single row.
#include "v41_hadamard.hpp"

void kernel_main() {
    const uint32_t offset = graph_first()*128;
    if constexpr (GRAPH_SIDE == 0) {
        const uint32_t stage = get_write_ptr(2);
        noc_async_read_one_packet(graph_mem(0, 10240).get_noc_addr(0, offset), stage, 128);
        cb_reserve_back(1, 1);
        hadamard(reinterpret_cast<volatile uint32_t*>(get_write_ptr(1)));
        cb_push_back(1, 1);
        cb_reserve_back(0, 2);
        const uint32_t tile = get_write_ptr(0);
        noc_async_read_barrier();
        for (uint32_t i = 0; i < 4; ++i)
            noc_async_read_one_packet(get_noc_addr(stage+i*32), tile+(i/2)*2048+(i%2)*512, 32);
        noc_async_read_barrier();
        cb_push_back(0, 2);
    } else {
        const uint32_t stage = get_write_ptr(3);
        cb_wait_front(16, 2);
        const uint32_t tile = get_read_ptr(16);
        for (uint32_t i = 0; i < 4; ++i)
            noc_async_read_one_packet(get_noc_addr(tile+(i/2)*2048+(i%2)*512), stage+i*32, 32);
        noc_async_read_barrier();
        cb_pop_front(16, 2);
        noc_async_write_one_packet(stage, graph_mem(1, 10240).get_noc_addr(0, offset), 128);
        noc_async_write_barrier();
    }
}

#else
namespace {
inline uint32_t face_row(uint32_t r) {
    return (r < 16 ? 0u : 1024u) + (r % 16)*32;   // faces 0/2; faces 1/3 are +512
}
}  // namespace

void kernel_main() {
    const uint32_t tasks = graph_tasks();
    const uint32_t rows = graph_arg(3), cols = graph_arg(4);
    const uint32_t blocks = cols/32;
    if constexpr (GRAPH_SIDE == 0) {
        cb_reserve_back(1, 1);
        noc_async_read(graph_mem(2, 2048).get_noc_addr(0), get_write_ptr(1), 2048);
        noc_async_read_barrier();
        cb_push_back(1, 1);
        const auto x = graph_mem(0, cols*2);
        const uint32_t stage = get_write_ptr(2);
        for (uint32_t task = graph_first(); task < tasks; task += graph_stride()) {
            const uint32_t r0 = task/blocks*32, block = task%blocks;
            const uint32_t n = rows-r0 < 32 ? rows-r0 : 32;
            for (uint32_t r = 0; r < n; ++r)
                noc_async_read(x.get_noc_addr(r0+r, block*64), stage+r*64, 64);
            noc_async_read_barrier();
            cb_reserve_back(0, 1);
            const uint32_t tile = get_write_ptr(0);
            for (uint32_t r = 0; r < n; ++r) {
                const uint32_t f = tile+face_row(r);
                noc_async_read(get_noc_addr(stage+r*64), f, 32);
                noc_async_read(get_noc_addr(stage+r*64+32), f+512, 32);
            }
            noc_async_read_barrier();
            cb_push_back(0, 1);
        }
    } else {
        const auto y = graph_mem(1, cols*2);
        const uint32_t stage = get_write_ptr(3);
        for (uint32_t task = graph_first(); task < tasks; task += graph_stride()) {
            const uint32_t r0 = task/blocks*32, block = task%blocks;
            const uint32_t n = rows-r0 < 32 ? rows-r0 : 32;
            cb_wait_front(16, 1);
            const uint32_t tile = get_read_ptr(16);
            for (uint32_t r = 0; r < n; ++r) {
                const uint32_t f = tile+face_row(r);
                noc_async_read(get_noc_addr(f), stage+r*64, 32);
                noc_async_read(get_noc_addr(f+512), stage+r*64+32, 32);
            }
            noc_async_read_barrier();
            cb_pop_front(16, 1);
            for (uint32_t r = 0; r < n; ++r)
                noc_async_write(stage+r*64, y.get_noc_addr(r0+r, block*64), 64);
            noc_async_write_barrier();
        }
    }
}
#endif
