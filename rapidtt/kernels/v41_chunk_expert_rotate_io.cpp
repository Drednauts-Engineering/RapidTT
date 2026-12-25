// TFMT rotation y = x . blockdiag(H32) of a tiled BF16 buffer [rows, cols].
// Tensors: 0 X, 1 Y (same shape), 2 H32 (one BF16 32x32 tile in face order);
// args 3 = rows, 4 = cols. One task = one 32-column block of up to 32 rows.
// BH DRAM reads/writes need equal offsets mod 64: rows go through a 64-byte-per-row
// staging line (CB2 reader, CB3 writer) and 32-byte face rows are moved in L1.
#include "v41_graph.hpp"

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
        // A page of the request for each tile, in the order that v41_expert_rotate's reader and the stripes of the shared expert have.
        const auto x=graph_mem(0,2048);
        for (uint32_t t=graph_first(); t<tasks; t+=graph_stride()) {
            cb_reserve_back(0,1);
            noc_async_read(x.get_noc_addr(t),get_write_ptr(0),2048);
            noc_async_read_barrier();cb_push_back(0,1);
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
