#include "v41_graph.hpp"

// Tensor-parallel repack and join. Pure data movement: logical byte i of a
// [rows, width] column slice is read and written at the same logical place.
// A side with a row offset addresses (i / width, offset + i % width); a linear
// side (offset 0xffffffff) addresses wire pages (i / page, i % page). The host
// picks blocks that divide both the slice width and the 2 KiB wire page.
void kernel_main() {
    const uint32_t src_page = graph_arg(2), dst_page = graph_arg(3);
    const uint32_t width = graph_arg(4), block = graph_arg(5);
    const uint32_t src_off = graph_arg(6), dst_off = graph_arg(7);
    const auto src = graph_mem(0, src_page), dst = graph_mem(1, dst_page);
    auto* values = graph_buf();
    for (uint32_t t = graph_first(); t < graph_tasks(); t += graph_stride()) {
        const uint32_t i = t*block;
        const uint64_t from = src_off == 0xffffffffu ? src.get_noc_addr(i/src_page, i%src_page)
                                                     : src.get_noc_addr(i/width, src_off + i%width);
        const uint64_t to = dst_off == 0xffffffffu ? dst.get_noc_addr(i/dst_page, i%dst_page)
                                                   : dst.get_noc_addr(i/width, dst_off + i%width);
        noc_async_read(from, (uint32_t)values, block);
        noc_async_read_barrier();
        noc_async_write((uint32_t)values, to, block);
        noc_async_write_barrier();
    }
}
