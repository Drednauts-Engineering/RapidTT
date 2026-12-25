#include "v41_graph.hpp"

void kernel_main() {
    constexpr uint32_t heads = 24, bytes = 256*2;
    const auto indices = graph_mem(0, heads*8);
    const auto cache = graph_mem(1, bytes);
    const auto output = graph_mem(2, heads*bytes);
    auto* line = graph_buf();
    auto* data = line + 16;
    for (uint32_t i = graph_first(); i < graph_tasks(); i += graph_stride()) {
        const uint32_t row = i/heads, head = i%heads;
        noc_async_read(indices.get_noc_addr(row, head/8*64), (uint32_t)line, 64);
        noc_async_read_barrier();
        const uint32_t offset = 2*(head%8);
        const auto source = graph_addr(line[offset], bytes);
        // Low half: source page. High half: one-based fill slot, zero for
        // both hits and duplicate readers of the same upload.
        const uint32_t pages = line[offset+1], fill = pages >> 16;
        noc_async_read(source.get_noc_addr(pages & 0xffff), (uint32_t)data, bytes);
        noc_async_read_barrier();
        if (fill) noc_async_write((uint32_t)data, cache.get_noc_addr(fill-1), bytes);
        noc_async_write((uint32_t)data, output.get_noc_addr(row, head*bytes), bytes);
        noc_async_write_barrier();
    }
}
