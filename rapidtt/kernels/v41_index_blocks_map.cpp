#include "v41_index_blocks.hpp"

void kernel_main() {
    using namespace index_blocks;
    constexpr bool scatter = RAPIDTT_BLOCK_SCATTER;
    constexpr uint32_t count = scatter ? 16 : top;
    const auto ctrl = graph_mem(0, 1024);
    const auto ids = graph_mem(1, top*4);
    const auto table = graph_mem(2, page*4);
    auto* selected = attn::buffer();
    auto* aux = selected+count;
    const uint32_t addr = reinterpret_cast<uintptr_t>(selected);
    const uint32_t scratch = reinterpret_cast<uintptr_t>(aux);
    // Every four-byte DRAM write needs a source at the same line offset.
    // A retired marker loses even to a legitimate -inf in the block tree.
    if constexpr (scatter) {
        for (uint32_t j = 0; j < 16; ++j) aux[j] = 0xffffffffu;
    }
    for (uint32_t task = graph_first(); task < graph_tasks(); task += graph_stride()) {
        const uint32_t row = task/(top/count);
        if (!live(ctrl, row, addr)) continue;
        const auto src = ids.get_noc_addr(row, task%(top/count)*count*4);
        noc_async_read(src, addr, count*4);
        if constexpr (!scatter) noc_async_read(table.get_noc_addr(row), scratch, page*4);
        noc_async_read_barrier();
        if constexpr (scatter) {
            for (uint32_t j = 0; j < count; ++j) {
                const uint32_t id = selected[j];
                if (id >= max_pages*page) continue;
                const auto dst = table.get_noc_addr(row*max_pages+id/page, id%page*4);
                noc_async_write(scratch+(id%16)*4, dst, 4);
            }
        } else {
            for (uint32_t j = 0; j < count; ++j) {
                const uint32_t id = selected[j];
                if (id < page*width) selected[j] = aux[id/width]*width + id%width;
            }
            noc_async_write(addr, src, count*4);
        }
        noc_async_write_barrier();
    }
}
