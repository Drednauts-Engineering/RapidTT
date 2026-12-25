#include "v41_graph.hpp"
#include "internal/firmware_common.h"
// The 512 records that one row of a chunk has selected, by their own numbers. If v41_chunk_records_compact.cpp has put those of all rows of the block
// side by side into the slab, the row has their places there instead, and the inverse of the block tells the numbers.
void kernel_main() {
    if (graph_first()) return;
    const auto selected = graph_mem(0, 2048), meta = graph_mem(1, 64), inverse = graph_mem(2, 4096), out = graph_mem(3, 2048);
    const uint32_t row = graph_arg(4), block = row / 512, base = get_write_ptr(0);
    auto* ids = reinterpret_cast<volatile uint32_t*>(base);
    auto* mode = ids + 512;
    auto* numbers = mode + 16;
    auto read = [] { noc_async_read_barrier(); invalidate_l1_cache(); };
    noc_async_read(selected.get_noc_addr(row), base, 2048);
    noc_async_read(meta.get_noc_addr(8 * block), base + 2048, 64);
    read();
    if (mode[0] == 2) {
        uint32_t there = 64;                            // the page of the inverse that numbers[] has
        for (uint32_t k = 0; k < 512; ++k) {
            const uint32_t place = ids[k], page = place / 1024;
            if (page >= 64) continue;                   // no record
            if (page != there) {
                noc_async_read(inverse.get_noc_addr(64 * block + page), base + 2112, 4096);
                read();
                there = page;
            }
            ids[k] = numbers[place % 1024];
        }
    }
    noc_async_write(base, out.get_noc_addr(0), 2048);
    noc_async_write_barrier();
}
