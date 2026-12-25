#include "v41_graph.hpp"

// One upload per embedding, not four identical host-created streams.
void kernel_main() {
    const auto emb = graph_mem(0, 20480), state = graph_mem(1, 81920), gates = graph_mem(2, 128);
    auto* row = graph_buf();
    for (uint32_t i = graph_first(); i < graph_tasks(); i += graph_stride()) {
        const uint32_t r = i/80, offset = (i%80)*256;
        noc_async_read(emb.get_noc_addr(r,offset), (uint32_t)row, 256);
        noc_async_read_barrier();
        for (uint32_t s = 0; s < 4; ++s)
            noc_async_write((uint32_t)row, state.get_noc_addr(r,s*20480+offset), 256);
        noc_async_write_barrier();
        if (!offset) {
            row[0] = graph_f(1.f);
            for (uint32_t j = 1; j < 32; ++j) row[j] = 0;
            noc_async_write((uint32_t)row, gates.get_noc_addr(r), 128);
            noc_async_write_barrier();
        }
    }
}
