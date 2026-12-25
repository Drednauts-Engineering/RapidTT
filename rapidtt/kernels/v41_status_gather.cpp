#include "v41_line_buffer.hpp"

void kernel_main() {
    constexpr uint32_t layers = 40, experts = 384;
    const bool predict = graph_arg(2+layers);
    const uint32_t batch = graph_arg(3+layers);
    const auto coverage = graph_mem(0, 64);
    const auto ids = graph_mem(1, predict ? batch*4 : 64);
    auto* masks = route_buf();
    auto* rows = masks + layers*16;

    // Only the first line of each 128-byte route holds IDs and status. Gather
    // whole layers in order, up to 80 such lines per barrier (batch 1..32).
    const uint32_t group = 2*layers/batch;
    for (uint32_t first = 0; first < layers; first += group) {
        const uint32_t end = first+group < layers ? first+group : layers;
        auto* row = rows;
        for (uint32_t l = first; l < end; ++l) {
            noc_async_read(coverage.get_noc_addr(l), (uint32_t)(masks+16*l), 64);
            const auto route = graph_mem(2+l, 128);
            for (uint32_t r = 0; r < batch; ++r, row += 16)
                noc_async_read(route.get_noc_addr(r), (uint32_t)row, 64);
        }
        noc_async_read_barrier();

        row = rows;
        for (uint32_t l = first; l < end; ++l) {
            const auto* mask = masks + 16*l;
            for (uint32_t r = 0; r < batch; ++r, row += 16) {
                if (row[12]) continue;
                for (uint32_t k = 0; k < 6; ++k) {
                    const uint32_t eid = row[k];
                    if (eid >= experts || (mask[eid/32] & (1u << (eid%32)))) continue;
                    // Both addresses start a line, even for a one-word decode.
                    row[0] = -2u - (l*experts + eid);
                    noc_async_write((uint32_t)row, ids.get_noc_addr(0), 4);
                    noc_async_write_barrier();
                    return;
                }
            }
        }
    }
}
