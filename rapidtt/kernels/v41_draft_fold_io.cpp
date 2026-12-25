#include "v41_graph.hpp"
#include "v41_draft_fold.hpp"

void kernel_main() {
    using namespace draft;
    const uint32_t tasks = graph_tasks();
    for (uint32_t task = graph_first(); task < tasks; task += graph_stride()) {
        const uint32_t row = task/bands, offset = task%bands*bytes;
        if constexpr (GRAPH_SIDE == 0) {
            cb_reserve_back(0, 1);
            const uint32_t tile = get_write_ptr(0);
            if constexpr (embed) {
                // The host writes the embedding of the last token to row 0 of the table. Row 1 has the noise token's, for
                // the tokens that are not known yet. The unpacker expands BF16 without a scalar conversion loop.
                const uint32_t id = row ? 1 : 0;
                noc_async_read(graph_mem(1, width*2).get_noc_addr(id, offset/2), tile, cols*2);
            } else if constexpr (mean) {
                const auto h = graph_mem(0, terms*width*4);
                for (uint32_t i = 0; i < terms; ++i)
                    noc_async_read(h.get_noc_addr(row, i*width*4+offset), tile+i*bytes, bytes);
            } else {
                const uint32_t map = tile+terms*bytes;
                noc_async_read(graph_mem(0, 64).get_noc_addr(row), map, 64);
                noc_async_read(graph_mem(2, width*4).get_noc_addr(row, offset), tile+3*bytes, bytes);
                noc_async_read_barrier();
                auto* indices = reinterpret_cast<volatile uint32_t*>(map);
                const auto routed = graph_mem(1, width*4);
                // Invalid routes have no live expert row. Keep the sentinel
                // outside the numerical input and let compute poison the fold.
                // A slot behind this card's is the row of the other card, which came in
                // pages of 2 KiB. A band never crosses one (v41_draft_fold.hpp).
                const uint32_t slots = 3*(tasks/bands);
                const auto peer = graph_mem(4, 2048);
                const bool valid = indices[0] < 2*slots && indices[1] < 2*slots && indices[2] < 2*slots;
                if (valid) {
                    for (uint32_t i = 0; i < 3; ++i) {
                        const uint32_t s = indices[i];
                        if (s < slots)
                            noc_async_read(routed.get_noc_addr(s, offset), tile+i*bytes, bytes);
                        else
                            noc_async_read(peer.get_noc_addr((s-slots)*(width*4/2048) + offset/2048, offset%2048),
                                           tile+i*bytes, bytes);
                    }
                }
                indices[0] = valid;
            }
            noc_async_read_barrier();
            cb_push_back(0, 1);
        } else {
            cb_wait_front(16, 1);
            const uint32_t tile = get_read_ptr(16);
            if constexpr (embed) {
                const auto h = graph_mem(2, 4*width*4);
                for (uint32_t s = 0; s < 4; ++s)
                    noc_async_write(tile, h.get_noc_addr(row, s*width*4+offset), bytes);
                if (!offset) {
                    noc_async_write_barrier();
                    auto* gates = reinterpret_cast<volatile uint32_t*>(tile);
                    gates[0] = graph_f(1.f);
                    for (uint32_t i = 1; i < 32; ++i) gates[i] = 0;
                    noc_async_write(tile, graph_mem(3, 128).get_noc_addr(row), 128);
                }
            } else {
                constexpr uint32_t data = mean ? 1 : 3;
                constexpr uint32_t size = mean ? 2 : 4;
                const auto dst = graph_mem(data, width*size);
                noc_async_write(tile, dst.get_noc_addr(row, task%bands*cols*size), cols*size);
            }
            noc_async_write_barrier();
            cb_pop_front(16, 1);
        }
    }
}
