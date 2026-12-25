// What a part of the heads has in L1 (kernels/v41_attention_slab.hpp), in DRAM pages for test_v41_small_attention.py: its rows of Q_b, a page for
// each row and head, and then its results, which are the input of O_a.
#include "v41_graph.hpp"
#include "v41_attention_slab.hpp"

void kernel_main() {
    const auto dst = graph_mem(0, 2048);
    const uint32_t slab = graph_arg(1), queries = graph_arg(2), piece = graph_arg(3), page = get_write_ptr(0);
    const uint32_t results = graph_tasks()-queries;
    for (uint32_t t = graph_first(); t < graph_tasks(); t += graph_stride()) {
        noc_async_read(t < queries ? dsa_l1::tile(slab, dsa_l1::raw, piece*dsa_l1::part+t)
                                   : dsa_l1::middle(slab, (piece*results+t-queries)*2048), page, 2048);
        noc_async_read_barrier();
        noc_async_write(page, dst.get_noc_addr(t), 2048);
        noc_async_write_barrier();
    }
}
