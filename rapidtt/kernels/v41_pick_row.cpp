#include "v41_graph.hpp"
// One row of a table, to a table whose only row it is. It begins with a page of src and goes on in the pages behind that. Every core moves a block of it.
void kernel_main() {
    const uint32_t t = graph_first();
    if (t >= graph_tasks()) return;
    const uint32_t src_page = graph_arg(2), dst_page = graph_arg(3), page = graph_arg(4), block = graph_arg(5), at = t * block;
    const auto src = graph_mem(0, src_page), dst = graph_mem(1, dst_page);
    const uint32_t l1 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(graph_buf()));
    noc_async_read(src.get_noc_addr(page + at / src_page, at % src_page), l1, block);
    noc_async_read_barrier();
    noc_async_write(l1, dst.get_noc_addr(at / dst_page, at % dst_page), block);
    noc_async_write_barrier();
}
