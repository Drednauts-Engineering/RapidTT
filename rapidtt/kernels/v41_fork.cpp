#include "v41_graph.hpp"

// One command clones all live pages of a shared prefix. This runs between
// steps, after the last prefix writer, before any branch is allowed to append.
void kernel_main() {
    const auto plan = graph_mem(0, 64);
    const uint32_t n = graph_arg(2), branches = graph_arg(3);
    auto* info = graph_buf();
    auto* slots = info+16;
    auto* row = slots+32;
    noc_async_read(plan.get_noc_addr(0), (uint32_t)slots, 64);
    noc_async_read(plan.get_noc_addr(1), (uint32_t)(slots+16), 64);
    noc_async_read_barrier();
    for (uint32_t i = 0; i < n; ++i) {
        noc_async_read(plan.get_noc_addr(2+i), (uint32_t)info, 64);
        noc_async_read_barrier();
        const uint32_t bytes = info[1], stride = info[2], pages = info[3];
        const auto memory = graph_addr(info[0], bytes);
        for (uint32_t t = graph_first(); t < branches*pages; t += graph_stride()) {
            const auto offset = t%pages;
            noc_async_read(memory.get_noc_addr(slots[0]*stride+offset), (uint32_t)row, bytes);
            noc_async_read_barrier();
            noc_async_write((uint32_t)row, memory.get_noc_addr(slots[1+t/pages]*stride+offset), bytes);
            noc_async_write_barrier();
        }
    }
}
