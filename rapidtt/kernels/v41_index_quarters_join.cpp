#include "v41_graph.hpp"

void kernel_main() {
    constexpr uint32_t pages=RAPIDTT_ATTN_PREFIX==(1u<<20)?66:2;
    const uint32_t count=graph_tasks()/4, buf=get_write_ptr(GRAPH_SIDE);
    for (uint32_t t=graph_first(); t<graph_tasks(); t+=graph_stride()) {
        const uint32_t q=t/count, row=t%count/pages, j=t%pages;
        const auto src=graph_mem(q<2?q:2,2048);
        const uint32_t slot=q<2?t%count:t-2*count;
        noc_async_read(src.get_noc_addr(slot),buf,2048);
        noc_async_read_barrier();
        const uint64_t dst=j<2 ? graph_mem(j?3:4,8192).get_noc_addr(row,q*2048)
                               : graph_mem(5,8192).get_noc_addr(row*64+q*16+(j-2)/4,(j-2)%4*2048);
        noc_async_write(buf,dst,2048);
        noc_async_write_barrier();
    }
}
