#include "v41_graph.hpp"

// One BF16 32x32 tile, no precision conversion or numerics on the mover.
// Sources: [32,groups,K] row pages, destinations: [groups,K/32] tile pages.
void kernel_main() {
    const uint32_t k=graph_arg(2*CHUNK_PANELS), groups=graph_arg(2*CHUNK_PANELS+1);
    const uint32_t stripes=k/32, stage=get_write_ptr(GRAPH_SIDE), tile=stage+2048;
    for (uint32_t t=graph_first(); t<graph_tasks(); t+=graph_stride()) {
        const uint32_t i=t/(stripes*groups), id=t%(stripes*groups);
        const auto x=graph_mem(i,k*2);
        for (uint32_t r=0; r<32; ++r)
            noc_async_read(x.get_noc_addr(r*groups+id/stripes,(id%stripes)*64),stage+r*64,64);
        noc_async_read_barrier();
        for (uint32_t r=0; r<32; ++r) {
            const uint32_t left=tile+(r/16)*1024+(r%16)*32;
            noc_async_read(get_noc_addr(stage+r*64),left,32);
            noc_async_read(get_noc_addr(stage+r*64+32),left+512,32);
        }
        noc_async_read_barrier();
        noc_async_write(tile,graph_mem(CHUNK_PANELS+i,2048).get_noc_addr(id),2048);
        noc_async_write_barrier();
    }
}
