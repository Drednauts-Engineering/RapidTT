#include "v41_graph.hpp"
#include "v41_attention_slab.hpp"

// Feed the original FP32 reduction layout. Each band is wholly within a
// face, so no worker sees any split's data until the product CQ completes.
void kernel_main() {
    constexpr uint32_t splits=40;
    constexpr uint32_t rows=4, pages=3;
    const uint32_t slab=graph_arg(1);
    const auto out=graph_mem(0,128);
    for (uint32_t t=graph_first();t<graph_tasks();t+=graph_stride()) {
        const uint32_t row=t/2*rows, side=t%2;
        if constexpr (!GRAPH_SIDE) {
            cb_reserve_back(0,pages);
            const uint32_t off=row%32/16*2048+side*1024+row%16*64;
            const uint32_t first=row/32*splits;
            for (uint32_t k=0;k<splits;++k)
                noc_async_read(dsa_l1::at(slab,32,first+k,4096)+off,get_write_ptr(0)+k*rows*64,rows*64);
            noc_async_read_barrier();
            cb_push_back(0,pages);
        } else {
            cb_wait_front(16,1);
            for (uint32_t r=0;r<rows;++r) {
                const uint32_t p=get_read_ptr(16)+r*64;
                if (side) {
                    auto* y=reinterpret_cast<volatile uint32_t*>(p);
                    for (uint32_t j=8;j<16;++j) y[j]=0;
                }
                noc_async_write(p,out.get_noc_addr(row+r,side*64),64);
            }
            noc_async_write_barrier();
            cb_pop_front(16,1);
        }
    }
}
