#include "v41_graph.hpp"
#include "v41_attention_slab.hpp"

// One worker per original split and stripe. A single read of each weight
// survives every 32-row tile. No inter-program CB aliases or host syncs.
void kernel_main() {
    constexpr uint32_t splits=40, parts=2;
    constexpr uint32_t xt=parts*8, tiles=16;
    static_assert(CHUNK_PANELS*xt*splits<=25*2*dsa_l1::cores);
    const uint32_t t=graph_first(), slab=graph_arg(1);
    if (t>=graph_tasks()) return;
    if constexpr (!GRAPH_SIDE) {
        cb_reserve_back(1,tiles);
        const uint32_t base=get_write_ptr(1);
        const auto w=graph_mem(0,1536);
        for (uint32_t k=0;k<tiles;++k) {
            noc_async_read(w.get_noc_addr(t*tiles+k),base+2048*k,1280);
            noc_async_read(w.get_noc_addr(t*tiles+k,1280),base+2048*k+1536,256);
        }
        noc_async_read_barrier();
        cb_push_back(1,tiles);
    }
    for (uint32_t p=0;p<CHUNK_PANELS;++p) {
        const uint32_t split=p*splits+t%splits;
        if constexpr (!GRAPH_SIDE) {
            cb_reserve_back(0,xt);
            for (uint32_t i=0;i<xt;++i) {
                const uint32_t j=(i+t/splits)%xt;
                noc_async_read(dsa_l1::at(slab,0,split*xt+j,2048),get_write_ptr(0)+2048*j,2048);
            }
            noc_async_read_barrier();
            cb_push_back(0,xt);
        } else {
            const uint32_t flags=get_write_ptr(2);
            for (uint32_t r=0;r<4;++r) for (uint32_t j=0;j<parts;++j) {
                const uint32_t k=((4*p+r)*splits+t%splits)*parts+j;
                noc_async_read(dsa_l1::at(slab,25,k,64),flags+(r*parts+j)*64,64);
            }
            noc_async_read_barrier();
            cb_wait_front(16,1);
            const uint32_t base=get_read_ptr(16);
            const auto* status=reinterpret_cast<const volatile uint32_t*>(flags);
            for (uint32_t r=0;r<32;++r) {
                bool bad=false;
                for (uint32_t j=0;j<parts;++j) bad |= status[(r/8*parts+j)*16+r%8]!=0;
                if (bad) {
                    auto* y=reinterpret_cast<volatile uint32_t*>(base+2048*(r/16)+64*(r%16));
                    for (uint32_t i=0;i<16;++i) { y[i]=0x7fc00000u; y[256+i]=0x7fc00000u; }
                }
            }
            noc_async_write(base,dsa_l1::at(slab,32,p*graph_tasks()+t,4096),4096);
            noc_async_write_barrier();
            cb_pop_front(16,1);
        }
    }
}
