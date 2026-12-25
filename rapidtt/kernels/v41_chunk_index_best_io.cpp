#include "v41_chunk_index_panel.hpp"
void kernel_main() {
    const uint32_t pass=graph_arg(3+INDEX_BLOCKS);
    const W14Panel p(get_write_ptr(10)+4096*GRAPH_SIDE,pass);
    const uint32_t floor=pass && INDEX_BLOCKS?0:(INDEX_BLOCKS?16384u:32768u);
    constexpr uint32_t width=1+2*INDEX_BLOCKS;
    auto send=[](uint32_t n) {
        cb_reserve_back(9,1);
        *reinterpret_cast<volatile uint32_t*>(get_write_ptr(9))=n;
        cb_push_back(9,1);
    };
    if(p.first<32 && p.end>floor) {
        const uint32_t pages=(p.end+2047)/2048;
        for(uint32_t i=graph_first();i<p.rows*pages;i+=graph_stride()) {
            const uint32_t r=i/pages, pg=i%pages, n=p.visible(p.first+r);
            if(n<=floor || pg*2048>=n) continue;
            const uint32_t at=r*p.pages+pg;
            if constexpr (!GRAPH_SIDE) {
                cb_reserve_back(0,2);
                noc_async_read(graph_mem(1,8192).get_noc_addr(at),get_write_ptr(0),8192);
                noc_async_read_barrier();
                uint32_t remain=n-pg*2048;
                // Only force the newest 8-key candidate of the *entire* prefix.
                if(p.total(r)>p.base+p.span) ++remain;
                send(remain);
                cb_push_back(0,2);
            } else {
                cb_wait_front(16,width);
                const uint32_t ptr=get_read_ptr(16);
                auto* v=reinterpret_cast<uint32_t*>(ptr);
                if(n>32768) {
                    for(uint32_t j=0;j<32;++j) v[j]=v[(j/2)*64+j%2];
                    asm volatile("" ::: "memory");
                    noc_async_write(ptr,graph_mem(2,8192).get_noc_addr(at/64,at%64*128),128);
                }
#if INDEX_BLOCKS
                auto* b=v+1024;
                for(uint32_t j=0;j<256;++j) b[j]=b[j*8+6];
                asm volatile("" ::: "memory");
                noc_async_write(ptr+4096,graph_mem(3,8192).get_noc_addr(at/8,at%8*1024),1024);
#endif
                noc_async_write_barrier();
                cb_pop_front(16,width);
            }
        }
    }
    if constexpr(!GRAPH_SIDE) send(0);
}
