#include "v41_graph.hpp"
#include "v41_attention_rope.hpp"

// Preserve score bits including infinities, signed zeros and NaNs. Each task
// gathers 16 IDs in chronological order. Numerical comparisons stay on SFPU.
void kernel_main() {
    constexpr uint32_t span=RAPIDTT_ATTN_PREFIX/4, begin=RAPIDTT_QUARTER*span;
    constexpr bool blocks=RAPIDTT_ATTN_PREFIX==(1u<<20);
    constexpr uint32_t pages=blocks?66:2, tasks=pages+30;
    const auto wire=graph_mem(blocks?4:3,2048);
    const uint32_t buf=get_write_ptr(GRAPH_SIDE);
    for (uint32_t t=graph_first(); t<graph_tasks(); t+=graph_stride()) {
        const uint32_t row=t/tasks, lane=t%tasks, page=row*pages;
        if (lane>=32) {
            const uint32_t j=lane-32;
            noc_async_read(graph_mem(3,8192).get_noc_addr(row*16+j/4,j%4*2048),buf,2048);
            noc_async_read_barrier();
            noc_async_write(buf,wire.get_noc_addr(page+2+j),2048);
        } else {
            noc_async_read(graph_mem(0,1024).get_noc_addr(row),buf,64);
            noc_async_read_barrier();
            auto* ids=reinterpret_cast<volatile uint32_t*>(buf);
            const uint32_t n=attn::visible(ids[0]);
            if (n<=begin+lane*16) continue;
            if (n>begin+512) {
                noc_async_read(graph_mem(2,2048).get_noc_addr(row,lane*64),buf,64);
                noc_async_read_barrier();
            } else {
                for (uint32_t j=0;j<16;++j) ids[j]=lane*16+j;
            }
            const auto scores=graph_mem(1,8192);
            for (uint32_t j=0;j<16;++j) {
                const uint32_t id=ids[j];
                if (id<span && id<n-begin)
                    noc_async_read(scores.get_noc_addr(row*(span/2048)+id/2048,(id%2048/16)*64),buf+128+j*64,64);
            }
            noc_async_read_barrier();
            for (uint32_t j=0;j<16;++j) {
                ids[16+j]=ids[32+j*16+ids[j]%16];
                ids[j]+=begin;
            }
            noc_async_write(buf,wire.get_noc_addr(page,lane*64),64);
            noc_async_write(buf+64,wire.get_noc_addr(page+1,lane*64),64);
        }
        noc_async_write_barrier();
    }
}
