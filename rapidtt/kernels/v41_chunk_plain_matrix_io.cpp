#include "v41_graph.hpp"
#include "v41_input_cast.hpp"

// A stripe stays in L1 for all panels of 32 rows. Each NoC loads half of every page of weights.
void kernel_main() {
    constexpr bool writer=GRAPH_SIDE;
    static_assert(writer || noc_index==0);
    constexpr uint32_t cb=writer ? 4 : 1, blocks=CHUNK_K/256;
    constexpr uint32_t xt=8*blocks, half=CHUNK_PITCH/2;
    constexpr uint32_t args=CHUNK_PANELS*2;
    const uint32_t pitch=graph_arg(args+2), columns=graph_arg(args+3);
    for (uint32_t s=graph_first(); s<graph_tasks(); s+=graph_stride()) {
        cb_reserve_back(cb,xt);
        const uint32_t base=get_write_ptr(cb);
        const auto weight=graph_mem(args,CHUNK_PITCH);
        for (uint32_t k=0; k<blocks; ++k)
            noc_async_read(weight.get_noc_addr(s*(blocks|1u)+k,writer*half),base+k*CHUNK_PITCH+writer*half,half);
        noc_async_read_barrier();
        cb_push_back(cb,xt);
        for (uint32_t p=0; p<CHUNK_PANELS; ++p) {
            if constexpr (!writer) {
                const auto x=graph_mem(p,2048);
                cb_reserve_back(0,xt);
                const uint32_t dst=get_write_ptr(0), group=s/graph_tasks();     // 0; the division stays for the same program
                // One sender per disjoint physical row. Every member
                // reserves CB0 before announcing, then fetches a distinct
                // subset. Existing pre-trace mailbox, five distinct lines.
                constexpr uint32_t w=CHUNK_ROW_CAST;
                const uint32_t id=graph_first()%w;
                // A fast worker of a wider row must never increment a
                // narrower row's COUNT. Each width owns one fixed block.
                static_assert(w>=8 && w<=11 && w-8<pcast::KINDS);
                const uint32_t box=graph_arg(args+4)+pcast::BASE+(w-8)*pcast::BLOCK;
                pcast::Cast<w,1> cast{box,0,graph_first()/w,id};
                if (!cast.root()) cast.announce();
                const uint32_t lo=xt*id/w, hi=xt*(id+1)/w;
                for (uint32_t k=lo; k<hi; ++k)
                    noc_async_read(x.get_noc_addr(xt*group+k),dst+k*2048,2048);
                noc_async_read_barrier();
                if (cast.root()) {
                    cast.wait_peers();
                    cast.go();
                    cast.wait_arrivals();
                    cast.publish(dst,xt*2048);
                } else {
                    cast.wait_go();
                    noc_async_write(dst+lo*2048,cast.at_root(dst+lo*2048),(hi-lo)*2048);
                    noc_async_write_barrier();
                    cast.arrived();
                    cast.collect();
                }
                cb_push_back(0,xt);
            } else {
                cb_wait_front(16,1);
                const uint32_t src=get_read_ptr(16);
                const auto y=graph_mem(CHUNK_PANELS+p,pitch);
                for (uint32_t r=0; r<32; ++r) {
                    const uint32_t line=src+(r/16)*2048+(r%16)*64;
                    const uint32_t off=r*columns+s*128;
                    const auto dst=y.get_noc_addr(off/pitch,off%pitch);
                    noc_async_write(line,dst,64);
                    noc_async_write(line+1024,dst+64,64);
                }
                noc_async_write_barrier();
                cb_pop_front(16,1);
            }
        }
    }
}
