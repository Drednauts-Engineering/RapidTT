#include "v41_graph.hpp"

// 32x128 FP32 queries and gates; up to two newly published 32-key
// panels. The source keeps absolute tiles. Other cards store local tiles.
void kernel_main() {
    constexpr uint32_t part = RAPIDTT_QUARTER, cap = RAPIDTT_ATTN_PREFIX;
    constexpr uint32_t ratio = (1u<<20)/cap, span = cap/4/32;
    constexpr bool tx = part==0;
    const auto wire = graph_mem(4,2048);
    const uint32_t b = (graph_tasks()-8)/33, buf = get_write_ptr(GRAPH_SIDE);
    for (uint32_t t=graph_first(); t<graph_tasks(); t+=graph_stride()) {
        uint64_t local, remote;
        uint32_t bytes;
        if (t<32*b) {
            bytes=512;
            local=graph_mem(1,512).get_noc_addr(t);
            remote=wire.get_noc_addr(t/4,t%4*512);
        } else if (t<33*b) {
            bytes=128;
            local=graph_mem(2,128).get_noc_addr(t-32*b);
            remote=wire.get_noc_addr(8*b,(t-32*b)*128);
        } else {
            noc_async_read(graph_mem(0,1024).get_noc_addr(0),buf,64);
            noc_async_read_barrier();
            auto* ctrl=reinterpret_cast<const volatile uint32_t*>(buf);
            const uint32_t pos=ctrl[0], first=pos/ratio, end=(pos+b)/ratio;
            const uint32_t k=t-33*b, panel=first/32+k/4;
            if (ctrl[1] || pos>(1u<<20)-b || first>=end || panel*32>=end || panel<span) continue;
            if (!tx && panel/span!=part) continue;
            bytes=1088;
            local=graph_mem(3,1088).get_noc_addr((panel-part*span)*4+k%4);
            remote=wire.get_noc_addr(8*b+1+k);
        }
        noc_async_read(tx?local:remote,buf,bytes);
        noc_async_read_barrier();
        noc_async_write(buf,tx?remote:local,bytes);
        noc_async_write_barrier();
    }
}
