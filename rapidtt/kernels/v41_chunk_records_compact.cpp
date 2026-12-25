// One 512-query batch. Phase 0 creates 32 independent presence maps.
// Phase 1 reduces the maps by key stripe. Phase 2 checks the whole union
// before touching selected[], then writes a dense, ascending inverse.
#include "v41_graph.hpp"
#include "internal/firmware_common.h"

namespace {
inline uint32_t pop(uint32_t v) {
    v -= (v >> 1) & 0x55555555u;
    v = (v & 0x33333333u) + ((v >> 2) & 0x33333333u);
    v = (v + (v >> 4)) & 0x0f0f0f0fu;
    return (v * 0x01010101u) >> 24;
}
}
void kernel_main(){
    const uint32_t i=graph_first();
    if(i>=32) return;
    [[maybe_unused]] const auto ctrl=graph_mem(0,1024), sel=graph_mem(1,2048), maps=graph_mem(2,4096);
    [[maybe_unused]] const auto merged=graph_mem(3,8256), meta=graph_mem(4,64), inv=graph_mem(5,4096);
    const uint32_t ratio=graph_arg(6), base=get_write_ptr(0);
    auto *buf=reinterpret_cast<uint32_t*>(base);
    auto read=[&](){noc_async_read_barrier();invalidate_l1_cache();};
    noc_async_read(ctrl.get_noc_addr(0),base,64);
    noc_async_read(ctrl.get_noc_addr(511),base+64,64);
    read();
    const uint32_t start=buf[0], sl=buf[1], end=start+512;
    const bool full=sl<8 && end<=1048576 && buf[16]==end-1 && buf[17]==sl;
    const bool rank=full && start>=512*ratio;
    const bool compact=rank && end/ratio>65536;
    auto publish=[&](uint32_t mode,uint32_t count){
        if(i) return;
        buf[0]=mode;buf[1]=count;buf[2]=sl;buf[3]=start/ratio;
        noc_async_write(base,meta.get_noc_addr(0),64);
        noc_async_write_barrier();
    };
    if(!compact) {
        // The first (direct) block can still seed the slab for later blocks.
        if(RECORDS_PASS==0) publish(rank?1:0,full?end/ratio:0);
        return;
    }
#if RECORDS_PASS == 0
    for(uint32_t q=0;q<16;++q)noc_async_read(sel.get_noc_addr(i*16+q),base+131072+q*2048,2048);
    for(uint32_t k=0;k<32768;++k)buf[k]=0;
    read();
    for(uint32_t k=0;k<8192;++k){
        const uint32_t key=buf[32768+k];
        if(key<1048576) buf[key>>5]|=1u<<(key&31);
    }
    for(uint32_t j=0;j<32;++j)noc_async_write(base+j*4096,maps.get_noc_addr(32*i+j),4096);
    noc_async_write_barrier();
#elif RECORDS_PASS == 1
    for(uint32_t j=0;j<32;++j)noc_async_read(maps.get_noc_addr(32*j+i),base+4096*j,4096);
    read();
    auto* out=buf+32768;
    uint32_t count=0;
    for(uint32_t k=0;k<1024;++k){
        uint32_t bits=0;
        for(uint32_t j=0;j<32;++j) bits|=buf[j*1024+k];
        out[2*k]=bits;out[2*k+1]=count;
        count+=pop(bits);
    }
    out[2048]=count;
    noc_async_write(base+131072,merged.get_noc_addr(i),8256);
    noc_async_write_barrier();
#else
    for(uint32_t j=0;j<32;++j)noc_async_read(merged.get_noc_addr(j),base+8256*j,8256);
    for(uint32_t q=0;q<16;++q)noc_async_read(sel.get_noc_addr(i*16+q),base+264192+q*2048,2048);
    read();
    uint32_t prefix[33];
    prefix[0]=0;
    for(uint32_t j=0;j<32;++j)prefix[j+1]=prefix[j]+buf[2064*j+2048];
    const uint32_t count=prefix[32];
    if(count>65536 || !count){publish(0,0);return;}
    auto* ids=buf+66048;
    for(uint32_t k=0;k<8192;++k){
        const uint32_t id=ids[k], stripe=id>>15;
        if(stripe>=32){ids[k]=0xffffffffu;continue;}
        const auto* w=buf+2064*stripe+2*((id>>5)&1023);
        ids[k]=prefix[stripe]+w[1]+pop(w[0]&((1u<<(id&31))-1));
    }
    for(uint32_t q=0;q<16;++q)noc_async_write(base+264192+q*2048,sel.get_noc_addr(i*16+q),2048);
    const uint32_t lo=i*2048;
    if(lo<count){
        auto* dst=ids+8192;
        uint32_t n=0;
        for(uint32_t j=0;j<32 && n<2048;++j){
            if(prefix[j+1]<=lo)continue;
            for(uint32_t k=0;k<1024 && n<2048;++k){
                auto* w=buf+2064*j+2*k;
                uint32_t bits=w[0], idx=prefix[j]+w[1];
                while(bits && n<2048){
                    if(idx++>=lo)dst[n++]=(j<<15)+(k<<5)+__builtin_ctz(bits);
                    bits&=bits-1;
                }
            }
        }
        for(uint32_t k=0;k<2;++k)noc_async_write(base+296960+k*4096,inv.get_noc_addr(2*i+k),4096);
    }
    noc_async_write_barrier();
    publish(2,count);
#endif
}
