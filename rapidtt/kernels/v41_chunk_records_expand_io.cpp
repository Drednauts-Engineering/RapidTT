#include "v41_graph.hpp"
#include "internal/firmware_common.h"
#include "v41_kv_pages.hpp"
void kernel_main(){
    const uint32_t i=graph_first(), inc=graph_stride(), base=get_write_ptr(10)+GRAPH_SIDE*128;
    const auto records=graph_mem(0,384), out=graph_mem(1,1024), meta=graph_mem(2,64);
    const auto inv=graph_mem(3,4096), ptmem=graph_mem(4,1024);
    dsa_paged::read_metadata(meta.get_noc_addr(0),base,64);
    const auto* p=reinterpret_cast<const volatile uint32_t*>(base);
    const uint32_t mode=p[0], n=p[1], slot=p[2], start=p[3];
    const uint32_t lo=(mode==2 || !graph_arg(5))?0:start/16;
    const uint32_t hi=(n+15)/16;
    const uint32_t jobs=hi<=lo+i?0:1+(hi-1-lo-i)/inc;
    if constexpr(!GRAPH_SIDE){
        cb_reserve_back(9,1);
        *reinterpret_cast<volatile uint32_t*>(get_write_ptr(9))=jobs;
        cb_push_back(9,1);
        if(!jobs)return;
        const auto* pt=dsa_paged::pt_load_slot(ptmem,slot,get_write_ptr(11));
        const auto zero=get_noc_addr(MEM_ZEROS_BASE);
        for(uint32_t t=lo+i;t<hi;t+=inc){
            if(mode==2)dsa_paged::read_metadata(inv.get_noc_addr(t>>6,(t&63)*64),base+64,64);
            cb_reserve_back(0,1);cb_reserve_back(1,1);
            const uint32_t codes=get_write_ptr(0), image=get_write_ptr(1);
            for(uint32_t j=0;j<16;++j){
                const uint32_t id=mode==2?p[16+j]:t*16+j;
                const uint32_t pg=t*16+j<n?dsa_paged::pt_page(pt,id):dsa_paged::INVALID;
                const auto src=pg==dsa_paged::INVALID?zero:records.get_noc_addr(dsa_paged::pt_key_row(pg,id));
                noc_async_read_one_packet(src,codes+256*j,256);
                noc_async_read_one_packet(src+256,image+128*j,128);
            }
            noc_async_read_barrier();
            cb_push_back(0,1);cb_push_back(1,1);
        }
    }else{
        for(uint32_t t=lo+i;t<hi;t+=inc)for(uint32_t pass=0;pass<4;++pass){
            cb_wait_front(16,2);
            for(uint32_t j=0;j<4;++j)noc_async_write(get_read_ptr(16)+1024*j,out.get_noc_addr(t*16+4*pass+j),1024);
            noc_async_write_barrier();
            cb_pop_front(16,2);
        }
    }
}
