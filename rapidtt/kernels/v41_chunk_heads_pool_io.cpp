#include "v41_graph.hpp"
#include "internal/firmware_common.h"
#include "v41_kv_pages.hpp"
#include "v41_chunk_heads_panel.hpp"

namespace {
// Two planes, each with 32 consumers and 23 gather+decode cores. The
// ten window owners also decode. Slots refer to complete tiled CB16
// groups. ACKs protect a slot until the consumer's last remote read.
constexpr uint32_t first=32, owners=23, streams=owners, slots=6;
inline uint64_t at(uint32_t worker,uint32_t addr) {
    worker+=graph_arg(10);
    const auto c=get_virtual_coord_from_worker_logical_coord(worker%11,worker/11);
    return get_noc_addr(c.x,c.y,addr);
}
inline void wait_count(uint32_t box,uint32_t n) {
    auto* word=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box);
    noc_semaphore_wait(word,n);
    invalidate_l1_cache();
    noc_semaphore_set(word,0);
}
// Integer mask in the face order consumed by the SFPU. A direct panel
// sees every visible compressed record and only its causal local window.
inline void mask(uint32_t base,uint32_t h,uint32_t start,uint32_t ratio
                 ,const FlashPanel& panel
                 ) {
    auto* bits=reinterpret_cast<volatile uint32_t*>(base+32768);
    for(uint32_t r=0;r<32;++r) for(uint32_t j=0;j<16;++j) {
        const uint32_t p=panel.valid(r)?panel.pos(r):start;
        const uint32_t id=h<10 ? (start>127?start-127:0)+h*16+j : (h-10)*16+j;
        const bool valid=h<10 ? id<=p && p<id+128 : ratio && id<(p+1)/ratio;
        bits[r*16+j]=valid?0u:0xff800000u;
    }
}
}

void kernel_main() {
    const uint32_t i=graph_first(), ratio=graph_arg(8);
    const uint32_t box=graph_arg(6), store=get_write_ptr(11);
    const uint32_t tmp=get_write_ptr(10)+GRAPH_SIDE*256;
    noc_async_read_one_packet(graph_mem(14,64).get_noc_addr(0),tmp,64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    if(*reinterpret_cast<const volatile uint32_t*>(tmp) !=0){
        if constexpr(!GRAPH_SIDE){
            for(uint32_t r=0;r<1;++r){
                constexpr uint32_t cb=CHUNK_DECODER?9:8;
                cb_reserve_back(cb,1);
                auto* line=reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb));
                line[0]=0;line[1]=0;
                cb_push_back(cb,1);
            }
        }
        return;
    }
    static_assert(RAPIDTT_PT_TENSOR_IDX==12);
    const FlashPanel panel(7, GRAPH_SIDE);
    const uint32_t start=panel.start, end=panel.end;
    const uint32_t win_base=panel.slot*graph_arg(13);
    const uint32_t n=ratio?end/ratio:0;
    [[maybe_unused]] const auto pt_mem=graph_mem(RAPIDTT_PT_TENSOR_IDX,1024);
    uint32_t cached_slot=dsa_paged::INVALID;
    const bool active=n>512;
#if CHUNK_DECODER
    const uint32_t total=active?512:(n+31)/32;
    const uint32_t jobs=(total+streams-1-i)/streams;
    if constexpr (!GRAPH_SIDE) {
        cb_reserve_back(9,1);
        *reinterpret_cast<volatile uint32_t*>(get_write_ptr(9))=jobs;
        cb_push_back(9,1);
        const auto* pt=jobs ? dsa_paged::pt_cached(pt_mem,panel.slot,get_write_ptr(12),cached_slot) : nullptr;
        const auto records=graph_mem(2,384);
        const auto zero=get_noc_addr(MEM_ZEROS_BASE);
        auto prefetch=[&](uint32_t task) {
            const uint32_t q=task%32;
            if(active && task<total && panel.visible(q,ratio)>512)
                noc_async_read(graph_mem(3,2048).get_noc_addr(q,(task/32)*128),tmp,128);
        };
        prefetch(i);
        noc_async_read_barrier();
        for(uint32_t w=0;w<jobs;++w) {
            const uint32_t task=i+w*streams, q=task%32;
            const uint32_t visible=active?panel.visible(q,ratio):n;
            const bool selected=active && visible>512;
            const uint32_t offset=(active?task/32:task)*32;
            invalidate_l1_cache();
            const auto* ids=reinterpret_cast<const volatile uint32_t*>(tmp);
            const uint32_t raw=get_write_ptr(14);
            for(uint32_t h=0;h<2;++h) {
                for(uint32_t j=0;j<16;++j) {
                    const uint32_t r=h*16+j, id=selected?ids[r]:offset+r;
                    const uint32_t pg=id<visible?dsa_paged::pt_page(pt,id):dsa_paged::INVALID;
                    const auto src=pg==dsa_paged::INVALID?zero:records.get_noc_addr(dsa_paged::pt_key_row(pg,id));
                    noc_async_read_one_packet(src,raw+384*j,384);
                }
                if(h) prefetch(task+streams);
                noc_async_read_barrier();
                cb_reserve_back(0,1); cb_reserve_back(1,1);
                const uint32_t codes=get_write_ptr(0), image=get_write_ptr(1);
                for(uint32_t j=0;j<16;++j) {
                    const auto src=get_noc_addr(raw+384*j);
                    noc_async_read_one_packet(src,codes+256*j,256);
                    noc_async_read_one_packet(src+256,image+128*j,128);
                }
                noc_async_read_barrier();
                cb_push_back(0,1); cb_push_back(1,1);
            }
        }
    }else{
        if(i<10){
            const uint32_t raw=store+65536;
            const auto window=graph_mem(1,2048);
            for(uint32_t j=0;j<16;++j){
                const uint32_t id=(start>127?start-127:0)+i*16+j;
                if(id<end)noc_async_read(window.get_noc_addr(win_base+id%160),raw+2048*j,2048);
                else for(uint32_t z=0;z<4;++z)noc_async_read(get_noc_addr(MEM_ZEROS_BASE),raw+2048*j+512*z,512);
            }
            noc_async_read_barrier();
            for(uint32_t part=0;part<4;++part){
                for(uint32_t j=0;j<4;++j)for(uint32_t f=0;f<32;++f)
                    noc_async_read(get_noc_addr(raw+part*8192+j*2048+f*64),store+f*1024+(4*part+j)*64,64);
                noc_async_read_barrier();
            }
            if(!active)mask(store,i,start,ratio,panel);
            // Active consumers need the ten windows before they consume
            // the first global tile. Signal now, before any slot wait.
            if(active)for(uint32_t c=0;c<32;++c)noc_semaphore_inc(at(c,box),1);
        }
        for(uint32_t w=0;w<jobs;++w){
            // Hold the actual PACK slot until its consumer has acknowledged
            // it. Never recycle a page into a concurrent remote read. The
            // first six waits are cumulative; from then on each pop gives
            // one 16-tile credit, followed by a wait for all six slots.
            const uint32_t task=i+w*streams;
            if(w>=slots){wait_count(box+16*(1+w%slots),1);cb_pop_front(16,16);}
            cb_wait_front(16,16*(w<slots?w+1:slots));
            if(active)noc_semaphore_inc(at(task%32,box+16*(1+task/32)),1);
            else {
                mask(store+4096,10+2*task,start,ratio,panel);
                mask(store+6144,11+2*task,start,ratio,panel);
            }
        }
        if(!active)for(uint32_t c=0;c<16;++c)noc_semaphore_inc(at(c,box),1);
        noc_async_atomic_barrier();
        if(active)for(uint32_t w=jobs<=slots?0:jobs-slots;w<jobs;++w)wait_count(box+16*(1+w%slots),1);
        wait_count(box,active?32:16);
        for(uint32_t w=0;w<jobs && w<slots;++w)cb_pop_front(16,16);
    }
#else
    if(!active && i>=16) {
        if constexpr (!GRAPH_SIDE) {
            cb_reserve_back(8,1);
            auto* line=reinterpret_cast<volatile uint32_t*>(get_write_ptr(8));
            line[0]=0;line[1]=0;
            cb_push_back(8,1);
        }
        return;
    }
    if constexpr (!GRAPH_SIDE) {
        const uint32_t tiles=active?20:5+(n+31)/32;
        // A panel straddling the first selective row has at least 482
        // visible globals per lane. Only its last tile ever needs a mask.
        const uint32_t visible=active?panel.visible(i,ratio):0;
        const uint32_t slide=panel.valid(i)?panel.pos(i)-start:0u;
        const bool tail=active && visible<512;
        cb_reserve_back(8,1);
        const uint32_t hdr=get_write_ptr(8);
        noc_async_read(graph_mem(4,256).get_noc_addr(0,graph_arg(9)*64),hdr,64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        auto* line=reinterpret_cast<volatile uint32_t*>(hdr);
        if(active) {
            cb_reserve_back(4,1);
            auto* sink=reinterpret_cast<volatile uint32_t*>(get_write_ptr(4));
            for(uint32_t r=0;r<32;++r) {
                const uint32_t bits=line[r%16],off=(r/16)*512+(r%16)*16;
                for(uint32_t j=0;j<16;++j) {sink[off+j]=bits;sink[off+256+j]=bits;}
            }
            cb_push_back(4,1);
        } else line[1]=line[i];
        line[0]=tiles|(active?0x80000000u:0u)|(tail?0x40000000u:0u);
        cb_push_back(8,1);
        const auto q=graph_mem(0,2048);
        cb_reserve_back(2,16);
        if(active) {
            for(uint32_t j=0;j<16;++j) {
                const uint32_t k=(i+j)%16;
                noc_async_read(q.get_noc_addr(16*i+k),get_write_ptr(2)+k*4096,2048);
                for(uint32_t z=0;z<4;++z)
                    noc_async_read(get_noc_addr(MEM_ZEROS_BASE),get_write_ptr(2)+k*4096+2048+512*z,512);
            }
            noc_async_read_barrier();
        } else for(uint32_t r=0;r<32;++r) {
            const uint32_t dst=get_write_ptr(2)+(r/16)*2048+(r%16)*64;
            for(uint32_t j=0;j<16;++j) {
                const uint32_t k=(i+j)%16;
                noc_async_read(q.get_noc_addr(16*r+k,i*64),dst+k*4096,64);
                noc_async_read(q.get_noc_addr(16*r+k,1024+i*64),dst+k*4096+1024,64);
            }
            if ((r&3)==3) noc_async_read_barrier();
        }
        cb_push_back(2,16);
        wait_count(box,active?10:owners);
        for(uint32_t t=0;t<tiles;++t) {
            if(active && t>=4) wait_count(box+16*(t-3),1);
            cb_reserve_back(3,16);
            const bool masked=!active || (tail && t+1==tiles);
            if(masked) cb_reserve_back(4,1);
            const uint32_t local=active?4:5;
            if(t>=local){
                const uint32_t task=active?32*(t-4)+i:(t-5);
                const uint32_t owner=first+task%streams;
                const auto src=at(owner,get_read_ptr(16)+(task/streams%slots)*65536);
                const uint32_t dst=get_write_ptr(3);
                for(uint32_t k=0;k<8;++k)noc_async_read_one_packet(src+8192*k,dst+8192*k,8192);
                if(!active)for(uint32_t h=0;h<2;++h)for(uint32_t face=0;face<2;++face)
                    noc_async_read(at(owner,store+9*4096+h*2048+face*1024),get_write_ptr(4)+face*2048+h*1024,1024);
                noc_async_read_barrier();
                if(active)noc_semaphore_inc(at(owner,box+16*(1+task/streams%slots)),1);
            }else for(uint32_t half=0;half<2;++half){
                const uint32_t h=2*t+half, dest=get_write_ptr(3)+half*2048;
                if(active){
                    // Sliding 16-record half = suffix of one owner plus
                    // prefix of the next. Every run stays 64-byte aligned.
                    const uint32_t a=first+h+slide/16, skip=(slide%16)*64;
                    for(uint32_t f=0;f<32;++f) {
                        noc_async_read(at(a,store+f*1024+skip),dest+(f/2)*4096+(f%2)*1024,1024-skip);
                        if(skip) noc_async_read(at(a+1,store+f*1024),dest+(f/2)*4096+(f%2)*1024+1024-skip,skip);
                    }
                    noc_async_read_barrier();
                } else {
                    const auto src=at(first+h,store);
                    for(uint32_t k=0;k<16;++k) noc_async_read(src+2048*k,dest+4096*k,2048);
                    if(!active) for(uint32_t face=0;face<2;++face)
                        noc_async_read(src+32768+face*1024,get_write_ptr(4)+face*2048+half*1024,1024);
                }
            }
            noc_async_read_barrier();
            if(tail && t+1==tiles) {
                auto* bits=reinterpret_cast<volatile uint32_t*>(get_write_ptr(4));
                for(uint32_t f=0;f<4;++f)for(uint32_t j=0;j<256;++j)
                    bits[f*256+j]=(480+(f%2)*16+j%16<visible)?0u:0xff800000u;
            }
            cb_push_back(3,16);
            if(masked) cb_push_back(4,1);
        }
        for(uint32_t p=0;p<owners;++p) noc_semaphore_inc(at(first+p,box),1);
        noc_async_atomic_barrier();
        // Use the exact same interleaved phases as Q. A ranked task
        // owns one query, broadcasting its phase over all sixteen heads.
        const auto coeff=graph_mem(11,512);
        for(uint32_t col=0;col<2;++col){
            cb_reserve_back(5,1);
            for(uint32_t r=0;r<32;++r)for(uint32_t f=0;f<2;++f){
                const uint32_t off=(r/16*32+f*16+r%16)*64;
                noc_async_read(coeff.get_noc_addr(active?i:r,128*col+64*f),get_write_ptr(5)+off,64);
            }
            noc_async_read_barrier();cb_push_back(5,1);
        }
    } else {
        // CB11 is live on KV producers, but unused on these consumers.
        // Transpose each 16-head output row directly to 16 consumer L1s,
        // then drain aligned 2 KiB tiles into O_a. Ordered publish on DM1.
        constexpr uint32_t ready=17*16;  // separate from KV ACKs 0..16
        const auto out=graph_mem(5,2048);
        for(uint32_t k=0;k<16;++k) {
            cb_wait_front(17,1);
            uint32_t tile=get_read_ptr(17);
            if(!active) panel.clean(tile);
            else if(!panel.valid(i)) tile=MEM_ZEROS_BASE;
            if(!active) noc_async_write(tile,out.get_noc_addr(16*i+k),2048);
            else for(uint32_t z=0;z<16;++z){
                const uint32_t h=(i+z)%16;
                const auto dst=at(h,store+k*2048+i/16*1024+i%16*32);
                noc_async_write(tile+h*32,dst,32);
                noc_async_write(tile+h*32+(tile==MEM_ZEROS_BASE?0:512),dst+512,32);
            }
            noc_async_write_barrier();cb_pop_front(17,1);
        }
        if(active){
            for(uint32_t h=0;h<16;++h)noc_semaphore_inc(at(h,box+ready),1);
            noc_async_atomic_barrier();
            if(i<16){
                wait_count(box+ready,32);
                for(uint32_t j=0;j<16;++j) {
                    const uint32_t k=(j+i)%16;
                    noc_async_write(store+k*2048,out.get_noc_addr(16*i+k),2048);
                }
                noc_async_write_barrier();
            }
        }
    }
#endif
}
