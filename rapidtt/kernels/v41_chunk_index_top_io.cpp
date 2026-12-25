#include "v41_chunk_index_panel.hpp"
#define kernel_main short_tree_main
#include "v41_index_top_io.cpp"
#undef kernel_main

namespace {
#include "v41_chunk_index_cutoff.hpp"
constexpr uint32_t group_pass=0, refine_pass=1, candidate_pass=2;
constexpr bool groups=INDEX_KIND==group_pass, refine=INDEX_KIND==refine_pass;
constexpr uint32_t needed=INDEX_KIND==candidate_pass?2048:512;
constexpr uint32_t send_at=17*packet_stride, select_at=send_at+packet_stride;
constexpr uint32_t score_at=select_at+8192, old_at=score_at+8192;
constexpr uint32_t cutoff_at=old_at+8192, indices_at=cutoff_at+64, heap_at=indices_at+2048;
constexpr uint32_t ticket=10*8192;
static_assert(heap_at+1280<=44*8192);
inline uint32_t extent(uint32_t n,uint32_t pass) {
    if constexpr(groups) return n>32768?(n+63)/64:0;
    if constexpr(refine) return n>32768?32768:n;
    return pass || n>16384?(n+7)/8:0;
}
inline void await_and_reset(uint32_t ptr,uint32_t n) {
    auto* sem=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ptr);
    noc_semaphore_wait(sem,n);
    noc_semaphore_set(sem,0);
    invalidate_l1_cache();
}
inline void command(uint32_t a,uint32_t b,uint32_t c) {
    cb_reserve_back(9,1);
    auto* v=reinterpret_cast<volatile uint32_t*>(get_write_ptr(9));
    v[0]=a; v[1]=b; v[2]=c;
    cb_push_back(9,1);
}
inline uint32_t packet(const uint32_t* mask,uint32_t base,uint32_t strips,uint32_t* dest) {
    uint32_t size=2;
    for(uint32_t field=0;field<2;++field) {
        uint32_t count=0;
        for(uint32_t s=0;s<strips;++s) {
            uint32_t even=mask[32*s+field],odd=mask[32*s+16+field];
            if(even|odd) emit_strip_ids(even,odd,base+64*s,dest+size,count,needed+2-size);
        }
        dest[field]=count;
        size+=count;
    }
    return (size*4+31)&~31u;
}
// Tile order is chronological, including the old winners in leaf zero.
// Keep all strictly greater items, then fill remaining ties in ID order.
inline void merge_ids(const uint32_t* packets,uint32_t leaves,uint32_t* out,uint32_t* words) {
    uint32_t ties=needed;
    for(uint32_t j=0;j<leaves;++j) ties-=packets[j*(packet_stride/4)];
    for(uint32_t j=0;j<leaves;++j) {
        const auto* pkt=packets+j*(packet_stride/4);
        const uint32_t high=pkt[0],equal=pkt[1]<ties?pkt[1]:ties;
        ties-=equal;
        const auto* ids=pkt+2;
        const auto* vals=ids+high+pkt[1];
        uint32_t i=0,t=high;
        while(i<high || t<high+equal) {
            const uint32_t k=(t==high+equal || (i<high && ids[i]<ids[t]))?i++:t++;
            *out++=ids[k];
            if constexpr(!groups) *words++=vals[k];
        }
    }
}
}

void kernel_main() {
    const uint32_t me=graph_first(),workers=graph_stride(),work=graph_tasks();
    const uint32_t sync=graph_arg(3),raw=get_write_ptr(20),buf=get_write_ptr(21);
    const auto* packets=reinterpret_cast<const uint32_t*>(buf);
    const uint32_t pass=graph_arg(groups?4:refine?6:5);
    const uint32_t prior=!groups && pass?1:0;
    constexpr uint32_t stride=groups?1:refine?17:9;
    constexpr uint32_t saved=refine?5:4;
    if constexpr (!GRAPH_SIDE) {
        const W14Panel p(get_write_ptr(10),pass);
        if(!extent(p.end,pass)) {
            push_msg8(~0u);
            command(~0u,0,0);
            return;
        }
        const auto src=graph_mem(1,8192);
        auto counts=[&](uint32_t row) {return p.visible(row);};
        uint32_t live[10],tasks=0;
        for(uint32_t task=me;task<work;task+=workers) {
            const uint32_t r=task/stride,leaf_id=task%stride, j=leaf_id-prior;
            const uint32_t n=counts(r),len=extent(n,pass),begin=j*2048;
            const uint32_t k=tasks++,dst=raw+k*8192;
            uint32_t size=!len?0:leaf_id<prior?needed:len>begin?len-begin:0;
            if(size>2048) size=2048;
            if(size) {
                if(leaf_id<prior) {
                    noc_async_read(graph_mem(saved,needed*4).get_noc_addr(r),dst,needed*4);
                } else if(refine && n>32768) {
                    const uint32_t ptr=buf+indices_at;
                    noc_async_read(graph_mem(4,2048).get_noc_addr(r,j*128),ptr,128);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    const auto* ids=reinterpret_cast<const uint32_t*>(ptr);
                    for(uint32_t l=0;l<32;++l) {
                        const uint32_t id=ids[l];
                        noc_async_read(src.get_noc_addr(r*64+id/32,(id%32)*256),dst+l*256,256);
                        if(64*id+64>n) size=64*l+n-64*id;
                    }
                } else noc_async_read(src.get_noc_addr(r*(groups?1:refine?64:8)+j),dst,8192);
                noc_async_read_barrier();
            }
            live[k]=size;
            push_msg8((r<<24)|(leaf_id<<16)|size);
            command(size,k,0);
        }

        const uint32_t owner_row=workers-1-me;
        const uint32_t n=counts(owner_row), length=extent(n,pass);
        const uint32_t leaves=length?(length+2047)/2048+prior:0;
        if(leaves) {
            await_and_reset(sync,leaves);
            const uint32_t cutoff=v41_chunk_index_cutoff<needed>(packets,leaves,reinterpret_cast<uint32_t*>(buf+heap_at));
            *reinterpret_cast<volatile uint32_t*>(buf+cutoff_at)=cutoff;
            for(uint32_t j=0;j<leaves;++j) {
                uint32_t task=owner_row*stride+j;
                noc_async_write(buf+cutoff_at,worker_l1_addr(task%workers,raw+ticket+64*(task/workers)),64);
            }
            noc_async_write_barrier();
            for(uint32_t j=0;j<leaves;++j) {
                uint32_t task=owner_row*stride+j;
                noc_semaphore_inc(worker_l1_addr(task%workers,sync+16+4*(task/workers)),1);
            }
            noc_async_atomic_barrier();
        }
        for(uint32_t k=0;k<tasks;++k) if(live[k]) {
            await_and_reset(sync+16+4*k,1);
            command(live[k],*reinterpret_cast<const volatile uint32_t*>(raw+ticket+64*k),k);
        }
        if(leaves) {
            const auto output=graph_mem(2,needed*4);
            if(prior) noc_async_read(output.get_noc_addr(owner_row),buf+old_at,needed*4);
            if(refine && n>32768)
                noc_async_read(graph_mem(4,2048).get_noc_addr(owner_row),buf+indices_at,2048);
            await_and_reset(sync+4,leaves);
            auto* sel=reinterpret_cast<uint32_t*>(buf+select_at);
            auto* values=reinterpret_cast<uint32_t*>(buf+score_at);
            merge_ids(packets,leaves,sel,values);
            if constexpr(!groups) {
                noc_async_read_barrier();
                invalidate_l1_cache();
                const auto* ids=reinterpret_cast<const uint32_t*>(buf+indices_at);
                const auto* old=reinterpret_cast<const uint32_t*>(buf+old_at);
                for(uint32_t i=0;i<needed;++i) {
                    uint32_t z=sel[i];
                    if(prior && z<2048) sel[i]=old[z];
                    else {
                        z-=prior*2048;
                        if(refine && n>32768) z=64*ids[z/64]+z%64;
                        sel[i]=p.base/(refine?1:8)+z;
                    }
                }
                if(p.total(owner_row)>p.base+p.span)
                    noc_async_write(buf+score_at,graph_mem(saved,needed*4).get_noc_addr(owner_row),needed*4);
                else if constexpr(!refine) sel[needed-1]=(p.total(owner_row)-1)/8;
            }
            asm volatile("" ::: "memory");
            noc_async_write(buf+select_at,output.get_noc_addr(owner_row),needed*4);
            noc_async_write_barrier();
        }
    } else {
        uint32_t jobs[10],where[10],count=0;
        for(uint32_t i=me;i<work;i+=workers) {
            const uint32_t job=pop_msg8();
            if(job==~0u) return;
            if(!(job&65535)) continue;
            where[count]=(i-me)/workers; jobs[count++]=job;
            const uint32_t owner=workers-1-(job>>24),off=((job>>16)&255)*packet_stride;
            cb_wait_front(16,2);
            noc_async_write(get_read_ptr(16),worker_l1_addr(owner,buf+off),8192);
            noc_async_write_barrier();
            cb_pop_front(16,2);
            noc_semaphore_inc(worker_l1_addr(owner,sync),1);
        }
        for(uint32_t i=0;i<count;++i) {
            const uint32_t job=jobs[i],owner=workers-1-(job>>24),leaf_id=(job>>16)&255;
            cb_wait_front(17,1);
            const auto* mask=reinterpret_cast<const uint32_t*>(get_read_ptr(17));
            uint32_t bytes=packet(mask,leaf_id*2048,((job&65535)+63)/64,
                                        reinterpret_cast<uint32_t*>(buf+send_at));
            if constexpr(!groups) {
                auto* dst=reinterpret_cast<uint32_t*>(buf+send_at);
                const uint32_t n=dst[0]+dst[1];
                const auto* words=reinterpret_cast<const uint32_t*>(raw+where[i]*8192);
                for(uint32_t t=0;t<n;++t) dst[2+n+t]=words[dst[2+t]&2047];
                bytes=((2+n*2)*4+31)&~31u;
            }
            cb_pop_front(17,1);
            asm volatile("" ::: "memory");
            noc_async_write(buf+send_at,worker_l1_addr(owner,buf+leaf_id*packet_stride),bytes);
            noc_async_write_barrier();
            noc_semaphore_inc(worker_l1_addr(owner,sync+4),1);
        }
        noc_async_atomic_barrier();
    }
}
