#include "v41_chunk_index_panel.hpp"
#include "v41_kv_pages.hpp"
#include "internal/firmware_common.h"
#include "mcast.hpp"  // ring: eleven senders per row

namespace {
constexpr uint32_t nx=11, ny=10, slots=ROWS_SCORE_KSLOTS;
constexpr uint32_t group_bytes=16*1088, group_keys=128;
static_assert(slots==nx && (ROWS_SCORE_QUERIES==3 || ROWS_SCORE_QUERIES==6) && ROWS_SCORE_GROUP==4);

uint64_t row_address(uint32_t y,uint32_t addr) {
    const auto a=get_virtual_coord_from_worker_logical_coord(0,y);
    const auto b=get_virtual_coord_from_worker_logical_coord(nx-1,y);
    return get_noc_multicast_addr(a.x,a.y,b.x,b.y,addr);
}
// Each worker owns two of 22 groups in this stripe. The first barrier
// protects receiver slots. The second publishes the entire superchunk.
// Only the horizontal root touches the multicast flag's source line.
inline void row_sync(uint32_t x,uint32_t y,uint32_t box) {
    auto* sem=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box);
    if(!x) {
        noc_semaphore_wait(sem,nx-1);
        noc_semaphore_set(sem,0);
        noc_semaphore_set(sem+8,1);
        mcast::flag(box+32,row_address(y,box+16),nx-1);
        noc_async_write_barrier();
        noc_semaphore_set(sem+8,0);
    } else {
        const auto root=get_virtual_coord_from_worker_logical_coord(0,y);
        noc_semaphore_inc(get_noc_addr(root.x,root.y,box),1);
        noc_async_atomic_barrier();
        noc_semaphore_wait(sem+4,1);
        noc_semaphore_set(sem+4,0);
    }
}
struct Writer {
    uint32_t slot=0;
    uint64_t fence_addr[8]={};
    uint32_t fence_len[8]={};
    uint8_t fence_mask=0u;
    inline void save_fence(uint32_t bk, uint32_t src_addr, uint64_t dst_addr, uint32_t wbytes) {
        const uint32_t flen = wbytes < 32u ? wbytes : 32u;
        const uint32_t words = (flen + 3u) >> 2;
        const auto* s = reinterpret_cast<const uint32_t*>(src_addr);
        volatile tt_l1_ptr uint32_t* d =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(11) + 1152u + bk * 32u);
        for (uint32_t w = 0u; w < words; ++w) d[w] = s[w];
        fence_addr[bk] = dst_addr;
        fence_len[bk] = flen;
        fence_mask |= static_cast<uint8_t>(1u << bk);
    }
    inline void fence() {
#ifdef __riscv
        if (fence_mask) {
            noc_async_posted_writes_flushed();
            asm volatile("fence" ::: "memory");
            for (uint32_t bk = 0u; bk < 8u; ++bk) {
                if (fence_mask & (1u << bk)) {
                    noc_async_write<NOC_MAX_BURST_SIZE + 1, true, false>(
                        get_write_ptr(11) + 1152u + bk * 32u, fence_addr[bk], fence_len[bk]);
                    noc_async_write_barrier();
                }
            }
            fence_mask = 0u;
        }
#endif
    }
#if INDEX_SUBSET
    const uint32_t* lists=nullptr;
    uint32_t cursor[3]={};
    // The block tree emits strictly increasing keys. Each stripe owns
    // disjoint logical intervals, so scatter the requested eight-word runs
    // directly from the compact pack. No dense score readback.
    void issue(uint32_t row,uint32_t start,uint32_t n,uint32_t buf) {
        const uint32_t q=row/nx;
        const auto* ids=lists+q*2048;
        uint32_t j=cursor[q];
        const uint32_t b=start/8;
        while(j+15<2048 && ids[j+15]<b) j+=16;
        while(j<2048 && ids[j]<b) ++j;
        const auto dst=graph_mem(4,8192);
        while(j<2048 && ids[j]<b+16) {
            const uint32_t pos=ids[j]*8;
            const uint32_t pg=8*row+j/256;
            const uint64_t d=dst.get_noc_addr(pg,32*(j%256));
            const uint32_t wbytes=n-pos<8?(n-pos)*4:32;
            const uint32_t src=buf+4*(pos-start);
#ifdef __riscv
            noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(src, d, wbytes);
            save_fence(pg & 7u, src, d, wbytes);
#else
            noc_async_write(src, d, wbytes);
#endif
            ++j;
        }
        cursor[q]=j;
    }
#endif
    void emit(uint32_t row, uint32_t pages, uint32_t start, uint32_t n) {
        cb_wait_front(16,1);
        invalidate_l1_cache();
        const auto* tile=reinterpret_cast<const uint32_t*>(get_read_ptr(16));
        if(start<n) {
            const uint32_t buf=get_write_ptr(11)+576*slot;
            auto* out=reinterpret_cast<uint32_t*>(buf);
            for(uint32_t h=0;h<2;++h) {
#pragma GCC unroll 16
                for(uint32_t i=0;i<16;++i) {
                    const uint32_t off=h*256+i*16;
                    out[64*h+i]=tile[off];
                    out[64*h+i+16]=tile[off+512];
                    out[64*h+i+32]=tile[off+1];
                    out[64*h+i+48]=tile[off+513];
                }
            }
            asm volatile("" ::: "memory");
#if INDEX_SUBSET
            if(lists && n>16384) issue(row,start,n,buf);
            else
#endif
            {
                const uint32_t pg=row*pages+start/2048;
                const auto dst=graph_mem(4,8192).get_noc_addr(pg,(start%2048)*4);
                const uint32_t len=n-start<128?n-start:128;
                const uint32_t wbytes=len*4;
#ifdef __riscv
                noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(buf, dst, wbytes);
                save_fence(pg & 7u, buf, dst, wbytes);
#else
                noc_async_write(buf, dst, wbytes);
#endif
            }
            slot^=1;
#ifdef __riscv
            if(!slot) noc_async_posted_writes_flushed();
#else
            if(!slot) noc_async_writes_flushed();
#endif
        }
        cb_pop_front(16,1);
    }
};

inline void meta(uint32_t rows,uint32_t groups) {
    cb_reserve_back(9,1);
    auto* m=reinterpret_cast<volatile uint32_t*>(get_write_ptr(9));
    for(uint32_t i=0;i<ROWS_SCORE_QUERIES;++i) m[i]=i<rows?groups*4:0;
    m[ROWS_SCORE_QUERIES]=0;
    cb_push_back(9,1);
}
inline void query(uint32_t row,uint32_t index) {
    const uint32_t cb=index&1?2:0;
    cb_reserve_back(cb,4);
    const uint32_t ptr=get_write_ptr(cb);
    for(uint32_t h=0;h<32;++h)
        noc_async_read(graph_mem(1,512).get_noc_addr(row*32+h),ptr+512*h,512);
    noc_async_read_barrier();
    cb_push_back(cb,4);
}
inline void gates(uint32_t first,uint32_t count) {
    cb_reserve_back(1,1);
    for(uint32_t i=0;i<count;++i) {
        const uint32_t ptr=get_write_ptr(1)+256*(i%4)+2048*(i/4);
        for(uint32_t h=0;h<2;++h)
            noc_async_read(graph_mem(2,128).get_noc_addr(first+nx*i,h*64),ptr+h*1024,64);
    }
    noc_async_read_barrier();
    cb_push_back(1,1);
}

template<class Mem>
inline void gather(const Mem& keys,const volatile uint32_t* pt,const volatile uint32_t* ids,
                   uint32_t first,uint32_t n,uint32_t dst) {
    const uint32_t exps=get_write_ptr(14)+GRAPH_SIDE*4096;
    const auto zero=get_noc_addr(MEM_ZEROS_BASE);
    uint32_t srcq[16];
    for(uint32_t b=0;b<16;++b) {
        const uint32_t id=ids[first/8+b];
        const uint32_t pg=id<(n+7)/8?dsa_paged::pt_page(pt,id*8):dsa_paged::INVALID;
        const bool valid=pg!=dsa_paged::INVALID;
        const uint32_t q=valid?id%4:0;
        srcq[b]=q;
        const uint32_t base=dsa_paged::pt_panel(pg,id/4)*4;
        const uint32_t in=64+512*(q/2)+128*(q%2);
#pragma GCC unroll 4
        for(uint32_t k=0;k<4;++k) {
            const uint32_t out=dst+(b/4*4+k)*1088+64+512*(b%4/2)+128*(b%2);
            const auto src=valid?keys.get_noc_addr(base+k):zero;
            noc_async_read_one_packet(valid?src+in:zero,out,128);
            noc_async_read_one_packet(valid?src+in+256:zero,out+256,128);
            noc_async_read_one_packet(src,exps+64*(4*b+k),64);
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    for(uint32_t b=0;b<16;++b) {
        const uint32_t q=srcq[b];
#pragma GCC unroll 4
        for(uint32_t k=0;k<4;++k) {
            const uint32_t out=dst+(b/4*4+k)*1088+32*(b%4/2)+8*(b%2);
            const uint32_t in=exps+64*(4*b+k)+32*(q/2)+8*(q%2);
            const auto* rd=reinterpret_cast<const uint32_t*>(in);
            auto* wr=reinterpret_cast<uint32_t*>(out);
            wr[0]=rd[0]; wr[1]=rd[1]; wr[4]=rd[4]; wr[5]=rd[5];
        }
    }
}
}

void kernel_main() {
    const uint32_t me=graph_first(), x=me%nx, y=me/nx, box=graph_arg(5);
    const uint32_t ctrl=get_write_ptr(10)+GRAPH_SIDE*64*ROWS_SCORE_BATCH;
    const uint32_t pass=graph_arg(7+INDEX_SUBSET);
#if INDEX_WIDE
    const uint32_t part=0, offset=pass*W14Panel::span;
#else
    [[maybe_unused]] const uint32_t part=pass, offset=0;
#endif
    const W14Panel p(ctrl,pass);
    const uint32_t end=p.end,slot=p.slot,scale=p.scale;
    auto visible=[&](uint32_t r) {return p.visible(r);};
    const uint32_t rows=p.rows, pages=INDEX_SUBSET?8:p.pages;
    const bool subset=INDEX_SUBSET && end>INDEX_DENSE_PAGES*2048;
    const uint32_t first=part*rows;
    const uint32_t qcount=x<rows?1+(rows-1-x)/nx:0;
    const auto keys=graph_mem(3,1088);
    const auto* pt=(end && part<scale && (subset || !GRAPH_SIDE)) ?
        dsa_paged::pt_load_slot(graph_mem(6,1024),slot,get_write_ptr(12)+1024*GRAPH_SIDE):nullptr;
    Writer writer;
#if INDEX_SUBSET
    if constexpr(GRAPH_SIDE) if(end>16384 && !subset) {
        const uint32_t addr=get_write_ptr(13)+8192;
        for(uint32_t a=0;a<qcount;++a) {
            const uint32_t r=x+a*nx;
            if(visible(r)>16384)
                noc_async_read(graph_mem(7,8192).get_noc_addr(r),addr+8192*a,8192);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        writer.lists=reinterpret_cast<const uint32_t*>(addr);
    }
#endif
    for(uint32_t task=me;task<graph_tasks();task+=graph_stride()) {
        if(!end || part>=scale || (!subset && task!=me)) {
            if constexpr(!GRAPH_SIDE) meta(0,0);
            continue;
        }
#if INDEX_SUBSET
        if(subset) {
            // Ten disjoint contiguous stripes per row. The last stripe has
            // eleven groups. A worker processes at most three stripes.
            const uint32_t row=task/10, stripe=task%10, n=visible(row);
            const uint32_t base=stripe*13, groups=base+13<=128?13:128-base;
            const uint32_t live=n>16384?16384-((0u-n)&7u):n;
            if constexpr (!GRAPH_SIDE) meta(1,n?groups:0);
            if(!n) continue;
            if constexpr (!GRAPH_SIDE) {query(row,0);gates(row,1);}
            const uint32_t ids=get_write_ptr(13)+GRAPH_SIDE*8192;
            if(n>16384) {
                noc_async_read(graph_mem(7,8192).get_noc_addr(row,base*64),ids+base*64,groups*64);
                noc_async_read_barrier();
                invalidate_l1_cache();
            }
            const uint32_t cb=25+GRAPH_SIDE;
            cb_reserve_back(cb,16*slots);
            const uint32_t addr=get_write_ptr(cb);
            for(uint32_t j=GRAPH_SIDE;j<groups;j+=2) {
                const uint32_t pos=(base+j)*128, out=addr+(j/2)*group_bytes;
                if(n>16384) gather(keys,pt,reinterpret_cast<const volatile uint32_t*>(ids),pos,n,out);
                else {
                    for(uint32_t t=0;t<4;++t)
                        dsa_paged::read_tiles<0,1>(keys,pt,pos+32*t,out+4352*t);
                    noc_async_read_barrier();
                }
            }
            cb_push_back(cb,16*slots);
            if constexpr (GRAPH_SIDE) {
                for(uint32_t j=0;j<groups;++j) writer.emit(row,8,(base+j)*128,live);
            }
            continue;
        }
#endif
        // Each column handles up to six Q rows. All columns consume
        // identical K credits, including the idle columns of an 8-row tail.
        const uint32_t groups=end>y*128?(end-y*128+1279)/1280:0;
        if constexpr (!GRAPH_SIDE) meta(qcount?qcount:1,groups);
        if(!groups) continue;
        const uint32_t q0=first+(qcount?x:0);
        if constexpr (!GRAPH_SIDE) {
            query(q0,0);
            for(uint32_t a=2;a<qcount;a+=2) query(q0+nx*a,a);
            gates(q0,qcount?qcount:1);
        } else for(uint32_t a=1;a<qcount;a+=2) query(q0+nx*a,a);
#if INDEX_SUBSET
        for(uint32_t begin=0;begin<groups;begin+=slots*2) {
            const uint32_t cnt=groups-begin<slots*2?groups-begin:slots*2;
            if constexpr (!GRAPH_SIDE) {
                cb_reserve_back(25,16*slots);
                if(cnt>1) cb_reserve_back(26,16*slots);
                row_sync(x,y,box);
                for(uint32_t side=0;side<2;++side) {
                    const uint32_t j=2*x+side;
                    if(j>=cnt) continue;
                    const uint32_t pos=(y+(begin+j)*ny)*128;
                    const uint32_t dst=get_write_ptr(25+side)+x*group_bytes;
                    for(uint32_t t=0;t<4 && pos+t*32<end;++t)
                        dsa_paged::read_tiles<0,1>(keys,pt,offset+pos+t*32,dst+t*4352);
                    noc_async_read_barrier();
                    for(uint32_t off=0;off<group_bytes;off+=8192) {
                        const uint32_t len=group_bytes-off<8192?group_bytes-off:8192;
                        mcast::write(dst+off,row_address(y,dst+off),len,nx-1);
                    }
                }
                noc_async_write_barrier();
                row_sync(x,y,box+64);
                cb_push_back(25,16*slots);
                if(cnt>1) cb_push_back(26,16*slots);
            } else {
                for(uint32_t a=0;a<(qcount?qcount:1);++a) {
                    const uint32_t r=x+a*nx, n=r<rows?visible(first+r):0;
                    for(uint32_t j=0;j<cnt;++j) writer.emit(r,pages,(y+(begin+j)*ny)*128,n);
                }
            }
        }
#else
        // CB25 and CB26 each have independent receiver credits and
        // publication semaphores. The next bank can fill during compute.
        for(uint32_t begin=0;begin<groups;begin+=slots) {
            const uint32_t cnt=groups-begin<slots?groups-begin:slots;
            if constexpr (!GRAPH_SIDE) {
                const uint32_t side=begin/slots%2, cb=25+side;
                cb_reserve_back(cb,16*slots);
                const uint32_t dst=get_write_ptr(cb)+x*group_bytes;
                if(x<cnt) {
                    const uint32_t pos=(y+(begin+x)*ny)*128;
                    for(uint32_t t=0;t<4 && pos+t*32<end;++t)
                        dsa_paged::read_tiles<0,1>(keys,pt,offset+pos+t*32,dst+t*4352);
                }
                // Read into my own column while peers reserve their slots.
                row_sync(x,y,box+128*side);
                if(x<cnt) {
                    noc_async_read_barrier();
                    for(uint32_t off=0;off<group_bytes;off+=8192) {
                        const uint32_t len=group_bytes-off<8192?group_bytes-off:8192;
                        mcast::write(dst+off,row_address(y,dst+off),len,nx-1);
                    }
                }
                noc_async_write_barrier();
                row_sync(x,y,box+128*side+64);
                cb_push_back(cb,16*slots);
            } else {
                for(uint32_t a=0;a<(qcount?qcount:1);++a) {
                    const uint32_t r=x+a*nx, n=r<rows?visible(first+r):0;
                    for(uint32_t j=0;j<cnt;++j) writer.emit(r,pages,(y+(begin+j)*ny)*128,n);
                }
            }
        }
#endif
    }
    if constexpr(GRAPH_SIDE) { writer.fence(); noc_async_write_barrier(); }
}
