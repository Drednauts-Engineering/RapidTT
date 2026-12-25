#include "v41_chunk_io_fence.hpp"
#include "v41_chunk_collapse.hpp"
#include "v41_attention_slab.hpp"
// One 320-column producer and consumer per strip. The collapse CQ drains
// before normalization and the TP slab is then dead. Preserve the original
// 80*16 partials and SFPU normalization order, not just the RMS formula.
namespace hyper_streams {
constexpr uint32_t bytes=1280, sums_bytes=320;
static_assert(norm_cols==320 && norm_bands==16 && width==5120);
inline auto plane(uint32_t slab,uint32_t task) {
    return dsa_l1::at(slab,0,task,4096);
}
inline void mix_io() {
    const auto h=graph_mem(0,streams*width*4);
    const auto gate=graph_mem(1,128);
    for (uint32_t task=graph_first();task<graph_tasks();task+=graph_stride()) {
        const uint32_t row=task/16, offset=(task%16)*bytes;
        if constexpr (GRAPH_SIDE==0) {
            cb_reserve_back(0,inputs);
            const uint32_t tile=get_write_ptr(0);
            noc_async_read(gate.get_noc_addr(row),tile+coeff_at*band_bytes,update?128:64);
            for(uint32_t i=0;i<streams;++i)
                noc_async_read(h.get_noc_addr(row,i*width*4+offset),tile+i*bytes,bytes);
            if constexpr (update) noc_async_read(graph_mem(2,width*4).get_noc_addr(row,offset),tile+branch*bytes,bytes);
            noc_async_read_barrier();invalidate_l1_cache();
            const auto* src=reinterpret_cast<const volatile uint32_t*>(tile+coeff_at*band_bytes);
            auto* dst=reinterpret_cast<volatile uint32_t*>(tile+gates*band_bytes);
            for(uint32_t k=collapse?pre:post;k<(update?comb+streams:post);++k)
                for(uint32_t i=0;i<streams;++i) dst[16*i+2*k]=src[streams*k+i];
            cb_push_back(0,inputs);
        } else {
            cb_wait_front(16,outputs);
            const uint32_t tile=get_read_ptr(16)-pack_first*4096;
            if constexpr (update) for(uint32_t i=0;i<streams;++i)
                noc_async_write(tile+updated*band_bytes+i*bytes,h.get_noc_addr(row,i*width*4+offset),bytes);
            if constexpr (collapse) {
                const auto out=plane(graph_arg(2+update),task);
                noc_async_write(tile+collapsed*band_bytes,out,bytes);
                for(uint32_t i=0;i<5;++i)
                    noc_async_write(tile+(squares+i)*band_bytes,out+bytes+64*i,64);
            }
            noc_async_write_barrier();cb_pop_front(16,outputs);
        }
    }
}
inline void normalize_io() {
    const auto x=graph_mem(0,width*4),gamma=graph_mem(1,width*4);
    const uint32_t slab=graph_arg(2);
    for(uint32_t task=graph_first();task<graph_tasks();task+=graph_stride()) {
        const uint32_t row=task/16,offset=(task%16)*bytes;
        if constexpr (GRAPH_SIDE==0) {
            cb_reserve_back(0,inputs);
            const uint32_t tile=get_write_ptr(0);
            noc_async_read(plane(slab,task),tile,bytes);
            noc_async_read(gamma.get_noc_addr(0,offset),tile+bytes,bytes);
            for(uint32_t i=0;i<16;++i)
                noc_async_read(plane(slab,16*row+i)+bytes,tile+2*bytes+i*sums_bytes,sums_bytes);
            noc_async_read_barrier();cb_push_back(0,inputs);
        } else {
            cb_wait_front(16,1);cb_wait_front(17,1);
            noc_async_write(get_read_ptr(16),x.get_noc_addr(row,offset),bytes);
            noc_async_write(get_read_ptr(17),graph_mem(3,width*2).get_noc_addr(row,offset/2),bytes/2);
            noc_async_write_barrier();cb_pop_front(17,1);cb_pop_front(16,1);
        }
    }
}
}
void kernel_main(){
    if constexpr(hyper_streams::mode==hyper_streams::Mode::Normalize) hyper_streams::normalize_io();
    else hyper_streams::mix_io();
}
