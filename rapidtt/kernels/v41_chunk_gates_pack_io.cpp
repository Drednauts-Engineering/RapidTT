#include "v41_graph.hpp"
#include "v41_attention_slab.hpp"

// A pack task is one original 8-row half of a packer. Scatter its
// 8x16 faces into 32x32 X tiles in K order.
void kernel_main() {
    constexpr uint32_t unit = 2;
    constexpr uint32_t bytes = 512*unit, blocks = 80;
    constexpr uint32_t pitch = blocks*bytes;
    const uint32_t slab = graph_arg(1);
    static_assert(CHUNK_PANELS*blocks*8 <= 110*48);
    for (uint32_t t=graph_first();t<graph_tasks();t+=graph_stride()) {
        const uint32_t row = t/blocks, chunk = t%blocks;
        if constexpr (!GRAPH_SIDE) {
            const auto x = graph_mem(0,pitch);
            const uint32_t stage=get_write_ptr(1);
            cb_reserve_back(0,unit);
            const uint32_t base=get_write_ptr(0);
            for (uint32_t r=0;r<8;++r) noc_async_read(x.get_noc_addr(8*row+r,chunk*bytes),stage+r*bytes,bytes);
            noc_async_read_barrier();
            noc_async_read_one_packet_set_state(get_noc_addr(stage),64);
            for (uint32_t r=0;r<8;++r) {
#pragma GCC unroll 8
                for (uint32_t f=0;f<8*unit;++f)
                    noc_async_read_one_packet_with_state<false>(stage+r*bytes+64*f,base+512*f+64*r);
            }
            noc_async_read_inc_num_issued(unit*64);
            noc_async_read_barrier();
            cb_push_back(0,unit);
        } else {
            cb_wait_front(16,3);
            const uint32_t p=get_read_ptr(16);
            for (uint32_t i=0;i<8;++i) {
                const auto dst=dsa_l1::at(slab,0,(row/4*blocks+chunk)*8+i,2048)+(row%4/2)*1024+(row%2)*256;
                for (uint32_t h=0;h<2;++h) noc_async_write(p+512*i+h*256,dst+h*512,256);
            }
            auto* status=reinterpret_cast<volatile uint32_t*>(p+4096);
            for (uint32_t r=0;r<8;++r) status[r]=status[r*8];
            noc_async_write(p+4096,dsa_l1::at(slab,25,t,64),64);
            noc_async_write_barrier();
            cb_pop_front(16,3);
        }
    }
}
