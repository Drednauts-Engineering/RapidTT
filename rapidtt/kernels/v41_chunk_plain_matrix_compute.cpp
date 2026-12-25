#include "api/compute/matmul.h"
#include "hifi2.hpp"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
    constexpr uint32_t xt=CHUNK_K/32;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0,1,16);
    matmul_init(0,1,1);
#if defined(TRISC_MATH) && RAPIDTT_BFP_PHASE == 2
    static_assert(CHUNK_PITCH==4608);
    bfp_second_phase();
#endif
    const uint32_t stride=get_arg_val<uint32_t>(1), stripes=get_arg_val<uint32_t>(2);
    for (uint32_t s=get_arg_val<uint32_t>(0); s<stripes; s+=stride) {
        cb_wait_front(1,xt);
        cb_wait_front(4,xt);
        for (uint32_t p=0; p<CHUNK_PANELS; ++p) {
            cb_wait_front(0,xt);
            tile_regs_acquire();
            // One product. The outer loop stays: without it the compiler builds another program for the unpacker.
            for (uint32_t op=0; op<1u; ++op)
                for (uint32_t k=0; k<xt; ++k) matmul_tiles(0,1,k,op*xt+k,op);
            tile_regs_commit();
            cb_pop_front(0,xt);
            cb_reserve_back(16,1);
            tile_regs_wait();
            pack_tile(0,16);
            tile_regs_release();
            cb_push_back(16,1);
        }
        cb_pop_front(1,xt);
        cb_pop_front(4,xt);
    }
}
