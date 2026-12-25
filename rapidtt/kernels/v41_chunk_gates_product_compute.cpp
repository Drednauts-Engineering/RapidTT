#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
    constexpr uint32_t wt=16, xt=wt;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0,1,16);
    if (!get_arg_val<uint32_t>(0)) return;
    matmul_init(0,1,1);
    cb_wait_front(1,wt);
    for (uint32_t p=0;p<CHUNK_PANELS;++p) {
        cb_wait_front(0,xt);
        tile_regs_acquire();
        for (uint32_t k=0;k<xt;++k) matmul_tiles(0,1,k,k,0);
        tile_regs_commit();
        cb_pop_front(0,xt);
        cb_reserve_back(16,1);
        tile_regs_wait();
        pack_tile(0,16);
        tile_regs_release();
        cb_push_back(16,1);
    }
    cb_pop_front(1,wt);
}
