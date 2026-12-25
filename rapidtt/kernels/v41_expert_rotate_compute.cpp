// The input of the experts, turned by H32: tiles of BF16 by one of 32x32, in FP32 at HiFi4.
// EXPERT_ROT_FAST: four tiles at once, packed as rows into CB16.
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#ifndef EXPERT_ROT_FAST
#define EXPERT_ROT_FAST 0
#endif
#if EXPERT_ROT_FAST
#include "api/compute/pack_untilize.h"
#endif

void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0);
    if (!n) return;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);   // as v41_weight_stream_compute.cpp: in1 (H) is srcA
    matmul_init(0, 1, 0);
#if EXPERT_ROT_FAST
    pack_untilize_dest_init<4>(16);
    cb_wait_front(1, 1);
    for (uint32_t i = 0; i < n; i += 4u) {
        cb_wait_front(0, 4);
        tile_regs_acquire();
        matmul_tiles(0, 1, 0, 0, 0);
        matmul_tiles(0, 1, 1, 0, 1);
        matmul_tiles(0, 1, 2, 0, 2);
        matmul_tiles(0, 1, 3, 0, 3);
        tile_regs_commit();
        cb_pop_front(0, 4);
        cb_reserve_back(16, 4);
        tile_regs_wait();
        pack_untilize_dest<4>(16, 1);
        tile_regs_release();
        cb_push_back(16, 4);
    }
    cb_pop_front(1, 1);
#else
    cb_wait_front(1, 1);
    for (uint32_t i = 0; i < n; ++i) {
        cb_wait_front(0, 1);
        tile_regs_acquire();
        matmul_tiles(0, 1, 0, 0, 0);
        tile_regs_commit();
        cb_pop_front(0, 1);
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
    cb_pop_front(1, 1);
#endif
}
