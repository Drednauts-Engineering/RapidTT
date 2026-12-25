// Products of the same tiles in L1 again and again, for tests/test_card_clock.py: NN_TIMES times 8 sums of NN_DEEP products. Nothing leaves DST.
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 0);
    matmul_block_init(0, 1, 0, 8, 1, 1);
    for (uint32_t i = 0; i < NN_TIMES; ++i) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < NN_DEEP; ++k) matmul_block(0, 1, k, 8*k, 0, 0, 8, 1, 1);
        tile_regs_commit();
        tile_regs_wait();
        tile_regs_release();
    }
}
