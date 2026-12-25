#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "nn_column_math.hpp"

// x times a column of tiles, as nn_column_io.cpp brings them. Buffers: 0 x, 1 and 2 the column, 16 a tile of what comes out.
void kernel_main() {
    constexpr uint32_t page = 8;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    constexpr bool few = NN_TALL < 16;                  // otherwise in the order of nn_dense_compute.cpp
    if constexpr (few) {
        MATH((_llk_math_eltwise_unary_sfpu_init_once_()));
        column::begin<NN_TALL>(0, 1);
    } else {
        matmul_block_init(0, 1, 0, 1, 1, NN_INPUTS);
    }
    tile_regs_acquire();
    for (uint32_t k = 0; k < NN_INPUTS; k += page) {
        cb_wait_front(0, k+page);
        cb_wait_front(1, k+page);
        cb_wait_front(2, k+page);
        if constexpr (few) column::add<NN_TALL>(0, 1, k, page);
        else matmul_block_k(0, 1, k, k, 0, 0, 1, 1, NN_INPUTS, page, 1);
    }
    if constexpr (few) column::end<NN_TALL>();
    tile_regs_commit();
    cb_reserve_back(16, 1);
    tile_regs_wait();
    pack_tile(0, 16);
    tile_regs_release();
    cb_push_back(16, 1);
}
