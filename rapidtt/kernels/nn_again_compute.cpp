#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "nn_again.hpp"
#include "nn_mark.hpp"

// The products of the input with some columns of the matrix, in the order of nn_dense_compute.cpp.
using namespace again;

void kernel_main() {
    if ((NN_WIDE*get_absolute_logical_y()+get_absolute_logical_x())%apart || (NN_WIDE*get_absolute_logical_y()+get_absolute_logical_x())/apart >= workers) return;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_y);
    matmul_block_init(cb_x, cb_w, 0, 1, 1, 1);
    cb_wait_front(cb_plan, 1);
    const uint32_t count = read_tile_value(cb_plan, 0, 0);
    for (uint32_t n = 0; n < count; ++n) {
        tile_regs_acquire();
        for (uint32_t s = 0; s < 2; ++s) {
            constexpr uint32_t inputs[2] = {half, dense::total-half};
            if (!inputs[s]) continue;
            cb_wait_front(cb_x+s, inputs[s]);
            cb_wait_front(cb_w+s, inputs[s]);
            matmul_block_k(cb_x+s, cb_w+s, 0, 0, 0, 0, 1, 1, 1, inputs[s], 1);
            cb_pop_front(cb_w+s, inputs[s]);
        }
        tile_regs_commit();
        cb_reserve_back(cb_y, 1);
        tile_regs_wait();
        pack_tile(0, cb_y);
        tile_regs_release();
        cb_push_back(cb_y, 1);
    }
}
