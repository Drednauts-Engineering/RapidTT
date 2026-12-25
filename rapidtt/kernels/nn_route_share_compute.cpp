#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "nn_route.hpp"
#include "nn_route_math.hpp"

// The weights of the chosen experts: the values of a row, in the first 16 columns, through a softmax or divided by their sum, times the
// scale.
using namespace route;

void kernel_main() {
    compute_kernel_hw_startup(cb_values, cb_shares);
    MATH((_llk_math_eltwise_unary_sfpu_init_once_()));
    MATH((ckernel::sfpu::sfpu_reciprocal_init<false>()));
    copy_init(cb_values);
#if NN_CAST
    cb_wait_front(cb_x, inputs);   // the senders of x are done: the root can send the table, even when no row was live
#endif
    cb_wait_front(cb_values, 1);
    tile_regs_acquire();
    copy_tile(cb_values, 0, 0);
    MATH((weigh<most>(get_common_arg_val<uint32_t>(6))));
    tile_regs_commit();
    cb_reserve_back(cb_shares, 1);
    tile_regs_wait();
    pack_tile(0, cb_shares);
    tile_regs_release();
    cb_push_back(cb_shares, 1);
    cb_pop_front(cb_values, 1);
}
