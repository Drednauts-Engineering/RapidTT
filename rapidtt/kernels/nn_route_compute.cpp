#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "nn_route.hpp"
#include "nn_route_math.hpp"
#include "nn_column_math.hpp"

// The logits of 32 experts, for all rows. For a router with a bias: DST[0] the score with which it chooses, DST[1] the value of the
// expert. For one without: DST[0] the logits. For the shared expert: DST[0] the sigmoid of its logit. And with NN_INPUT a tile of the input of the experts.
using namespace route;

void kernel_main() {
    if constexpr (NN_LEAST != 0) {
        invalidate_l1_cache();
        if (few(get_common_arg_val<uint32_t>(1))) return;
    }
    const uint32_t core = NN_WIDE*get_absolute_logical_y()+get_absolute_logical_x(), column = me(core);
#ifdef NN_INPUT
    const uint32_t i = nn::column::number(core), out = i < NN_BEFORE ? cb_input : cb_scores;
    if (i >= NN_OUTPUTS && i < NN_BEFORE) return;       // here only to fill the rectangle
#else
    constexpr uint32_t out = cb_scores;
#endif
    const bool biased = NN_BIAS && column < columns;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_matrix, out);
    MATH((_llk_math_eltwise_unary_sfpu_init_once_()));
    MATH((ckernel::sfpu::sfpu_reciprocal_init<false>()));
    column::begin<rows>(cb_x, cb_matrix);
    tile_regs_acquire();
    for (uint32_t k = 0; k < inputs; k += page) {
        cb_wait_front(cb_x, k+page);
        cb_wait_front(cb_matrix, k+page);
        cb_wait_front(cb_matrix+3, k+page);
        column::add<rows>(cb_x, cb_matrix, k, page);
    }
    column::end<rows>();
    if (biased) {
        reconfig_data_format_srca(cb_matrix, cb_bias);
        copy_init(cb_bias);
        cb_wait_front(cb_bias, 1);
        copy_tile(cb_bias, 0, 1);
        MATH((score<true>()));
    } else if (column == columns) {
        MATH((score<false>()));
    }
    tile_regs_commit();
    cb_reserve_back(out, 1+biased);
    tile_regs_wait();
    pack_tile(0, out);
    if (biased) pack_tile(1, out);
    tile_regs_release();
    cb_push_back(out, 1+biased);
}
