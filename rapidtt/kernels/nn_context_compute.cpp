#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "nn_context.hpp"
#include "nn_rotary.hpp"

// Norm, factors and turn of the keys. The values stay as they are. Common argument: the eps of the norm.
using namespace context;

namespace {
inline void copy_from(uint32_t cb, uint32_t dst) {
    cb_wait_front(cb, 4);
    reconfig_data_format_srca(cb);
    copy_init(cb);
    for (uint32_t t = 0; t < 4; ++t) copy_tile(cb, t, dst+t);
}

inline void pack_to(uint32_t cb) {
    tile_regs_commit();
    cb_reserve_back(cb, 4);
    tile_regs_wait();
    pack_reconfig_data_format(cb);
    for (uint32_t t = 0; t < 4; ++t) pack_tile(t, cb);
    tile_regs_release();
    cb_push_back(cb, 4);
}
}  // namespace

void kernel_main() {
    [[maybe_unused]] const float eps = __builtin_bit_cast(float, get_common_arg_val<uint32_t>(0));
    compute_kernel_hw_startup(cb_key, cb_normed);
    rsqrt_tile_init();
    tile_regs_acquire();
    copy_from(cb_key, 0);
    copy_from(cb_factors, 4);
    MATH((rotary::prepare<true, rotary::By::factors>(line::groups, 1.f, eps)));
    pack_to(cb_normed);
    tile_regs_acquire();
    copy_from(cb_normed, 0);
    copy_from(cb_turn, 4);
    MATH((rotary::prepare<false, rotary::By::angles>(line::groups, 1.f, 0.f)));
    pack_to(cb_out);
    tile_regs_acquire();
    copy_from(cb_value, 0);
    pack_to(cb_out);
}
