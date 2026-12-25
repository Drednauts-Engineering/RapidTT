#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "nn_angles.hpp"
#include "nn_line.hpp"
#include "nn_past.hpp"

// Common argument: the table of the rows.
using namespace angles;

#ifdef TRISC_MATH
namespace {
using namespace line;

// DST tiles 0..3: cos and sin of the near angles, whose first `some` groups of four rows are there, a power of 2. 4..7: of the far one, in the first
// group. From the last group on, so that none is gone before it has been used again.
inline void turn(uint32_t some) {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 1
    for (uint32_t g = groups; g--;)
#pragma GCC unroll 2
        for (uint32_t t = 0; t < 2; ++t)
#pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) {
                const uint32_t from = at(t, g & (some-1), k), to = at(t, g, k), far = at(4+t, 0, k);
                const vFloat c = load(from), s = load(64+from), a = load(far), b = load(64+far);
                store(to, c*a-s*b);
                store(64+to, s*a+c*b);
            }
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace
#endif

void kernel_main() {
    const past::Table table(get_common_arg_val<uint32_t>(0), NN_MOST);
    invalidate_l1_cache();
    const uint32_t me = NN_WIDE*get_absolute_logical_y()+get_absolute_logical_x();
    if (me >= table.runs()) return;
    const uint32_t log = past::places(table.run(me).rows);
    compute_kernel_hw_startup(cb_near, cb_out);
    copy_init(cb_near);                                     // both buffers have the same format
    MATH((_llk_math_eltwise_unary_sfpu_init_once_()));
    cb_wait_front(cb_near, 4);
    cb_wait_front(cb_far, 4);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 4; ++t) copy_tile(cb_near, t, t);
    for (uint32_t t = 0; t < 4; ++t) copy_tile(cb_far, t, 4+t);
    MATH((turn(log ? 1 << (log-2) : 1)));
    tile_regs_commit();
    cb_reserve_back(cb_out, 4);
    tile_regs_wait();
    for (uint32_t t = 0; t < 4; ++t) pack_tile(t, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 4);
}
