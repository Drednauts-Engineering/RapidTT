#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "nn_attn_keep.hpp"
#include "nn_rotary.hpp"

// Norm, factors and turn, as in a step (nn_attn_compute.cpp). The values stay as they are. Common arguments: the table of the rows, the eps of the norm.
using namespace keep;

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
    [[maybe_unused]] const float eps = __builtin_bit_cast(float, get_common_arg_val<uint32_t>(1));
    invalidate_l1_cache();
    const Share mine(NN_WIDE*get_absolute_logical_y()+get_absolute_logical_x(), *reinterpret_cast<volatile uint32_t*>(get_common_arg_val<uint32_t>(0)));
    compute_kernel_hw_startup(cb_x, cb_kept);
    rsqrt_tile_init();
    uint32_t last = ~0u;
    for (uint32_t n = mine.first; n < mine.end; ++n) {
        const Piece p(n);
        if (turned && !p.value && p.row != last) {
            if (last != ~0u) cb_pop_front(cb_turn, 4);
            last = p.row;
        }
        tile_regs_acquire();
        copy_from(cb_x, 0);
        if (!p.value) {
            if (NN_BLOCK) {
                copy_from(cb_factors, 4);
                MATH((rotary::prepare<true, rotary::By::factors>(line::groups, 1.f, eps)));
                pack_to(cb_normed);
                tile_regs_acquire();
                copy_from(cb_normed, 0);
                cb_pop_front(cb_normed, 4);
            }
            if (turned) {
                copy_from(cb_turn, 4);
                MATH((rotary::prepare<!NN_BLOCK, rotary::By::angles>(line::groups, 1.f, eps)));
            } else if (!NN_BLOCK) MATH((rotary::prepare<!NN_BLOCK, rotary::By::nothing>(line::groups, 1.f, eps)));
        }
        pack_to(cb_kept);
        cb_pop_front(cb_x, 4);
    }
}
