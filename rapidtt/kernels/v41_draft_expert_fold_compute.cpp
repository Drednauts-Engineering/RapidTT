// The results of the experts of the draft model become the sum of a row, 256 columns for a core: (((e0 + e1) + e2) + shared), as v41_draft_fold does it. A route
// that is not valid gives NaN.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#ifdef ARCH_BLACKHOLE
#include "internal/tt-1xx/cache.h"
#endif

#ifdef TRISC_MATH
#include <limits>
namespace draft_exp {
using sfpi::vFloat;

sfpi_inline vFloat load(uint32_t i) {
    return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>();
}

sfpi_inline void store(uint32_t i, vFloat x) {
    sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = x;
}

inline void fold(bool valid) {
    _llk_math_eltwise_sfpu_start_(0);
    constexpr uint32_t vectors = 256u / 32u;
#pragma GCC unroll 8
    for (uint32_t i = 0; i < vectors; ++i) {
        vFloat sum = load(i);
        sum += load(i + vectors);
        sum += load(i + 2u * vectors);
        sum += load(i + 3u * vectors);
        if (!valid) sum = std::numeric_limits<float>::quiet_NaN();
        store(i, sum);
    }
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace draft_exp
#endif

void kernel_main() {
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    cb_wait_front(8, 1);
#ifdef ARCH_BLACKHOLE
    invalidate_l1_cache();
#endif
    [[maybe_unused]] const bool valid = read_tile_value(8, 0, 0) != 0;
    cb_pop_front(8, 1);
    cb_wait_front(0, 1);
    tile_regs_acquire();
    copy_tile(0, 0, 0);
    cb_pop_front(0, 1);
    MATH((draft_exp::fold(valid)));
    tile_regs_commit();
    cb_reserve_back(16, 1);
    tile_regs_wait();
    pack_tile(0, 16);
    tile_regs_release();
    cb_push_back(16, 1);
}
