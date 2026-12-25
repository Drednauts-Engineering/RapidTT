#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "v41_draft_fold.hpp"

#ifdef TRISC_MATH
#include <limits>
namespace draft {
using sfpi::vFloat;

sfpi_inline vFloat load(uint32_t i) {
    return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>();
}

sfpi_inline void store(uint32_t i, vFloat x) {
    sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = x;
}

// Blackhole BF16 packing rounds halfway values away from zero. Round once
// on the SFPU, keeping the low half zero so the packer is exact. Never let
// rounding a NaN payload turn a nonfinite feature into a valid activation.
sfpi_inline vFloat rne(vFloat x) {
    using sfpi::vUInt;
    const vUInt bits = sfpi::as<vUInt>(x);
    vUInt rounded = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    v_if (!sfpi::is_finite(x)) { rounded = bits & 0xffff0000u; }
    v_endif;
    return sfpi::as<vFloat>(rounded);
}

inline void fold(bool valid) {
    _llk_math_eltwise_sfpu_start_(0);
    constexpr uint32_t vectors = cols/32;
    for (uint32_t i = 0; i < vectors; ++i) {
        vFloat sum = load(i);
        sum += load(i+vectors);
        sum += load(i+2*vectors);
        sum += load(i+3*vectors);
        if constexpr (mean) sum = rne(sum*0.25f);
        if (!valid) sum = std::numeric_limits<float>::quiet_NaN();
        store(i, sum);
    }
    _llk_math_eltwise_sfpu_done_();
}
} // namespace draft
#endif

void kernel_main() {
    const uint32_t tasks = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    if constexpr (!draft::embed) mul_binary_tile_init();
    for (uint32_t t = 0; t < tasks; ++t) {
        cb_wait_front(0, 1);
        [[maybe_unused]] bool valid = true;
        if constexpr (draft::mode == draft::Mode::Experts)
            valid = read_tile_value(0, 0, draft::terms*draft::cols);
        tile_regs_acquire();
        copy_tile(0, 0, 0);
        cb_pop_front(0, 1);
        if constexpr (!draft::embed) {
            MATH((draft::fold(valid)));
        }
        tile_regs_commit();
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
}
