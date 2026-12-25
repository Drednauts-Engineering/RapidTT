#include "v41_chunk_compute_fence.hpp"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "v41_expert_fold.hpp"

#ifdef TRISC_MATH
#include <limits>
namespace expert_fold {
using sfpi::vFloat;

sfpi_inline vFloat load(uint32_t i) {
    return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>();
}

// What is the same for a row is decided outside of the loop over its 16 vectors. The order of the additions stays, and so does the sign of -0.0 where there is
// a single term.
template<uint32_t C>
inline void fold_const() {
    constexpr uint32_t vectors = lanes / 32;
    constexpr float error = std::numeric_limits<float>::quiet_NaN();
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t i = 0; i < vectors; ++i) {
        vFloat sum = 0.0f;
        if constexpr (owner) {
#pragma GCC unroll 8
            for (uint32_t k = 0; k < C; ++k) sum += load(k * vectors + i);
            if constexpr (dual) sum += load((slots + 1) * vectors + i);
        } else if constexpr (C == 1u) {
            sum = load(i);
        } else if constexpr (C > 1u) {
#pragma GCC unroll 8
            for (uint32_t k = 1u; k < C; ++k) sum += load(k * vectors + i);
            sum = load(i) + sum;
        }
        v_if (!sfpi::is_finite(sum)) { sum = error; }
        v_endif;
        sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = sum;
    }
    _llk_math_eltwise_sfpu_done_();
}

inline void fold(uint32_t count) {
    constexpr uint32_t vectors = lanes / 32;
    constexpr float error = std::numeric_limits<float>::quiet_NaN();
    switch (count) {
        case 0u: fold_const<0u>(); return;
        case 1u: fold_const<1u>(); return;
        case 2u: fold_const<2u>(); return;
        case 3u: fold_const<3u>(); return;
        case 4u: fold_const<4u>(); return;
        case 5u: fold_const<5u>(); return;
        case 6u: fold_const<6u>(); return;
        case 7u: fold_const<7u>(); return;
        default: break;
    }
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t i = 0; i < vectors; ++i) {
        vFloat sum = 0.0f;
        if (count == missing) {
            sum = error;
        } else {
            for (uint32_t k = owner ? 0 : 1; k < count; ++k) sum += load(k * vectors + i);
            if constexpr (owner) {
                if constexpr (dual) sum += load((slots + 1) * vectors + i);
            } else if (count) {
                const vFloat head = load(i);
                sum = count == 1 ? head : head + sum;
            }
            v_if (!sfpi::is_finite(sum)) { sum = error; }
            v_endif;
        }
        sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = sum;
    }
    _llk_math_eltwise_sfpu_done_();
}
} // namespace expert_fold
#endif

void kernel_main() {
    using namespace expert_fold;
    const uint32_t tasks = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    add_binary_tile_init();
    for (uint32_t t = 0; t < tasks; ++t) {
        cb_wait_front(0, tiles);
        const uint32_t count = read_tile_value(0, tiles - 1, meta_at % 1024);
        // Only unpack tiles actually occupied by live terms (each tile holds 2x 512-lane terms).
        const uint32_t nt = (count == missing || count == 0u) ? 0u : ((count + 1u) >> 1);
        tile_regs_acquire();
        for (uint32_t j = 0; j < nt; ++j) copy_tile(0, j, j);
        cb_pop_front(0, tiles);
        MATH((expert_fold::fold(count)));
        tile_regs_commit();
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
}
