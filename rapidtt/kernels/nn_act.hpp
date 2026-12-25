#pragma once
// What a product does with its outputs before they are rounded, NN_ACT (nn/dense.py: ACTS). The tiles are in DST. Those with up to 16 rows
// (tall = false) have only their upper two faces. With NN_SPLIT it is the packer's thread that does it, while the FPU works in the other half of DST.
#include "api/compute/compute_kernel_api.h"
#if NN_SPLIT
#define NN_ACT_THREAD(...) PACK(__VA_ARGS__)
#else
#define NN_ACT_THREAD(...) MATH(__VA_ARGS__)
#endif
#if defined(TRISC_MATH) && !NN_SPLIT || defined(TRISC_PACK) && NN_SPLIT
#define NN_ACT_HERE
#include "ckernel_sfpu_silu.h"
#include "ckernel_sfpu_silu_glu.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
#endif

#if NN_ACT == 2
#include "nn_relu2.hpp"
#ifdef NN_ACT_HERE
namespace ckernel::sfpu {
template <int ITERATIONS>
inline void calculate_nn_relu2() {
#pragma GCC unroll 4
    for (int i = 0; i < ITERATIONS; i += 2) {
        sfpi::vFloat x = sfpi::dst_reg[0], y = sfpi::dst_reg[1];
        nn::relu2::both(x, y);
        sfpi::dst_reg[0] = x;
        sfpi::dst_reg[1] = y;
        sfpi::dst_reg += 2;
    }
}
}  // namespace ckernel::sfpu
#endif
#endif

namespace act {
inline void init() {
#if NN_ACT == 1
    NN_ACT_THREAD(SFPU_UNARY_INIT_FN(silu, sfpu::silu_init, (false)));
#elif NN_ACT == 2
    NN_ACT_THREAD(SFPU_UNARY_INIT_FN(silu, sfpu::silu_init, (false)));      // for the settings of any function of one tile
    NN_ACT_THREAD((nn::relu2::init()));
#elif NN_ACT == 3
    NN_ACT_THREAD((SFPU_BINARY_INIT_FN_NO_ARGS(unused, sfpu::silu_glu_init)));
#endif
}

// Tile a becomes the output. The second operand is tile b.
template <bool tall>
inline void tile([[maybe_unused]] uint32_t a, [[maybe_unused]] uint32_t b) {
    [[maybe_unused]] constexpr VectorMode faces = tall ? VectorMode::RC : VectorMode::R;
#if NN_ACT == 1
    NN_ACT_THREAD(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, 8), a, faces));
#elif NN_ACT == 2
    NN_ACT_THREAD(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_nn_relu2, (8), a, faces));
#elif NN_ACT == 3
    NN_ACT_THREAD((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu_glu, (DST_ACCUM_MODE, 8), a, b, a, faces)));
#endif
}
}  // namespace act
