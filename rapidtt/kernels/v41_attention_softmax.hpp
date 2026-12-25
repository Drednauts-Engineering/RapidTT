#pragma once
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/exp.h"

#ifdef TRISC_MATH
namespace {
using sfpi::vFloat;

// Each 4x16 strip is two 4x8 vectors, even columns then odd columns.
// Only the eight instances of the same head participate in a rotation.
sfpi_inline auto vec(uint32_t i) {
    return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>();
}

template <int steps>
sfpi_inline vFloat rotate(vFloat x) {
#pragma GCC unroll 4
    for (int i = 0; i < steps; ++i) x = sfpi::subvec_shflror1(x);
    return x;
}

sfpi_inline void mask_tail(uint32_t end, int valid, vFloat pad) {
    const sfpi::vInt col = sfpi::vConstTileId & 14;
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) {
        v_if (col + (j/2*16 + j%2) >= valid) { vec(end-4+j) = pad; }
        v_endif;
    }
}

inline void normalize(uint32_t n, uint32_t live) {
    _llk_math_eltwise_sfpu_start_(0);
    const uint32_t end = 2 + live*4;
    if (n%32) mask_tail(end, n%32, -__builtin_inff());

    // The first strip already holds a scaled-domain sink broadcast per head.
    vFloat peak = vec(1);
    v_if (!sfpi::is_finite(peak)) { peak = -__FLT_MAX__; }
    v_endif;
    vec(1) = peak;
    for (uint32_t i = 2; i < end; ++i) {
        vFloat x = vec(i);
        v_if (!sfpi::is_finite(x)) { x = -__builtin_inff(); }
        v_endif;
        x *= 0.04419417382415922f;
        vec(i) = x;
        peak = sfpi::max(peak, x);
    }
    peak = sfpi::max(peak, rotate<4>(peak));
    peak = sfpi::max(peak, rotate<2>(peak));
    peak = sfpi::max(peak, rotate<1>(peak));

    for (uint32_t i = 1; i < end; ++i) {
        const vFloat x = vec(i);
        vec(i) = sfpu::_sfpu_exp_accurate_<true>(x-peak);
    }
    if (n%32) mask_tail(end, n%32, 0.0f);

    // Fold 4,2,1 so the same addition tree reaches every instance. Include
    // the replicated sink once, after reducing the actual attention entries.
    vFloat sum = 0.0f;
    for (uint32_t i = 2; i < end; ++i) sum += vFloat(vec(i));
    sum += rotate<4>(sum);
    sum += rotate<2>(sum);
    sum += rotate<1>(sum);
    const vFloat inv = sfpu::sfpu_reciprocal<false>(sum + vFloat(vec(1)));
    for (uint32_t i = 2; i < end; ++i) vec(i) = vFloat(vec(i))*inv;
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace
#endif

