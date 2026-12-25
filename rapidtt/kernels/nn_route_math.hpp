#pragma once
// What the SFPU computes for a router: scores from logits, and the weights of the chosen experts. Include behind the headers of the compute
// API and that of the kernel's sizes: NN_SIGMOID, NN_BIAS_LOGIT, `rows` of a tile.
#ifdef TRISC_MATH
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_sigmoid.h"
#include "sfpu/ckernel_sfpu_converter.h"
namespace route {
using sfpi::vFloat;
sfpi_inline vFloat load(uint32_t i) { return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>(); }
sfpi_inline void store(uint32_t i, vFloat x) { sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = x; }

// The vector of the rows 4g..4g+3 in the left or right half of a tile, even or odd columns
constexpr uint32_t at(uint32_t right, uint32_t g, uint32_t odd) { return 16*(g/4)+8*right+2*(g % 4)+odd; }

// biased: DST[0] has logits and DST[1] the bias. They get the score to choose by, and the value. Else DST[tile] gets its sigmoid.
template <bool biased>
inline void score(uint32_t tile = 0) {
    _llk_math_eltwise_sfpu_start_(tile);
    for (uint32_t g = 0; g < rows/4; ++g) {
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t i = at(k/2, g, k % 2);
            const vFloat value = ckernel::sfpu::_sfpu_sigmoid_<true>(load(i));
            if constexpr (biased) {
                const vFloat bias = load(32+i);
                store(32+i, value);
                if constexpr (NN_BIAS_LOGIT) store(i, load(i)+bias);
                else store(i, value+bias);
            } else {
                store(i, value);
            }
        }
    }
    _llk_math_eltwise_sfpu_done_();
}

// The numbers of DST[tile], the scores of the experts 32*column.., become integers in the same order: expert_of() in nn_route_chunk.hpp.
#ifdef NN_CHOICE
inline void name(uint32_t tile, uint32_t column) {
    using sfpi::vInt;
    _llk_math_eltwise_sfpu_start_(tile);
    const vInt upper = -int32_t(experts), who = vInt(int32_t(experts-1-32*column))-(sfpi::vConstTileId & 15);   // for column 0, 2.. 14
#pragma GCC unroll 8
    for (uint32_t g = 0; g < rows/4; ++g) {
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t i = at(k/2, g, k % 2);
            const vFloat x = load(i)+0.f;               // there is no -0, which the cast would make the smallest integer
            const vInt key = vInt(__builtin_rvtt_sfpcast(x.get(), sfpi::SFPCAST_MOD1_INT32_TO_SM32));           // it works both ways
            store(i, sfpi::as<vFloat>((key & upper)+who-int32_t(16*(k/2)+k % 2)));
        }
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif

template <bool largest>
sfpi_inline vFloat join(vFloat a, vFloat b) {
    if constexpr (largest) return sfpi::max(a, b);
    else return a+b;
}

// Every lane gets the sum, or the largest value, of its row.
template <bool largest>
sfpi_inline vFloat across(vFloat x) {
    vFloat y = x;
#pragma GCC unroll 4
    for (uint32_t i = 0; i < 4; ++i) y = sfpi::subvec_shflror1(y);
    x = join<largest>(x, y);
    y = sfpi::subvec_shflror1(x);
    y = sfpi::subvec_shflror1(y);
    x = join<largest>(x, y);
    return join<largest>(x, sfpi::subvec_shflror1(x));
}

// The first 16 columns of DST[tile] have the values of the choices of the first `count` rows. They go through a softmax or are divided by
// their sum, and are multiplied with the scale.
template <uint32_t count>
inline void weigh(uint32_t scale, uint32_t tile = 0) {
    _llk_math_eltwise_sfpu_start_(tile);
    for (uint32_t g = 0; g < (count+3)/4; ++g) {
        const uint32_t i = 16*(g/4)+2*(g % 4);           // columns 0, 2.. 14, and behind them the odd ones
        vFloat a = load(i), b = load(i+1);
#if !NN_SIGMOID
        const vFloat top = across<true>(sfpi::max(a, b));
        a = ckernel::sfpu::_sfpu_exp_accurate_<true>(a-top);
        b = ckernel::sfpu::_sfpu_exp_accurate_<true>(b-top);
        store(i, a);
        store(i+1, b);
#endif
        const vFloat each = ckernel::sfpu::sfpu_reciprocal<false>(across<false>(a+b))*ckernel::sfpu::Converter::as_float(scale);
        store(i, load(i)*each);
        store(i+1, load(i+1)*each);
    }
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace route
#endif
