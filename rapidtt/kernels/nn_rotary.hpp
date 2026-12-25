#pragma once
#include "nn_line.hpp"
// Queries and keys: rows of 128 numbers in four tiles, their RMS norm and their turn by the position. For compute kernels, with the constants of
// line::rsqrt() if there is a norm.
#ifdef NN_SFPU
namespace rotary {
using namespace line;

enum class By { nothing, angles, factors };

// Four rows of 128 numbers, from base() on. by: what is in the tiles 4..7. angles: cos, then sin of every row, by which it turns. factors: of
// every number. norm: `inverse` of every row.
template <bool norm, By by>
sfpi_inline void turn(vFloat inverse) {
#pragma GCC unroll 8
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t t = i/4, k = i%4;
        vFloat x = load(at(t, 0, k)), y = load(at(2+t, 0, k));
        if constexpr (by != By::nothing) {
            const vFloat a = load(at(4+t, 0, k)), b = load(at(6+t, 0, k));
            if constexpr (by == By::factors) {
                x = x*a;
                y = y*b;
            } else {
                vFloat z = y*b;
                y = y*a;
                y = x*b+y;
                x = x*a-z;
            }
        }
        if constexpr (norm) {
            x = x*inverse;
            y = y*inverse;
        }
        store(at(t, 0, k), x);
        store(at(2+t, 0, k), y);
    }
}

// DST tiles 0..3: `groups` times four rows of 128 numbers. norm: each gets the mean square scale^2. Then what turn() says.
template <bool norm, By by>
inline void prepare(uint32_t groups, float scale, float eps) {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 1
    for (uint32_t g = 0; g < groups; ++g) {
        base(at(0, g, 0));
        vFloat inverse = scale;
        if constexpr (norm) {
            vFloat sum = 0.f, more = 0.f;
#pragma GCC unroll 8
            for (uint32_t i = 0; i < 8; ++i) {
                const vFloat x = load(at(i/2, 0, i%2*2)), y = load(at(i/2, 0, i%2*2+1));
                sum = x*x+sum;
                more = y*y+more;
            }
            inverse = rsqrt(sum_row(sum+more)*(1.f/128)+eps)*scale;
        }
        turn<norm, by>(inverse);
    }
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace rotary
#endif
