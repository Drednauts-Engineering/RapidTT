#pragma once
// What the compute kernels of nn/lookup.py share.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "nn_sfpu.hpp"
#include "nn_vectors.hpp"
#include "nn_lookup.hpp"

namespace {
inline float number(uint32_t argument) { return __builtin_bit_cast(float, get_common_arg_val<uint32_t>(argument)); }
inline uint32_t core() { return NN_WIDE*get_absolute_logical_y()+get_absolute_logical_x(); }
}  // namespace

#ifdef TRISC_MATH
namespace {
using namespace sfpu_rows;

// The vector of the rows 4g..4g+3, and k = 0..3: the even and the odd columns on the left, those on the right.
constexpr uint32_t at(uint32_t g, uint32_t k) { return sfpu_rows::at(k/2, g, k%2); }

// Every lane gets the largest number in its row.
sfpi_inline vFloat highest(vFloat x) {
    x = sfpi::max(x, turned<4>(x));
    x = sfpi::max(x, turned<2>(x));
    return sfpi::max(x, turned<1>(x));
}

sfpi_inline vFloat inverse_root(vFloat x) { return ckernel::sfpu::_calculate_sqrt_body_<false, true>(x); }

// Queries, or those for the index: n tiles beside each other are the numbers of a head in each row, and a tile has so many groups of 4
// rows. DST tiles 0..n-1. Tile 0 gets 1/rms of every row, in the first vector of its group.
template <uint32_t groups, uint32_t n> inline void lengths(float eps) {
    vectors::by_rows(0, groups, [eps](uint32_t) {
        vFloat sum = 0.f;
#pragma GCC unroll 8
        for (uint32_t t = 0; t < n; ++t) {
#pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) {
                const vFloat x = load(t, at(0, k));
                sum = x*x+sum;
            }
        }
        store(0, at(0, 0), inverse_root(across(sum)*(1.f/(32*n))+eps));
    });
}

// DST tiles 0..n-1: the tiles first.. of them, 6: lengths(), and 7: the scale of the norm, that of tile t in the rows 4t..4t+3
template <uint32_t groups, uint32_t n> inline void norm(uint32_t first) {
    vectors::by_rows(0, groups, [first](uint32_t moved) {
        const vFloat inverse = load(6, at(0, 0));
#pragma GCC unroll 8
        for (uint32_t t = 0; t < n; ++t)
#pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) store(t, at(0, k), load(t, at(0, k))*load(7, at(first+t, k)-moved)*inverse);
    });
}

// Every lane gets the sum of its column, or what the first row has there. It takes all registers.
sfpi_inline vFloat down(vFloat a) {
    vFloat b = a, c = a, d = a, e = 0.f, f = 0.f, g = 0.f, h = 0.f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    return ((a+b)+c)+d;
}
sfpi_inline vFloat first_row(vFloat a) {
    vFloat b = a, c = a, d = a, e = 0.f, f = 0.f, g = 0.f, h = 0.f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    return a;
}
}  // namespace
#endif
