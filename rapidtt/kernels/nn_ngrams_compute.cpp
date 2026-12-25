#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "nn_ngrams_math.hpp"

using namespace ngrams;

#ifdef TRISC_MATH
namespace {
using namespace sfpu_rows;

// DST tile 0: stream s, 1: its key, 2 and 3: the scales of their norms, in the rows 4s..4s+3, 5: the value. Tile 4 gets the sums over the
// columns: h h and key key in the even and odd columns of its left half, h key with both scales in the even ones of its right half, and
// value value in the odd ones.
template<uint32_t s>
inline void sums() {
    begin();
#pragma GCC unroll 8
    for (uint32_t g = 0; g < groups; ++g) {
        vFloat hh = 0.f, kk = 0.f, hk = 0.f;
#pragma GCC unroll 4
        for (uint32_t c = 0; c < 4; ++c) {
            const uint32_t i = at(c/2, g, c%2), w = at(c/2, s, c%2);
            const vFloat h = load(0, i);
            const vFloat k = load(1, i);
            hh = h*h+hh;
            kk = k*k+kk;
            const vFloat x = h*load(3, w);
            hk = k*load(2, w)*x+hk;
        }
        vFloat x = 0.f;
        if (s) x = load(4, at(0, g, 0));
        put<s>(x, across(hh));
        store(4, at(0, g, 0), x);
        x = 0.f;
        if (s) x = load(4, at(0, g, 1));
        put<s>(x, across(kk));
        store(4, at(0, g, 1), x);
        x = 0.f;
        if (s) x = load(4, at(1, g, 0));
        put<s>(x, across(hk));
        store(4, at(1, g, 0), x);
        if (s) continue;
        vFloat vv = 0.f;
#pragma GCC unroll 4
        for (uint32_t c = 0; c < 4; ++c) {
            const vFloat v = load(5, at(c/2, g, c%2));
            vv = v*v+vv;
        }
        store(4, at(1, g, 1), across(vv));
    }
    end();
}

// DST tile 0: stream s, 1: the value, 2: the factors, 3: the taps, i in the rows 4i..4i+3, 4..7: the rows that they are for
template<uint32_t s>
inline void add() {
    begin();
#pragma GCC unroll 8
    for (uint32_t g = 0; g < groups; ++g) {
        const vFloat a = of_stream<s>(load(2, at(0, g, 0)));
#pragma GCC unroll 4
        for (uint32_t c = 0; c < 4; ++c) store(0, at(c/2, g, c%2), load(1, at(c/2, g, c%2))*a+load(0, at(c/2, g, c%2)));
    }
    for (uint32_t i = 0; i < 4*groups; ++i) {
        const uint32_t c = i%4, k = at(c/2, i/4, c%2);
        vFloat x = 0.f;
#pragma GCC unroll 4
        for (uint32_t t = 0; t < taps; ++t) x = load(4+t, k)*load(3, at(c/2, t, c%2))+x;
        store(1, k, x);
        store(1, k, ckernel::sfpu::_sfpu_sigmoid_<true>(x)*load(1, k));
        store(0, k, load(0, k)+load(1, k));
    }
    end();
}
}  // namespace
#endif

#if NN_ROLE == 0
// A line core
void kernel_main() {
    compute_kernel_hw_startup(cb_key, cb_kept);
    cb_wait_front(cb_state, streams), cb_wait_front(cb_key, streams), cb_wait_front(cb_value, 1), cb_wait_front(cb_scales, 3);
    tile_regs_acquire();
    copy_from(cb_scales);
    copy_tile(cb_scales, 0, 2), copy_tile(cb_scales, 1, 3);
    for (uint32_t s = 0; s < streams; ++s) {
        copy_from(cb_key);
        if (!s) copy_tile(cb_value, 0, 5);
        copy_tile(cb_key, s, 1);
        copy_from(cb_state);
        copy_tile(cb_state, s, 0);
        if (s == 0) MATH((sums<0>()));
        else if (s == 1) MATH((sums<1>()));
        else if (s == 2) MATH((sums<2>()));
        else MATH((sums<3>()));
    }
    pack_to(cb_part, 4);

    cb_wait_front(cb_factors, 1);
    pack_reconfig_data_format(cb_normed);
    tile_regs_acquire();
    copy_from(cb_value);
    copy_tile(cb_value, 0, 0);
    copy_from(cb_factors);
    copy_tile(cb_factors, 0, 1);
    copy_from(cb_scales);
    copy_tile(cb_scales, 2, 2);
    MATH((begin(), norm<0>(), norm<1>(), norm<2>(), norm<3>(), end()));
    pack_to(cb_normed, 3, streams);

    pack_reconfig_data_format(cb_kept);
    sigmoid_tile_init();
    cb_wait_front(cb_taps, streams), cb_wait_front(cb_past, streams*(taps-1)), cb_wait_front(cb_normed, streams);
    for (uint32_t s = 0; s < streams; ++s) {
        tile_regs_acquire();
        copy_from(cb_state);
        copy_tile(cb_state, s, 0);
        copy_from(cb_factors);
        copy_tile(cb_factors, 0, 2);
        copy_from(cb_taps);
        copy_tile(cb_taps, s, 3);
        copy_from(cb_value);
        copy_tile(cb_value, 0, 1);
        for (uint32_t t = 0; t < taps-1; ++t) copy_tile(cb_past, s*(taps-1)+t, 4+t);
        copy_tile(cb_normed, s, 3+taps);
        if (s == 0) MATH((add<0>()));
        else if (s == 1) MATH((add<1>()));
        else if (s == 2) MATH((add<2>()));
        else MATH((add<3>()));
        pack_to(cb_kept);
    }
}
#else
// The root
void kernel_main() {
    const float width = __builtin_bit_cast(float, get_common_arg_val<uint32_t>(0)), eps = __builtin_bit_cast(float, get_common_arg_val<uint32_t>(1));
    const float root_width = __builtin_bit_cast(float, get_common_arg_val<uint32_t>(2));
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_parts, cb_one, cb_result);
    matmul_init(cb_parts, cb_one);
    cb_wait_front(cb_one, 1);
    tile_regs_acquire();
    cb_wait_front(cb_parts, parts);
    for (uint32_t c = 0; c < parts; ++c) matmul_tiles(cb_parts, cb_one, c, 0, 0);
    sums_to_factors(width, eps, root_width);
    pack_to(cb_result);
}
#endif
