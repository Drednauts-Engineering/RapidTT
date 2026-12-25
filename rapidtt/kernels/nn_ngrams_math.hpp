#pragma once
// What the SFPU makes of the sums over all columns of the n-gram rows, for steps and for chunks. The sums of a row are numbers for the four streams s,
// in the lanes 2s and 2s+1 of a vector (put, of_stream): h h and key key in the even and odd columns of the left half of a tile, h key with both
// scales in the even ones of the right half, and value value in the odd ones.
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "nn_ngrams.hpp"
#include "nn_sfpu.hpp"

#ifdef TRISC_MATH
namespace ngrams {
using namespace sfpu_rows;

// DST tile 0: the sums of all columns
inline void inverses(float width, float eps) {
    begin();
    const vFloat w = width, e = eps;
#pragma GCC unroll 8
    for (uint32_t g = 0; g < groups; ++g)
#pragma GCC unroll 2
        for (uint32_t odd = 0; odd < 2; ++odd)
            store(0, at(0, g, odd), ckernel::sfpu::_calculate_sqrt_body_<false, true>(load(0, at(0, g, odd))*w+e));
    end();
}

inline void size(float root_width) {
    begin();
    const vFloat w = root_width;
#pragma GCC unroll 8
    for (uint32_t g = 0; g < groups; ++g) {
        const vFloat x = load(0, at(1, g, 0))*load(0, at(0, g, 0))*load(0, at(0, g, 1))*w;
        store(0, at(1, g, 0), x);
        vFloat y = sfpi::abs(x);
        v_if (y < 1e-6f) { y = 1e-6f; }
        v_endif;
        store(0, at(0, g, 0), y);
    }
    end();
}

inline void roots() {
    begin();
    for (uint32_t g = 0; g < groups; ++g)
        store(0, at(0, g, 0), ckernel::sfpu::_calculate_sqrt_body_<false, false>(load(0, at(0, g, 0))));
    end();
}

inline void gates(float width, float eps) {
    begin();
    for (uint32_t g = 0; g < groups; ++g) {
        vFloat x = load(0, at(0, g, 0));
        v_if (load(0, at(1, g, 0)) < 0.f) { x = -x; }
        v_endif;
        x = ckernel::sfpu::_sfpu_sigmoid_<true>(x);
        store(0, at(0, g, 0), x);
        store(0, at(0, g, 1), x*x*load(0, at(1, g, 1))*width+eps);
    }
    end();
}

// Left half: the gates in the even columns, gate over rms(gate value) in the odd ones.
inline void factors() {
    begin();
    for (uint32_t g = 0; g < groups; ++g) {
        const vFloat x = ckernel::sfpu::_calculate_sqrt_body_<false, true>(load(0, at(0, g, 1)));
        store(0, at(0, g, 1), x*load(0, at(0, g, 0)));
    }
    end();
}

// DST tile 0: the value, 1: the factors, 2: the scale of the norm. Tiles 3..6 get the normed values.
template<uint32_t s>
inline void norm() {
#pragma GCC unroll 8
    for (uint32_t g = 0; g < groups; ++g) {
        const vFloat a = of_stream<s>(load(1, at(0, g, 1)));
#pragma GCC unroll 4
        for (uint32_t c = 0; c < 4; ++c) store(3+s, at(c/2, g, c%2), load(0, at(c/2, g, c%2))*a*load(2, at(c/2, s, c%2)));
    }
}
}  // namespace ngrams
#endif

namespace ngrams {
// DST tile 0: the sums become the gates and the factors. width: 1/hidden, root_width: its root
inline void sums_to_factors(float width, float eps, float root_width) {
    rsqrt_tile_init();
    MATH((inverses(width, eps)));
    MATH((size(root_width)));
    sqrt_tile_init();
    MATH((roots()));
    sigmoid_tile_init();
    MATH((gates(width, eps)));
    rsqrt_tile_init();
    MATH((factors()));
}
}  // namespace ngrams
