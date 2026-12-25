#pragma once
// What the compute kernels of the residual streams do in DST: nn_streams_compute.cpp in a step, nn_streams_chunk.cpp in a chunk.
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "nn_streams.hpp"

#ifdef TRISC_MATH
namespace streams {
using sfpi::vFloat;
constexpr uint32_t groups = rows/4;

sfpi_inline vFloat load(uint32_t i) { return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>(); }
sfpi_inline void store(uint32_t i, vFloat x) { sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = x; }
// The arguments, the same on all cores: `stay` and `put` of every stream, the shares of every read, 1/width, eps.
inline float argument(uint32_t i) { return __builtin_bit_cast(float, get_common_arg_val<uint32_t>(NN_PREFIX+i)); }
constexpr uint32_t shares = 2*count, ends = shares+3*reads;

// The vector of the rows 4g..4g+3 in the left or right half of a tile, even or odd columns
constexpr uint32_t at(uint32_t right, uint32_t g, uint32_t odd) {
    return big ? 16*(g/4)+8*right+2*(g%4)+odd : 4*right+2*g+odd;
}

// Every lane gets the sum of its row.
sfpi_inline vFloat across(vFloat x) {
    vFloat y = x;
#pragma GCC unroll 4
    for (uint32_t i = 0; i < 4; ++i) y = sfpi::subvec_shflror1(y);
    x += y;
    y = sfpi::subvec_shflror1(x);
    y = sfpi::subvec_shflror1(y);
    x += y;
    return x+sfpi::subvec_shflror1(x);
}

// Every lane gets the sum of its column.
sfpi_inline vFloat down(vFloat a) {
    vFloat b = a, c = a, d = a, e = 0.f, f = 0.f, g = 0.f, h = 0.f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    return ((a+b)+c)+d;
}

// DST tiles 0..2: the streams, 3: the update
sfpi_inline void update(uint32_t s, float stay, float put) {
#if NN_START
#pragma GCC unroll 32
    for (uint32_t i = 0; i < rows; ++i) store(32*s+i, load(96+i));
#else
    const vFloat a = stay, b = put;
#pragma GCC unroll 32
    for (uint32_t i = 0; i < rows; ++i) store(32*s+i, load(32*s+i)*a+load(96+i)*b);
#endif
}

inline void write(uint32_t s, float stay, float put) {
    _llk_math_eltwise_sfpu_start_(0);
    update(s, stay, put);
    _llk_math_eltwise_sfpu_done_();
}

// DST tile 4+read: the mix. 6: the sums of its squares, a row in every row, the second read in the odd columns.
// Both halves of a tall tile stand one behind the other: in tiles 6 and 7, or in the faces 0 and 2 of tile 6 (whole). Of a chunk (whole) every lane has
// a part of the sum, and invert() adds them up.
template<bool whole = false>
inline void read(uint32_t r, float x, float y, float z) {
    _llk_math_eltwise_sfpu_start_(0);
    const vFloat a = x, b = y, c = z;
#pragma GCC unroll 8
    for (uint32_t g = 0; g < groups; ++g) {
        vFloat sum = 0.f;
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t i = at(k/2, g, k%2);
            vFloat m = load(i)*a+load(32+i)*b;
            m = load(64+i)*c+m;
            store(128+32*r+i, m);
            sum = m*m+sum;
        }
        if constexpr (!whole) sum = across(sum);
        store(192+(whole ? 16 : 32)*(g/4)+2*(g%4)+r, sum);
    }
    _llk_math_eltwise_sfpu_done_();
}

// A mix and its scale in adjacent tiles (0 and 1, or 3 and 4). 1/rms from tile 2, four rows each in columns 2, 6, 10 and 14.
inline void normalize(uint32_t r, uint32_t tile) {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 8
    for (uint32_t g = 0; g < groups; ++g) {
        vFloat inverse = load(64+32*(g/4));
        const uint32_t column = 2+4*(big ? g%4 : 2*r+g);
        v_if ((sfpi::vConstTileId & 14) != column) { inverse = 0.f; }
        v_endif;
        inverse = across(inverse);
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t i = at(k/2, g, k%2);
            store(32*tile+i, load(32*tile+i)*load(32*(tile+1)+4*(k/2)+k%2)*inverse);
        }
    }
    _llk_math_eltwise_sfpu_done_();
}

// Of a chunk. DST tile 0: 1/rms of the rows as read<true>() has the sums, 1+c: a mix, 4+c: its scale
inline void norm(uint32_t r, uint32_t c) {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 8
    for (uint32_t g = 0; g < groups; ++g) {
        const vFloat inverse = load(at(0, g, r));
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t i = 32*(1+c)+at(k/2, g, k%2);
            store(i, load(i)*load(32*(4+c)+4*(k/2)+k%2)*inverse);
        }
    }
    _llk_math_eltwise_sfpu_done_();
}

// The first `many` tiles of DST: the sums of the squares of some columns each, as read<true>() has them. The first one gets 1/rms of all.
template<uint32_t many>
inline void invert(uint32_t reads, float width, float eps) {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 8
    for (uint32_t g = 0; g < groups; ++g)
        for (uint32_t r = 0; r < reads; ++r) {
            vFloat sum = load(at(0, g, r));
#pragma GCC unroll 8
            for (uint32_t i = 1; i < many; ++i) sum += load(32*i+at(0, g, r));
            store(at(0, g, r), ckernel::sfpu::_calculate_sqrt_body_<false, true>(across(sum)*width+eps));
        }
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace streams
#endif
