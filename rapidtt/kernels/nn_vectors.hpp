#pragma once
// What the SFPU does for the chunks of nn/: functions of compute kernels with an FP32 DST. A vector has 4 rows of 8 columns. The math thread can use them
// or the one that packs, but not both of them at a time.
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#if defined(TRISC_MATH) || defined(TRISC_PACK)
namespace vectors {
using sfpi::vFloat;
using sfpi::vInt;

sfpi_inline vFloat load(uint32_t tile, uint32_t i) { return sfpi::dst_reg[32*tile+i].mode<sfpi::DataLayout::F32>(); }
sfpi_inline void store(uint32_t tile, uint32_t i, vFloat x) { sfpi::dst_reg[32*tile+i].mode<sfpi::DataLayout::F32>() = x; }

// The vector of the rows 4g..4g+3 in the left or right half of a tile, even or odd columns. Its lane l is column 2l or 2l+1 of the half.
constexpr uint32_t at(uint32_t right, uint32_t g, uint32_t odd) { return 16*(g/4)+8*right+2*(g%4)+odd; }
// Of the four vectors of these rows the k-th
constexpr uint32_t at(uint32_t g, uint32_t k) { return at(k/2, g, k%2); }

// Everything between these two sees DST from this tile on. An instruction whose place in DST is known to the compiler takes one clock, others three. So
// what is done again for other tiles or rows has the same numbers, and DST moves instead.
inline void begin_vectors(uint32_t tile = 0) { _llk_math_eltwise_sfpu_start_(tile); }
inline void end_vectors() { _llk_math_eltwise_sfpu_done_(); }

// f() for the rows 4g.., first <= g < first+n: it finds them in the rows 0..3. It gets by how many vectors DST has moved.
template<class F>
inline void by_rows(uint32_t first, uint32_t n, F f) {
    begin_vectors();
    uint32_t moved = 0;
    for (uint32_t g = 0; g < first+n; ++g) {
        if (g >= first) f(moved);
        sfpi::dst_reg += 2;
        moved += 2;
        if (g == 3) {                                           // on to the lower faces
#pragma GCC unroll 4
            for (uint32_t i = 0; i < 4; ++i) sfpi::dst_reg += 2;
            moved += 8;
        }
    }
    end_vectors();
}

// The FPU cuts what it gets: SrcB behind 10 bits of the mantissa, SrcA behind 9. With half of the last bit added that is the nearest number.
constexpr int half_b = 1 << 12, half_a = 1 << 13;
sfpi_inline vFloat nearest(vFloat x, vInt half) { return sfpi::as<vFloat>(sfpi::as<vInt>(x)+half); }

// The constants stand in the code: the functions of TT-NN for square root and sigmoid want different ones in the same registers.
sfpi_inline vFloat exponential(vFloat x) { return ckernel::sfpu::_sfpu_exp_fp32_accurate_<false>(x); }

// e^x for x <= 0, off by 2e-4 of it at most, in a third of the time
sfpi_inline vFloat fading(vFloat x) {
    x = sfpi::max(x*1.442695041f, -126.f);                      // the power of 2 is n+f
    const sfpi::vSMag16 n = sfpi::convert<sfpi::vSMag16>(x, sfpi::RoundMode::Nearest);
    const vFloat f = x-sfpi::convert<vFloat>(n, sfpi::RoundMode::Nearest);
    x = ((f*.055023193359375f+.2421875f)*f+.693359375f)*f+1.f;
    return sfpi::as<vFloat>(sfpi::as<vInt>(x)-(sfpi::as<vInt>(n) << 23));           // n is not above 0: its sign is shifted out
}

// 1/sqrt(x) for x > 0
sfpi_inline vFloat inverse_root(vFloat x) {
    vFloat y = sfpi::as<vFloat>(vInt(0x5f1110a0)-sfpi::as<vInt>(sfpi::as<sfpi::vUInt>(x) >> 1));
    vFloat c = x*y;
    c = c*-y;
    y = y*(2.2825186f+c*(2.2533049f+c));
    c = x*y;
    c = 1.f-c*y;
    return y*(c*.5f)+y;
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

// ---- instructions one by one, where the compiler has not enough registers ----
// The place of vector i in the rows of DST
constexpr uint32_t row(uint32_t i) { return 2*i; }
constexpr uint32_t f32 = sfpi::SFPLOAD_MOD0_FMT_FP32, zero = p_sfpu::LCONST_0, unity = p_sfpu::LCONST_1;

// Such code can use the constants 11 to 14: here one gets a number, given by its bits in FP16. The compiler counts on -1 in the first of them.
template<uint32_t i, uint32_t bits>
inline void set_constant() {
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATA, bits);
    TTI_SFPCONFIG(0, i, 0);
}
inline void restore_constant() {
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0xbf80);
    TTI_SFPCONFIG(0, 11, 0);
}

// Twice the SiLU, or twice the sigmoid, of some DST tiles. (1+e^t)/2 is almost q(t), a polynomial of degree 6. With w = 1-1/q(|x|), which is off
// by 5e-4 at most, they are x+|x|w and 1+w with the sign of x. Two vectors at a time, for a product takes two clocks.
template<bool silu>
inline void activate(uint32_t tiles, uint32_t first = 0) {
    begin_vectors(first);
    set_constant<11, 0xa88b>();                                 // -.035491943359375
    set_constant<12, 0x300d>();                                 // .1265869140625
    set_constant<13, 0xa974>();                                 // -.0426025390625
    set_constant<14, 0x3505>();                                 // .313720703125
    TTI_SFPLOADI(6, sfpi::SFPLOADI_MOD0_FLOATA, 0x37d4);        // .4892578125
    TTI_SFPLOADI(7, sfpi::SFPLOADI_MOD0_FLOATB, 0x4000);        // 2
    // The instructions for the first two vectors stay in the replay buffer, for all others.
    constexpr uint32_t length = silu ? 30 : 32;
    TTI_REPLAY(0, length, 1, 1);
    TTI_SFPLOAD(0, f32, ADDR_MOD_7, row(0));
    TTI_SFPLOAD(1, f32, ADDR_MOD_7, row(1));
    TTI_SFPABS(0, 0, 0, 1);
    TTI_SFPABS(0, 1, 1, 1);
    TTI_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATA, 0x1ea9);        // .006504058837890625
    TTI_SFPMAD(2, 1, 11, 3, 0);
    TTI_SFPMAD(2, 0, 11, 2, 0);
    TTI_SFPMAD(3, 1, 12, 3, 0);
    TTI_SFPMAD(2, 0, 12, 2, 0);
    TTI_SFPMAD(3, 1, 13, 3, 0);
    TTI_SFPMAD(2, 0, 13, 2, 0);
    TTI_SFPMAD(3, 1, 14, 3, 0);
    TTI_SFPMAD(2, 0, 14, 2, 0);
    TTI_SFPMAD(3, 1, 6, 3, 0);
    TTI_SFPMAD(2, 0, 6, 2, 0);
    TTI_SFPMAD(3, 1, unity, 3, 0);
    TTI_SFPMAD(2, 0, unity, 2, 0);
    TTI_SFPARECIP(0, 3, 5, 0);
    TTI_SFPARECIP(0, 2, 4, 0);
    TTI_SFPMAD(3, 5, 7, 3, 1);                                  // 2-q r
    TTI_SFPMAD(2, 4, 7, 2, 1);
    TTI_SFPMAD(3, 5, unity, 5, 1);                              // 1-r (2-q r)
    TTI_SFPMAD(2, 4, unity, 4, 1);
    TTI_SFPLOAD(2, f32, ADDR_MOD_7, row(0));
    TTI_SFPLOAD(3, f32, ADDR_MOD_7, row(1));
    if constexpr (silu) {
        TTI_SFPMAD(0, 4, 2, 2, 0);
        TTI_SFPMAD(1, 5, 3, 3, 0);
    } else {
        TTI_SFPSETSGN(0, 4, 2, 0);
        TTI_SFPSETSGN(0, 5, 3, 0);
        TTI_SFPMAD(unity, 2, unity, 2, 0);
        TTI_SFPMAD(unity, 3, unity, 3, 0);
    }
    TTI_SFPSTORE(2, f32, ADDR_MOD_7, row(0));
    TTI_SFPSTORE(3, f32, ADDR_MOD_7, row(1));
    sfpi::dst_reg += 2;
    for (uint32_t i = 1; i < 16*tiles; ++i) TTI_REPLAY(0, length, 0, 0);        // the vectors of a tile follow those of the one before
    restore_constant();
    end_vectors();
}

// The rows of the first n tiles, twice as long as they should be, get length 1 and then `scale`, given by its bits.
template<uint32_t n, uint32_t scale>
inline void unit_length() {
    by_rows(0, 8, [](uint32_t) {
        vFloat sum = 0.f;
#pragma GCC unroll 4
        for (uint32_t t = 0; t < n; ++t)
#pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) {
                const vFloat x = load(t, at(0, k));
                sum = x*x+sum;
            }
        sum = inverse_root(across(sum)+4e-6f)*__builtin_bit_cast(float, scale);
        const vInt half = half_b;
#pragma GCC unroll 4
        for (uint32_t t = 0; t < n; ++t)
#pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) store(t, at(0, k), nearest(load(t, at(0, k))*sum, half));
    });
}

// ---- a convolution over the rows of tiles ----
// Tile t of the first n becomes sum over i of tap i times the row 3-i above. In tile n the rows 4t..4t+3 are the taps of its columns, the oldest first,
// and in tile n+1 the last four rows before it. All eight registers are in use, so the instructions stand here one by one.
//
// These functions see DST from tile t on.

// The four taps of 8 columns stand in the rows of a vector. Turned, each of them is in all rows of a register, as the constants 12, 13, 14 and 11 are.
inline void set_taps(uint32_t from) {
    TT_SFPLOAD(0, f32, ADDR_MOD_7, from);
    TTI_SFPMOV(0, 0, 1, 0);
    TTI_SFPMOV(0, 0, 2, 0);
    TTI_SFPMOV(0, 0, 3, 0);
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPCONFIG(0, 12, 0);
    TTI_SFPMOV(0, 1, 0, 0);
    TTI_SFPCONFIG(0, 13, 0);
    TTI_SFPMOV(0, 2, 0, 0);
    TTI_SFPCONFIG(0, 14, 0);
    TTI_SFPMOV(0, 3, 0, 0);
    TTI_SFPCONFIG(0, 11, 0);
}

// 16 rows from 4g on in the k-th 8 columns. Four vectors, turned, are the rows 0, 4, 8, 12 of the 16, the rows 1, 5, 9, 13 and so on. So those that begin
// a vector earlier have the rows before them. above: where the vector above the tile is
template<uint32_t g, uint32_t k>
inline void filter(uint32_t above) {
    if constexpr (g) TTI_SFPLOAD(4, f32, ADDR_MOD_7, row(at(g-1, k)));
    else TT_SFPLOAD(4, f32, ADDR_MOD_7, above);
    TTI_SFPLOAD(0, f32, ADDR_MOD_7, row(at(g, k)));
    TTI_SFPLOAD(1, f32, ADDR_MOD_7, row(at(g+1, k)));
    TTI_SFPLOAD(2, f32, ADDR_MOD_7, row(at(g+2, k)));
    TTI_SFPLOAD(3, f32, ADDR_MOD_7, row(at(g+3, k)));
    TTI_SFPMOV(0, 0, 5, 0);
    TTI_SFPMOV(0, 1, 6, 0);
    TTI_SFPMOV(0, 2, 7, 0);
    TTI_SFPTRANSP(0, 0, 0, 0);                                  // 0 to 3: the rows 0.., 1.., 2.., 3..; 5 to 7: -3.., -2.., -1..
    TTI_SFPMUL(3, 11, zero, 3, 0);
    TTI_SFPMAD(2, 14, 3, 3, 0);
    TTI_SFPMUL(2, 11, zero, 2, 0);
    TTI_SFPMAD(1, 13, 3, 3, 0);
    TTI_SFPMAD(1, 14, 2, 2, 0);
    TTI_SFPMUL(1, 11, zero, 1, 0);
    TTI_SFPMAD(0, 12, 3, 3, 0);
    TTI_SFPMAD(0, 13, 2, 2, 0);
    TTI_SFPMAD(0, 14, 1, 1, 0);
    TTI_SFPMUL(0, 11, zero, 0, 0);
    TTI_SFPMAD(7, 12, 2, 2, 0);
    TTI_SFPMAD(7, 13, 1, 1, 0);
    TTI_SFPMAD(7, 14, 0, 0, 0);
    TTI_SFPMAD(6, 12, 1, 1, 0);
    TTI_SFPMAD(6, 13, 0, 0, 0);
    TTI_SFPMAD(5, 12, 0, 0, 0);
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPSTORE(0, f32, ADDR_MOD_7, row(at(g, k)));
    TTI_SFPSTORE(1, f32, ADDR_MOD_7, row(at(g+1, k)));
    TTI_SFPSTORE(2, f32, ADDR_MOD_7, row(at(g+2, k)));
    TTI_SFPSTORE(3, f32, ADDR_MOD_7, row(at(g+3, k)));
}

template<uint32_t k>
inline void filter_columns(uint32_t taps, uint32_t above) {
    set_taps(row(taps+at(0, k)));
    filter<4, k>(0);                                            // the lower half first: it needs what stands above it
    filter<0, k>(row(above+at(0, k)));
}

inline void convolve(uint32_t n) {
    for (uint32_t t = 0; t < n; ++t) {
        begin_vectors(t);
        const uint32_t taps = 32*(n-t)+at(t, 0u), above = taps+32;
        filter_columns<0>(taps, above);
        filter_columns<1>(taps, above);
        filter_columns<2>(taps, above);
        filter_columns<3>(taps, above);
    }
    restore_constant();
    end_vectors();
}
}  // namespace vectors
#endif
