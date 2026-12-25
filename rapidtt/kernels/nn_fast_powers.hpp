#pragma once
// 2^(factor x) for all numbers of tiles in DST in FP32, on the thread that packs, beside the products of the FPU. Two ways:
//
//   raise       32 clocks for a tile. Off by up to 3 % to either side, 1.8 % in the mean square
//   raise_fine  192 clocks for a tile. Up to .5 % to either side, .25 % in the mean square, and all are 4.3 times too large
//
// After N. N. Schraudolph, A Fast, Compact Approximation of the Exponential Function. The integer next to 256 (y+127) has the exponent of 2^y,
// and in the eight bits below a straight line instead of the mantissa. Shifted by 15 bits it is the number. That is good for y from -126 to 127. What the
// line is off by depends on the mantissa M alone, and is close to a parabola: raise_fine multiplies with (M+u) M+v.
//
// The SFPU has a unit for each of these: load, simple things like shifts, multiply and add, round, store. A macro starts one after the other, with its first
// instruction, so they work on several vectors at a time. The rules are in SFPLOADMACRO.md of tt-isa-documentation: no unit gets two instructions in the same
// clock, and in a clock with both a simple thing and a rounding only one of them may write to a common register. The simulator has no macros
// (DISABLE_SFPLOADMACRO). Some of the macros are from ckernel_sfpu_exp.h of TT-Metal, changed: (c) 2026 Tenstorrent USA, Inc. and (c) 2026 Jason Davies, Apache-2.0 (THIRD_PARTY.md).
#include "api/compute/eltwise_unary/exp.h"          // for the SFPU on this thread

#ifdef TRISC_PACK
namespace fast_powers {
constexpr float u = -2.97f, v = 6.226f;

#ifndef DISABLE_SFPLOADMACRO
// The clocks 6k.. of vector k in raise_fine: 0 the macro (load, then product and sum, round at 3, shift at 6), 7 the mantissa, 8 M+u, 10 (M+u) M+v,
// 15 the product, 17 store. So a period of six clocks has the macro of vector k, three instructions for the one before it, and two for the one before that.
// A store goes on to the next vector: so the load is two vectors ahead.
template <uint32_t k>
inline __attribute__((always_inline)) void period() {
    constexpr uint32_t a = (k+3)%4, b = (k+2)%4;            // the registers of the vectors before
    TTI_SFPLOADMACRO(k%4, 0, ADDR_MOD_7, 4);
    TTI_SFPSETEXP(127, a, p_sfpu::LREG4, 1);
    TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG4, p_sfpu::LREG14, 5+a%2, 0);
    TTI_SFPMUL(b, 5+b%2, p_sfpu::LCONST_0, b, 0);
    TTI_SFPMAD(5+a%2, p_sfpu::LREG4, 11, 5+a%2, 0);
    TTI_SFPSTORE(b, 0, ADDR_MOD_6, 0);
}
#endif

// The SFPU repeats these instructions. What the compiler makes of other functions for it can take their place: then record() again.
template <bool fine>
inline void record() {
#ifndef DISABLE_SFPLOADMACRO
    if constexpr (fine)
        load_replay_buf(0, 24, [] {
            period<2>();
            period<3>();
            period<4>();
            period<5>();
        });
    else
        load_replay_buf(0, 32, [] {
#pragma GCC unroll 8
            for (uint32_t i = 0; i < 8; ++i) {
                TTI_SFPLOADMACRO(0, 0, ADDR_MOD_6, 0);      // ADDR_MOD_6: on to the next vector
                TTI_SFPLOADMACRO(1, 0, ADDR_MOD_6, 0);
                TTI_SFPLOADMACRO(2, 0, ADDR_MOD_6, 0);
                TTI_SFPLOADMACRO(3, 0, ADDR_MOD_6, 0);
            }
        });
#endif
}

// Those of other functions can take their place, too.
template <bool fine>
inline void constants(float factor) {
    sfpi::vConstFloatPrgm0 = 256.f*factor;                  // LREG12
    sfpi::vConstFloatPrgm1 = 32500.818f;                    // LREG13: 256*127, and a little less to have the error on both sides
    if constexpr (fine) {
        sfpi::vConstFloatPrgm2 = u;                         // LREG14
        constexpr uint32_t bits = __builtin_bit_cast(uint32_t, v);
        ckernel::sfpu::_sfpu_load_config32_(11, bits >> 16, bits & 0xffff);     // it is -1 for others: end()
    }
}

// Once, before constants() and record()
template <bool fine>
inline void start() {
    llk_math_sfpu_init_once();
#ifndef DISABLE_SFPLOADMACRO
    // Instructions with these numbers of registers do nothing but become the instructions 5, 6 and 7 of the macros.
    TTI_SFPMAD(p_sfpu::LREG12, 0, p_sfpu::LREG13, 13, 0);
    TTI_SFP_STOCH_RND(0, 0, 0, 0, 14, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT16);
    TTI_SFPSHFT(15, 0, 15, 1);
    // Macro 0. Of every unit: use the loaded number as B, the result goes to a register beside the others, clocks to wait, instruction
    if constexpr (fine) {
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0b1'0'000'101 << 8 | 0b1'0'101'111);     // product and sum, shift
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0b0'0'000'000 << 8 | 0b0'0'010'110);     // no store, round
    } else {
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0b1'0'000'101 << 8 | 0b1'1'011'111);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0b0'1'100'011 << 8 | 0b0'0'010'110);     // store, round
    }
    TTI_SFPCONFIG(0, 4, 0);
    TTI_SFPCONFIG(0xf00, 8, 1);                             // the clocks to wait are those in which the SFPU gets something to do
#endif
}

// Behind raise_fine, for whoever uses the SFPU next
inline void end() { ckernel::sfpu::_sfpu_load_config32_(11, 0xbf80, 0); }

// `tiles` tiles from tile `first` on
inline void raise(uint32_t first, uint32_t tiles) {
    _llk_math_eltwise_sfpu_start_(first);
#ifdef DISABLE_SFPLOADMACRO
    for (uint32_t i = 0; i < 32*tiles; ++i) {
        TTI_SFPLOAD(p_sfpu::LREG0, 0, ADDR_MOD_7, 0);
        TTI_SFPMAD(p_sfpu::LREG12, p_sfpu::LREG0, p_sfpu::LREG13, p_sfpu::LREG0, 0);
        TTI_SFPNOP;
        TTI_SFP_STOCH_RND(0, 0, 0, p_sfpu::LREG0, p_sfpu::LREG0, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT16);
        TTI_SFPSHFT(15, 0, p_sfpu::LREG0, 1);
        TTI_SFPSTORE(p_sfpu::LREG0, 0, ADDR_MOD_6, 0);
    }
#else
    for (uint32_t t = 0; t < tiles; ++t) TTI_REPLAY(0, 32, 0, 0);
#pragma GCC unroll 6
    for (uint32_t i = 0; i < 6; ++i) TTI_SFPNOP;            // until the last one is stored
#endif
    _llk_math_eltwise_sfpu_done_();
}

// `vectors` vectors from tile `first` on, a multiple of 4: 16 are the upper half of a tile
inline void raise_fine(uint32_t first, uint32_t vectors) {
    _llk_math_eltwise_sfpu_start_(first);
#ifdef DISABLE_SFPLOADMACRO
    for (uint32_t i = 0; i < vectors; ++i) {
        TTI_SFPLOAD(p_sfpu::LREG0, 0, ADDR_MOD_7, 0);
        TTI_SFPMAD(p_sfpu::LREG12, p_sfpu::LREG0, p_sfpu::LREG13, p_sfpu::LREG0, 0);
        TTI_SFPNOP;
        TTI_SFP_STOCH_RND(0, 0, 0, p_sfpu::LREG0, p_sfpu::LREG0, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT16);
        TTI_SFPSHFT(15, 0, p_sfpu::LREG0, 1);
        TTI_SFPSETEXP(127, p_sfpu::LREG0, p_sfpu::LREG4, 1);
        TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG4, p_sfpu::LREG14, p_sfpu::LREG5, 0);
        TTI_SFPNOP;
        TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG4, 11, p_sfpu::LREG5, 0);
        TTI_SFPNOP;
        TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
        TTI_SFPNOP;
        TTI_SFPSTORE(p_sfpu::LREG0, 0, ADDR_MOD_6, 0);
    }
#else
    // The first two periods have nothing of vectors before the first one, and the last two no new ones. No store has gone on yet for the first two loads.
    TTI_SFPLOADMACRO(0, 0, ADDR_MOD_7, 0);
#pragma GCC unroll 5
    for (uint32_t i = 0; i < 5; ++i) TTI_SFPNOP;
    TTI_SFPLOADMACRO(1, 0, ADDR_MOD_7, 2);
    TTI_SFPSETEXP(127, p_sfpu::LREG0, p_sfpu::LREG4, 1);
    TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG4, p_sfpu::LREG14, p_sfpu::LREG5, 0);
    TTI_SFPNOP;
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG4, 11, p_sfpu::LREG5, 0);
    TTI_SFPNOP;
    for (uint32_t i = 4; i < vectors; i += 4) TTI_REPLAY(0, 24, 0, 0);
    TTI_REPLAY(0, 12, 0, 0);
    TTI_SFPNOP;
    TTI_SFPSETEXP(127, p_sfpu::LREG3, p_sfpu::LREG4, 1);
    TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG4, p_sfpu::LREG14, p_sfpu::LREG6, 0);
    TTI_SFPMUL(p_sfpu::LREG2, p_sfpu::LREG5, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
    TTI_SFPMAD(p_sfpu::LREG6, p_sfpu::LREG4, 11, p_sfpu::LREG6, 0);
    TTI_SFPSTORE(p_sfpu::LREG2, 0, ADDR_MOD_6, 0);
    TTI_SFPNOP;
    TTI_SFPMUL(p_sfpu::LREG3, p_sfpu::LREG6, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
    TTI_SFPNOP;
    TTI_SFPSTORE(p_sfpu::LREG3, 0, ADDR_MOD_6, 0);
#endif
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace fast_powers
#endif
