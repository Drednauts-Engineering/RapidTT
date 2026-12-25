// The attention of a query over its 128 + 512 records (rapidtt/v41/chunk_heads_slab.py), for each part of 16 heads that the card has: the same numbers as
// v41_chunk_heads_pool_compute.cpp in the same order, to the last bit. What is different is who does it, and when:
//  - all parts use the tiles of records that lie here;
//  - the math thread has only the products (FPU). The softmax and the sums (SFPU) are for the pack thread, at the same time in the other half of DEST. They
//    cannot share a half: the hardware lets one of them at a time into it;
//  - what four tiles of records add to an output stays in the registers of the SFPU.
//
// Records come in 5 groups of 4 x 32: the window, then the selected ones. Of each group and part:
//  scores   two sections of DEST with two tiles of records each: Q K^T, then P = exp(s - m), the new maximum m and the sum l of the exponentials, and the
//           ratios a = exp(m_old - m_new)
//  outputs  a section for each of the 16 tiles: O = (((O a0 + P0 V0) a1 + P1 V1) a2 + P2 V2) a3 + P3 V3, at the end times 1/l. The ratios stay in both halves
//
// The queries come as Q_b leaves them, a line of 512 numbers for each head. What v41_chunk_rope_32_compute.cpp does with them is done here before the round begins: four
// sections of four tiles for each part.
#include "v41_chunk_compute_fence.hpp"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"

namespace {
// All tiles but the records have 16 rows, one for each head. first and SECOND are the states behind the two sections of the scores.
constexpr uint32_t QUERY = 2, WINDOW = 3, SINKS = 4, PHASES = 5, RAW = 6, GO = 8, RECORDS = 18, P = 24, SECOND = 25, SUMS = 26, TURN = 27, FIRST = 28;
constexpr uint32_t HEADS = 16, WIDTH = 512;             // of the raw queries of a part. A page of CB6 has 32 numbers of a head
inline uint32_t output(uint32_t column) { return column & 1 ? 20 : 17; }        // one for each data mover

// A half of DEST has 8 places of 32 rows, for such a tile each. Only those at even places can be packed.
constexpr uint32_t STATE = 4;                           // of the scores, in places 0 and 2: m, l, and the two alphas
constexpr uint32_t SUM = 4, ALPHAS = 5, LAST = 7;       // of the outputs, behind the four products: O, two states, the phases
}

#ifdef TRISC_PACK
#include "sfpu/ckernel_sfpu_converter.h"
// A vector of the SFPU is 4 rows of a face x its 8 even or odd columns. A place has 16: strip a of four rows (0, 2, 4, 6) has a and a+1 in the left face, a+8
// and a+9 in the right one. Vector v is at address 2v.
namespace {
using sfpi::vFloat;
using ckernel::sfpu::Converter;
constexpr uint32_t LOAD = sfpi::SFPLOAD_MOD0_FMT_FP32, STORE = sfpi::SFPSTORE_MOD0_FMT_FP32;
sfpi_inline vFloat ld(uint32_t i) { return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>(); }
sfpi_inline void st(uint32_t i, vFloat v) { sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = v; }

template<uint32_t reg> inline void constant(float x) {
    const uint32_t bits = Converter::as_uint(x);
    TT_SFPLOADI(reg, sfpi::SFPLOADI_MOD0_LOWER, bits & 0xffff);
    TT_SFPLOADI(reg, sfpi::SFPLOADI_MOD0_UPPER, bits >> 16);
}
template<uint32_t reg> inline void programmed(float x) {
    constant<p_sfpu::LREG0>(x);
    TTI_SFPCONFIG(0, reg, 0);
}

// exp(x) for x <= 0, as init_exp_fp32_exact(), load_exp_fp32_poly() and exp_fp32_exact_neg_core() of v41_chunk_heads_window_compute.cpp have it. L4..L7 and L11..L14 hold
// the constants. From ckernel_sfpu_exp.h of TT-Metal, changed: (c) 2026 Tenstorrent USA, Inc. and (c) 2026 Jason Davies, Apache-2.0 (THIRD_PARTY.md).
inline void exp_init() {
    ckernel::sfpu::_init_sfpu_config_reg();
    ckernel::math::reset_counters(p_setrwc::SET_ABD_F);
    programmed<p_sfpu::LREG12>(1.4426950216293334961f);
    programmed<p_sfpu::LREG13>(-6.93145752e-1f);
    programmed<p_sfpu::LREG14>(-1.42860677e-6f);
    programmed<p_sfpu::LREG11>(1.37805939e-3f);
    TTI_SFPNOP;
}
inline void exp_exit() {                                // TT-Metal takes L11 for -1
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATB, 0xBF80);
    TTI_SFPNOP;
    TTI_SFPCONFIG(0, p_sfpu::LREG11, 0);
    TTI_SFPNOP;
    TTI_SFPNOP;
}
inline void exp_constants() {
    constant<p_sfpu::LREG4>(8.37312452e-3f);
    constant<p_sfpu::LREG5>(4.16695364e-2f);
    constant<p_sfpu::LREG6>(1.66664720e-1f);
    constant<p_sfpu::LREG7>(4.99999851e-1f);
}
__attribute__((noinline)) void exp_core() {             // L1 -> L0
    TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG12, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
    TTI_SFP_STOCH_RND(sfpi::SFPSTOCHRND_RND_NEAREST, 0, p_sfpu::LREG0, p_sfpu::LREG3, p_sfpu::LREG3, sfpi::SFPSTOCHRND_MOD1_FP32_TO_SMAG16);
    TTI_SFPCAST(p_sfpu::LREG3, p_sfpu::LREG2, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG13, p_sfpu::LREG1, p_sfpu::LREG1, 0);
    TTI_SFPCAST(p_sfpu::LREG3, p_sfpu::LREG3, sfpi::SFPCAST_MOD1_INT32_TO_SM32);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG1, p_sfpu::LREG1, 0);
    TTI_SFPMAD(p_sfpu::LREG11, p_sfpu::LREG1, p_sfpu::LREG4, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG5, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG1, 0);
    TTI_SFPEXEXP(0, p_sfpu::LREG1, p_sfpu::LREG2, sfpi::SFPEXEXP_MOD1_NODEBIAS);
    TTI_SFPIADD(0, p_sfpu::LREG3, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
    TTI_SFPMOV(0, p_sfpu::LREG2, p_sfpu::LREG0, 0);
    TTI_SFPSETEXP(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
    TTI_SFPIADD(0xFFF, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_LT0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
    TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);
}
template<uint32_t v, uint32_t step, uint32_t n> __attribute__((always_inline)) inline void exp_all() {
    TTI_SFPLOAD(p_sfpu::LREG1, LOAD, ADDR_MOD_7, 2*v);
    exp_core();
    TTI_SFPSTORE(p_sfpu::LREG0, STORE, ADDR_MOD_7, 2*v);
    if constexpr (n > 1) exp_all<v+step, step, n-1>();
}

// The maximum m of a strip is in vector a of the state, the sum l in a+1. The scores of the strip, from vector T on, become x - m_new, and R+a is
// m_old - m_new.
constexpr uint32_t M = 16*STATE, L = M+1;
template<uint32_t T, uint32_t R, uint32_t a> __attribute__((always_inline)) inline void maximum() {
    TTI_SFPLOAD(p_sfpu::LREG0, LOAD, ADDR_MOD_7, 2*(T+a));
    TTI_SFPLOAD(p_sfpu::LREG1, LOAD, ADDR_MOD_7, 2*(T+a+1));
    TTI_SFPLOAD(p_sfpu::LREG2, LOAD, ADDR_MOD_7, 2*(T+a+8));
    TTI_SFPLOAD(p_sfpu::LREG3, LOAD, ADDR_MOD_7, 2*(T+a+9));
    TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG7, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
    TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
    TTI_SFPMUL(p_sfpu::LREG2, p_sfpu::LREG7, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
    TTI_SFPMUL(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
    TTI_SFPLOAD(p_sfpu::LREG4, LOAD, ADDR_MOD_7, 2*(M+a));
    TTI_SFPMOV(0, p_sfpu::LREG4, p_sfpu::LREG5, 0);
    TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG6, 0);
    TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG6, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
    TTI_SFPMOV(0, p_sfpu::LREG1, p_sfpu::LREG6, 0);
    TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG6, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
    TTI_SFPMOV(0, p_sfpu::LREG2, p_sfpu::LREG6, 0);
    TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG6, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
    TTI_SFPMOV(0, p_sfpu::LREG3, p_sfpu::LREG6, 0);
    TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG6, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
    // Across the 8 columns of the vector: it and itself 4, 2 and 1 further.
    TTI_SFPSHFT2(0, p_sfpu::LREG5, p_sfpu::LREG6, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG6, p_sfpu::LREG6, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG6, p_sfpu::LREG6, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG6, p_sfpu::LREG6, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG6, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
    TTI_SFPSHFT2(0, p_sfpu::LREG5, p_sfpu::LREG6, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG6, p_sfpu::LREG6, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG6, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
    TTI_SFPSHFT2(0, p_sfpu::LREG5, p_sfpu::LREG6, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG6, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
    TTI_SFPSTORE(p_sfpu::LREG5, STORE, ADDR_MOD_7, 2*(M+a));
    TTI_SFPMOV(0, p_sfpu::LREG5, p_sfpu::LREG6, sfpi::SFPMOV_MOD1_COMPSIGN);
    TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG4, 0);
    TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG0, 0);
    TTI_SFPADD(p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG1, 0);
    TTI_SFPADD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG2, 0);
    TTI_SFPADD(p_sfpu::LREG3, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG3, 0);
    TTI_SFPSTORE(p_sfpu::LREG4, STORE, ADDR_MOD_7, 2*(R+a));
    TTI_SFPSTORE(p_sfpu::LREG0, STORE, ADDR_MOD_7, 2*(T+a));
    TTI_SFPSTORE(p_sfpu::LREG1, STORE, ADDR_MOD_7, 2*(T+a+1));
    TTI_SFPSTORE(p_sfpu::LREG2, STORE, ADDR_MOD_7, 2*(T+a+8));
    TTI_SFPSTORE(p_sfpu::LREG3, STORE, ADDR_MOD_7, 2*(T+a+9));
}

template<uint32_t reg, uint32_t v> __attribute__((always_inline)) inline void four_strips() {       // L(reg) .. L(reg+3)
    TTI_SFPLOAD(reg, LOAD, ADDR_MOD_7, 2*v);
    TTI_SFPLOAD(reg+1, LOAD, ADDR_MOD_7, 2*(v+2));
    TTI_SFPLOAD(reg+2, LOAD, ADDR_MOD_7, 2*(v+4));
    TTI_SFPLOAD(reg+3, LOAD, ADDR_MOD_7, 2*(v+6));
}
__attribute__((always_inline)) inline void add_four() {                                             // L0..L3 += L4..L7
    TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG4, p_sfpu::LREG0, 0);
    TTI_SFPADD(p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG5, p_sfpu::LREG1, 0);
    TTI_SFPADD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG2, 0);
    TTI_SFPADD(p_sfpu::LREG3, p_sfpu::LCONST_1, p_sfpu::LREG7, p_sfpu::LREG3, 0);
}
template<uint32_t n> __attribute__((always_inline)) inline void turn_four() {                       // L4..L7 = L0..L3, n columns further
    TTI_SFPSHFT2(0, p_sfpu::LREG0, p_sfpu::LREG4, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG1, p_sfpu::LREG5, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG2, p_sfpu::LREG6, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG3, p_sfpu::LREG7, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
#pragma GCC unroll 4
    for (uint32_t k = 1; k < n; ++k) {
        TTI_SFPSHFT2(0, p_sfpu::LREG4, p_sfpu::LREG4, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
        TTI_SFPSHFT2(0, p_sfpu::LREG5, p_sfpu::LREG5, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
        TTI_SFPSHFT2(0, p_sfpu::LREG6, p_sfpu::LREG6, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
        TTI_SFPSHFT2(0, p_sfpu::LREG7, p_sfpu::LREG7, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    }
}
// l = l alpha + the sum of the row. In front of the first records l is 1: the sink.
template<uint32_t T, uint32_t R> __attribute__((always_inline)) inline void row_sums(bool first) {
    four_strips<p_sfpu::LREG0, T>();
    four_strips<p_sfpu::LREG4, T+1>(); add_four();
    four_strips<p_sfpu::LREG4, T+8>(); add_four();
    four_strips<p_sfpu::LREG4, T+9>(); add_four();
    turn_four<4>(); add_four();
    turn_four<2>(); add_four();
    turn_four<1>(); add_four();
    if (first) {
        four_strips<p_sfpu::LREG4, R>();
        TTI_SFPMAD(p_sfpu::LCONST_1, p_sfpu::LREG4, p_sfpu::LREG0, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LCONST_1, p_sfpu::LREG5, p_sfpu::LREG1, p_sfpu::LREG1, 0);
        TTI_SFPMAD(p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG2, p_sfpu::LREG2, 0);
        TTI_SFPMAD(p_sfpu::LCONST_1, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG3, 0);
    } else {
        TTI_SFPLOAD(p_sfpu::LREG4, LOAD, ADDR_MOD_7, 2*L);
        TTI_SFPLOAD(p_sfpu::LREG5, LOAD, ADDR_MOD_7, 2*(L+2));
        TTI_SFPLOAD(p_sfpu::LREG6, LOAD, ADDR_MOD_7, 2*R);
        TTI_SFPLOAD(p_sfpu::LREG7, LOAD, ADDR_MOD_7, 2*(R+2));
        TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LREG6, p_sfpu::LREG0, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG7, p_sfpu::LREG1, p_sfpu::LREG1, 0);
        TTI_SFPLOAD(p_sfpu::LREG4, LOAD, ADDR_MOD_7, 2*(L+4));
        TTI_SFPLOAD(p_sfpu::LREG5, LOAD, ADDR_MOD_7, 2*(L+6));
        TTI_SFPLOAD(p_sfpu::LREG6, LOAD, ADDR_MOD_7, 2*(R+4));
        TTI_SFPLOAD(p_sfpu::LREG7, LOAD, ADDR_MOD_7, 2*(R+6));
        TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LREG6, p_sfpu::LREG2, p_sfpu::LREG2, 0);
        TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG3, 0);
    }
    TTI_SFPSTORE(p_sfpu::LREG0, STORE, ADDR_MOD_7, 2*L);
    TTI_SFPSTORE(p_sfpu::LREG1, STORE, ADDR_MOD_7, 2*(L+2));
    TTI_SFPSTORE(p_sfpu::LREG2, STORE, ADDR_MOD_7, 2*(L+4));
    TTI_SFPSTORE(p_sfpu::LREG3, STORE, ADDR_MOD_7, 2*(L+6));
}

template<uint32_t T, uint32_t R> __attribute__((noinline)) void softmax(bool first) {
    constant<p_sfpu::LREG7>(0.04419417382415922f);      // 512 ** -.5
    maximum<T, R, 0>(); maximum<T, R, 2>(); maximum<T, R, 4>(); maximum<T, R, 6>();
    exp_constants();
    exp_all<T, 1, 16>();
    exp_all<R, 2, 4>();
    row_sums<T, R>(first);
}
// The alphas of the two tiles go to the right half of the state. behind the last one 1/l takes the place of m.
inline void scores(bool first, bool last) {
    _llk_math_eltwise_sfpu_start_(0);
    softmax<0, M+8>(first);
    softmax<32, M+9>(false);
    _llk_math_eltwise_sfpu_done_();
    if (last) {
        _llk_math_eltwise_unary_sfpu_init_<SfpuType::reciprocal>();
        sfpu::sfpu_reciprocal_init<false>();
        _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 1
        for (uint32_t a = 0; a < 8; a += 2) st(M+a, sfpu::sfpu_reciprocal<false>(ld(L+a)));
        _llk_math_eltwise_sfpu_done_();
        exp_init();
    }
    TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
}

// Two vectors of an output. L0..L3 are the alphas, L4 and L5 the sums.
template<uint32_t j, uint32_t v> __attribute__((always_inline)) inline void add_products() {
    TTI_SFPLOAD(p_sfpu::LREG6, LOAD, ADDR_MOD_7, 2*(16*j+v));
    TTI_SFPLOAD(p_sfpu::LREG7, LOAD, ADDR_MOD_7, 2*(16*j+v+1));
    TTI_SFPMAD(p_sfpu::LREG4, j, p_sfpu::LREG6, p_sfpu::LREG4, 0);
    TTI_SFPMAD(p_sfpu::LREG5, j, p_sfpu::LREG7, p_sfpu::LREG5, 0);
    if constexpr (j < 3) add_products<j+1, v>();
}
template<bool first, bool last, uint32_t a, uint32_t v> __attribute__((always_inline)) inline void two_vectors() {
    constexpr uint32_t from = first ? 0 : 16*SUM;
    TTI_SFPLOAD(p_sfpu::LREG4, LOAD, ADDR_MOD_7, 2*(from+v));
    TTI_SFPLOAD(p_sfpu::LREG5, LOAD, ADDR_MOD_7, 2*(from+v+1));
    add_products<first ? 1 : 0, v>();
    if constexpr (last) {
        TTI_SFPLOAD(p_sfpu::LREG6, LOAD, ADDR_MOD_7, 2*(16*(ALPHAS+1)+a));
        TTI_SFPMUL(p_sfpu::LREG4, p_sfpu::LREG6, p_sfpu::LCONST_0, p_sfpu::LREG4, 0);
        TTI_SFPMUL(p_sfpu::LREG5, p_sfpu::LREG6, p_sfpu::LCONST_0, p_sfpu::LREG5, 0);
    }
    TTI_SFPSTORE(p_sfpu::LREG4, STORE, ADDR_MOD_7, 2*v);
    TTI_SFPSTORE(p_sfpu::LREG5, STORE, ADDR_MOD_7, 2*(v+1));
}
template<bool first, bool last, uint32_t a> __attribute__((always_inline)) inline void sum_strip() {
    TTI_SFPLOAD(p_sfpu::LREG0, LOAD, ADDR_MOD_7, 2*(16*ALPHAS+a+8));
    TTI_SFPLOAD(p_sfpu::LREG1, LOAD, ADDR_MOD_7, 2*(16*ALPHAS+a+9));
    TTI_SFPLOAD(p_sfpu::LREG2, LOAD, ADDR_MOD_7, 2*(16*(ALPHAS+1)+a+8));
    TTI_SFPLOAD(p_sfpu::LREG3, LOAD, ADDR_MOD_7, 2*(16*(ALPHAS+1)+a+9));
    two_vectors<first, last, a, a>();
    two_vectors<first, last, a, a+8>();
}
template<bool first, bool last> __attribute__((noinline)) void sum_tile() {
    sum_strip<first, last, 0>(); sum_strip<first, last, 2>(); sum_strip<first, last, 4>(); sum_strip<first, last, 6>();
}
inline void sums(bool first, bool last, bool turned) {
    _llk_math_eltwise_sfpu_start_(0);
    if (first) sum_tile<true, false>();
    else if (!last) sum_tile<false, false>();
    else sum_tile<false, true>();
    if (turned) {                                       // the 64 rotated numbers go back
        for (uint32_t j = 0; j < 16; j += 2) {
            const vFloat a0 = ld(j), b0 = ld(j+1), c0 = ld(16*LAST+j), sn0 = -ld(16*LAST+1+j);
            st(j, a0*c0 - b0*sn0);
            st(j+1, a0*sn0 + b0*c0);
        }
    }
    _llk_math_eltwise_sfpu_done_();
    TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
}

// Four tiles of raw queries, at places 0, 2, 4, 6: times the ratio of their row, and the last two of a head turned by the phases. The unpacker of Blackhole
// leaves the left and the right half of each line behind each other, so a strip has two heads. TURN is in this order, too: strips 0 and 1 have the phases of
// the last two tiles, strip 2 the ratio.
inline void turn(bool last) {
    _llk_math_eltwise_sfpu_start_(0);
    const vFloat ratio = ld(16*LAST+4);
#pragma GCC unroll 1
    for (uint32_t tile = 0; tile < (last ? 2u : 4u); ++tile)
#pragma GCC unroll 16
        for (uint32_t v = 0; v < 16; ++v) st(32*tile+v, ld(32*tile+v)*ratio);
#pragma GCC unroll 1
    for (uint32_t tile = 2; last && tile < 4; ++tile) {
        const vFloat c = ld(16*LAST+2*(tile-2)), s = ld(16*LAST+2*(tile-2)+1);
#pragma GCC unroll 8
        for (uint32_t v = 0; v < 16; v += 2) {
            const vFloat a = ld(32*tile+v)*ratio, b = ld(32*tile+v+1)*ratio;
            st(32*tile+v, a*c - b*s);
            st(32*tile+v+1, a*s + b*c);
        }
    }
    _llk_math_eltwise_sfpu_done_();
    TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
}
// pack_tile() for them: the left halves of the lines, then the right ones, as PackMode::Tilize takes them. Its MOP needs the replay buffer, which the compiler
// takes for the SFPU.
inline void pack_lines(uint32_t tile, uint32_t cb) {
    using namespace ckernel;
    const uint32_t address = get_output_tile_address<false, PackMode::Default>(get_output_id(cb), 0);
    set_dst_write_addr<false>(tile);
    packer::program_packer_destination(address);
#define HEADS_LINES(MODE, SIDE, MORE, LAST) \
    TTI_PACR(p_pacr::CFG_CTXT_0, p_pacr::NO_ROW_PAD_ZERO, p_pacr::DST_ACCESS_NORMAL_MODE, MODE, p_pacr::ADDR_CNT_CTXT_0, p_pacr::P_ZERO_OUTPUT_DISABLED, \
             p_pacr::SIDE, 0, MORE, p_pacr::NO_CTXT_CTRL, 0, LAST)
#pragma GCC unroll 7
    for (uint32_t n = 0; n < 7; ++n) HEADS_LINES(ADDR_MOD_0, _0th_AND_2nd_INTF_ACTIVE, 1, 0);
    HEADS_LINES(ADDR_MOD_1, _0th_AND_2nd_INTF_ACTIVE, 1, 0);
#pragma GCC unroll 7
    for (uint32_t n = 0; n < 7; ++n) HEADS_LINES(ADDR_MOD_0, _1st_AND_3rd_INTF_ACTIVE, 1, 0);
    HEADS_LINES(ADDR_MOD_1, _1st_AND_3rd_INTF_ACTIVE, 0, 1);
#undef HEADS_LINES
    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0101);
}
}
#endif

#ifdef TRISC_PACK
namespace {
// tile_regs_release(), but only the products go. What else is in this half stays.
inline void release() {
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::PACK);
#pragma GCC unroll 8
    for (uint32_t face = 0; face < 8; ++face) TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_1, face);
    ckernel::t6_semaphore_get(ckernel::semaphore::MATH_PACK);
    ckernel::packer::flip_packer_dest_offset_id();
    ckernel::packer::select_packer_dest_registers<DstSync::SyncHalf>();
}
}
#endif

#ifdef TRISC_UNPACK
namespace {
uint32_t half = 0;                                      // of DEST, that the products go to
constexpr uint32_t BOTH = THCON_SEC0_REG2_Unpack_if_sel_cntx0_MASK | THCON_SEC0_REG2_Unpack_if_sel_cntx1_MASK;      // contexts write to DEST

// Where a tile goes in DEST is up to the counters of the second channel: Z counts places, W halves. What goes to SrcA has them at 0.
inline void steps() {
    ckernel::cfg_reg_rmw_tensix<UNP0_ADDR_CTRL_ZW_REG_1_Zstride_ADDR32, 0, 0xffffffff>(32u*16*4 | 512u*16*4 << 16);
}

// Tiles out of lines of 512 numbers instead of tiles, as _llk_unpack_tilize_init_() has it: 32 numbers of each of 16 lines with one instruction.
inline void lines(bool on) {
    using namespace ckernel;
    constexpr uint32_t whole = 2*FACE_R_DIM*FACE_C_DIM, face = FACE_R_DIM*FACE_C_DIM;
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Tileize_mode_RMW>(on);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Out_data_format_ADDR32, 16, 0xffff0000>(on ? 4*WIDTH/16 : 0);         // from line to line, 16 bytes each
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Tile_x_dim_cntx0_ADDR32, 0, 0xffffffff>(on ? whole | whole << 16 : face | face << 16);
    cfg_reg_rmw_tensix<THCON_SEC0_REG0_TileDescriptor_ADDR32, 16, 0xffff0000>(on ? whole : 0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG0_TileDescriptor_ADDR32+1, 16, 0xffff0000>(on ? 1 : 4);
}

// An unpacker takes its settings along with every instruction. So they change in the stream of instructions, and nobody has to wait until it is idle to write
// them. But it must be idle between tiles for SrcA and tiles for DEST.
template<bool raw = false> inline void open(uint32_t id, bool turned) {
    using namespace ckernel;
    TTI_STALLWAIT(p_stall::STALL_UNPACK | p_stall::STALL_SYNC | p_stall::STALL_CFG, p_stall::UNPACK0);
    if constexpr (raw) lines(true);
    cfg_reg_rmw_tensix<THCON_SEC0_REG0_TileDescriptor_ADDR32, 0, 0x0f>(unpack_src_format[id]);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Out_data_format_RMW>(unpack_dst_format[id]);
    if (turned) cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx0_ADDR32, 0, BOTH>(BOTH);
    TTI_SETC16(SRCA_SET_Base_ADDR32, 0x0);
    TTI_SETADCXX(p_setadc::UNP_A, 2*FACE_R_DIM*FACE_C_DIM-1, 0x0);
    TTI_SEMWAIT(p_stall::STALL_UNPACK | p_stall::STALL_SYNC, semaphore::t6_sem(semaphore::MATH_DONE), p_stall::STALL_ON_ZERO);
    TTI_SEMGET(semaphore::t6_sem(semaphore::MATH_DONE));
}
inline void load(uint32_t cb, uint32_t tile, uint32_t place) {
    using namespace ckernel;
    using namespace ckernel::unpacker;
    const auto& from = get_local_cb_interface(get_operand_id(cb));
    wait_for_next_context(2);
    get_cfg_pointer()[unp_cfg_context ? THCON_SEC0_REG3_Base_cntx1_address_ADDR32 : THCON_SEC0_REG3_Base_address_ADDR32] =
        from.fifo_rd_ptr-1+from.fifo_page_size*tile;
    semaphore_post(semaphore::UNPACK_SYNC);
    TT_SETADCZW(p_setadc::UNP_A, half, place, 0, 0, 0b1111);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    TTI_UNPACR(SrcA, 0, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}
template<bool raw = false> inline void close(uint32_t id, bool turned) {
    using namespace ckernel;
    TTI_STALLWAIT(p_stall::STALL_UNPACK | p_stall::STALL_SYNC | p_stall::STALL_CFG, p_stall::UNPACK0);
    if constexpr (raw) lines(false);
    TTI_SEMPOST(semaphore::t6_sem(semaphore::UNPACK_TO_DEST));
    TTI_SETC16(SRCA_SET_Base_ADDR32, 0x4);
    cfg_reg_rmw_tensix<THCON_SEC0_REG0_TileDescriptor_ADDR32, 0, 0x0f>(unpack_src_format[id]);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Out_data_format_RMW>(unpack_dst_format[id]);
    if (turned) cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(1);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx0_ADDR32, 0, BOTH>(0);
    TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b1111);
    TTI_SETADCXX(p_setadc::UNP_A, 4*FACE_R_DIM*FACE_C_DIM-1, 0x0);
}
}
#endif

namespace {
struct Tile { uint32_t cb, tile, place; };

// FP32 tiles of 16 rows, straight into places of DEST behind the products of this section. kv: the records of the products. turned: they are transposed.
// raw: the tiles are pages of CB6.
template<uint32_t N, bool raw = false> inline void load(uint32_t kv, bool turned, const Tile (&tiles)[N]) {
    UNPACK((open<raw>(get_operand_id(tiles[0].cb), turned)));
#pragma GCC unroll 4
    for (const auto& t : tiles) { UNPACK((load(t.cb, t.tile, t.place))); }
    UNPACK((close<raw>(get_operand_id(kv), turned)));
    MATH(({
        using namespace ckernel;
        TTI_STALLWAIT(p_stall::STALL_SYNC, p_stall::MATH);
        TTI_SEMPOST(semaphore::t6_sem(semaphore::MATH_DONE));
        TTI_SEMWAIT(p_stall::STALL_MATH | p_stall::STALL_SYNC, semaphore::t6_sem(semaphore::UNPACK_TO_DEST), p_stall::STALL_ON_ZERO);
        TTI_SEMGET(semaphore::t6_sem(semaphore::UNPACK_TO_DEST));
        TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, get_dest_buffer_base());
        // The rows count as written. The hardware forgets that if the other thread clears something in the same cycle.
        for (const auto& t : tiles)
            for (uint32_t f = 0; f < 2; ++f) TT_ZEROACC(p_zeroacc::CLR_16, 1, 1, ADDR_MOD_7, 2*t.place+f);
    }));
}

// P (1 tile) by a tile of 32 records, into a place of DEST: matmul_tiles(), which knows only the even ones.
ALWI void product(uint32_t kv, uint32_t p, uint32_t v, uint32_t place) {
    UNPACK((llk_unpack_AB_matmul(P, kv, p, v)));
    MATH(({
        TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, get_dest_buffer_base()+32*place);
        ckernel::ckernel_template::run();
        TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
    }));
}
ALWI void commit() {
    tile_regs_commit();
    UNPACK((half ^= 1));
}

// The queries of a round. kv: the records that the unpacker is set up for.
inline void turn_queries(uint32_t kv) {
    UNPACK((steps()));
    cb_wait_front(TURN, 1);
    for (uint32_t part = 0; part < HEADS_PARTS; ++part) {
        cb_wait_front(RAW, HEADS*WIDTH/32);
        for (uint32_t tile = 0; tile < 16; tile += 4) {
            tile_regs_acquire();
            if (tile < 8) load<1>(kv, false, {{TURN, 0, LAST}});                    // once in each half, where it stays
            load<4, true>(kv, false, {{RAW, tile, 0}, {RAW, tile+1, 2}, {RAW, tile+2, 4}, {RAW, tile+3, 6}});
            commit();
            cb_reserve_back(QUERY, 4);
            tile_regs_wait();
            PACK((turn(tile == 12)));
            for (uint32_t k = 0; k < 4; ++k) { PACK((pack_lines(k, QUERY))); }
            PACK((release()));
            cb_push_back(QUERY, 4);
        }
        cb_pop_front(RAW, HEADS*WIDTH/32);
    }
    cb_pop_front(TURN, 1);
}
}

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(QUERY, WINDOW, SUMS);
    cb_wait_front(GO, 1);
    const uint32_t go = read_tile_value(GO, 0, 0);
    cb_pop_front(GO, 1);
    if (!go) return;
    cb_wait_front(SINKS, HEADS_PARTS);
    PACK((exp_init()));
    uint32_t before = WINDOW;
    for (uint32_t round = 0; round < HEADS_ROUNDS; ++round) {
        turn_queries(before);
        for (uint32_t group = 0; group < 5; ++group) {
            const bool first = group == 0, last = group == 4;
            const uint32_t kv = first ? WINDOW : RECORDS;
            // Half of the window stays for the next round where it is, and comes first there.
            const uint32_t swap = first && (round & 1) ? 32 : 0, at[4] = {swap, swap+16, 32-swap, 48-swap};
            if (kv != before) { reconfig_data_format_srca(before, kv); before = kv; }
            UNPACK((steps()));
            // Two tiles of records in a row, 16 tiles from each other, with the same tile of the queries.
            UNPACK((llk_unpack_AB_matmul_init(QUERY, kv, 1, 2, 1, 1)));
            UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(kv, 16)));
            MATH((llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE>(QUERY, kv, 1, 2, 1)));
            for (uint32_t part = 0; part < HEADS_PARTS; ++part) {
                const uint32_t q = last ? 0 : 16*part;                                          // from the first one that is left
                cb_wait_front(QUERY, last ? 16 : 16*part+16);
                for (uint32_t pair = 0; pair < 2; ++pair) {
                    tile_regs_acquire();
                    cb_wait_front(kv, 32*(pair+1));
                    for (uint32_t k = 0; k < 16; ++k) {
                        UNPACK((llk_unpack_AB_matmul(QUERY, kv, q+k, at[2*pair]+k, 2, 1, 1)));
                        MATH((llk_math_matmul<MATH_FIDELITY, MM_THROTTLE>(0, 2, 1)));
                    }
                    if (pair) {
                        cb_wait_front(FIRST, part+1);
                        load<1>(kv, true, {{FIRST, part, STATE}});
                    } else if (first) {
                        load<1>(kv, true, {{SINKS, part, STATE}});
                    } else {
                        cb_wait_front(SECOND, 1);
                        load<1>(kv, true, {{SECOND, 0, STATE}});
                        cb_pop_front(SECOND, 1);
                    }
                    commit();
                    const uint32_t state = pair ? SECOND : FIRST;
                    cb_reserve_back(P, 2); cb_reserve_back(state, 1);
                    tile_regs_wait();
                    PACK((scores(first && !pair, last && pair)));
                    pack_tile(0, P); pack_tile(1, P); pack_tile(STATE/2, state);
                    PACK((release()));
                    cb_push_back(P, 2); cb_push_back(state, 1);
                }
                if (last) cb_pop_front(QUERY, 16);
            }
            matmul_init(P, kv);
            if (last) { cb_wait_front(PHASES, 2); pack_reconfig_data_format(SUMS, 17); }
            for (uint32_t part = 0; part < HEADS_PARTS; ++part) {
                cb_wait_front(P, 4); cb_wait_front(SECOND, part+1);
                for (uint32_t column = 0; column < 16; ++column) {
                    const bool turned = last && column >= 14;
                    tile_regs_acquire();
                    for (uint32_t j = 0; j < 4; ++j) product(kv, j, at[j]+column, j);
                    const Tile sum{SUMS, 0, SUM}, a{FIRST, 0, ALPHAS}, b{SECOND, part, ALPHAS+1};
                    if (!first) cb_wait_front(SUMS, 1);
                    if (column < 2) {                   // the first section in this half, and the first one in the other
                        if (first) load<2>(kv, false, {a, b});
                        else load<3>(kv, false, {a, b, sum});
                    } else if (turned) {
                        load<2>(kv, false, {sum, {PHASES, column-14, LAST}});
                    } else if (!first) {
                        load<1>(kv, false, {sum});
                    }
                    if (!first) cb_pop_front(SUMS, 1);
                    commit();
                    const uint32_t to = last ? output(column) : SUMS;
                    cb_reserve_back(to, 1);
                    tile_regs_wait();
                    PACK((sums(first, last, turned)));
                    pack_tile(0, to);
                    PACK((release()));
                    cb_push_back(to, 1);
                }
                cb_pop_front(P, 4); cb_pop_front(FIRST, 1);
            }
            cb_pop_front(kv, 64);
        }
        cb_pop_front(SECOND, HEADS_PARTS); cb_pop_front(PHASES, 2);
        pack_reconfig_data_format(17, SUMS);
    }
    cb_pop_front(SINKS, HEADS_PARTS);
    PACK((_llk_math_eltwise_sfpu_start_(0)));
    PACK((exp_exit()));
    PACK((_llk_math_eltwise_sfpu_done_()));
    PACK((TTI_ZEROACC(p_zeroacc::CLR_ALL, 1, 0, ADDR_MOD_1, 0)));       // as every kernel leaves it
}
