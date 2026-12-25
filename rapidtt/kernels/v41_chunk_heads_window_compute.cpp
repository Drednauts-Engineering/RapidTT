#include "v41_chunk_compute_fence.hpp"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#if defined(WINDOW_W5) && WINDOW_W5
// The heads of 128 queries that see the window only, with the inverse rotation:
// - All inputs are in FP32, so the unpacker is set up once. The sums stay in DST.
// - The exponential function has its constants in LREG12..14.
// - The configuration of the products stays while single tiles are unpacked to DST.
// - The sum over the five tiles of keys stays in DST[1], and the rotation follows there.
#ifdef TRISC_MATH
#include "sfpu/ckernel_sfpu_converter.h"
namespace {
using sfpi::vFloat;
constexpr uint32_t load_f32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
constexpr uint32_t store_f32 = sfpi::SFPSTORE_MOD0_FMT_FP32;
sfpi_inline vFloat ld(uint32_t i) { return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>(); }
sfpi_inline void st(uint32_t i, vFloat v) { sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = v; }
template<int offset> sfpi_inline vFloat rot(vFloat x) {
#pragma GCC unroll 4
    for (int i = 0; i < offset; ++i) x = sfpi::subvec_shflror1(x);
    return x;
}

inline void window_init_exp_fp32_exact() {
    using ckernel::sfpu::Converter;
    constexpr uint32_t b12 = Converter::as_uint(1.4426950216293334961f);  // LOG2E
    constexpr uint32_t b13 = Converter::as_uint(-6.93145752e-1f);        // NEG_LN2_HI
    constexpr uint32_t b14 = Converter::as_uint(-1.42860677e-6f);        // NEG_LN2_LO
    ckernel::sfpu::_init_sfpu_config_reg();
    ckernel::math::reset_counters(p_setrwc::SET_ABD_F);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, b12 & 0xFFFFu);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, b12 >> 16);
    TTI_SFPCONFIG(0, p_sfpu::LREG12, 0);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, b13 & 0xFFFFu);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, b13 >> 16);
    TTI_SFPCONFIG(0, p_sfpu::LREG13, 0);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, b14 & 0xFFFFu);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, b14 >> 16);
    TTI_SFPCONFIG(0, p_sfpu::LREG14, 0);
    TTI_SFPNOP;
}

// The exponential function from here on is from ckernel_sfpu_exp.h of TT-Metal, changed: (c) 2026 Tenstorrent USA, Inc. and (c) 2026 Jason Davies, Apache-2.0 (THIRD_PARTY.md).
inline void window_load_exp_fp32_poly() {
    using ckernel::sfpu::Converter;
    constexpr uint32_t b4 = Converter::as_uint(8.37312452e-3f);
    constexpr uint32_t b5 = Converter::as_uint(4.16695364e-2f);
    constexpr uint32_t b6 = Converter::as_uint(1.66664720e-1f);
    constexpr uint32_t b7 = Converter::as_uint(4.99999851e-1f);
    TTI_SFPLOADI(p_sfpu::LREG4, sfpi::SFPLOADI_MOD0_LOWER, b4 & 0xFFFFu);
    TTI_SFPLOADI(p_sfpu::LREG4, sfpi::SFPLOADI_MOD0_UPPER, b4 >> 16);
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_LOWER, b5 & 0xFFFFu);
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_UPPER, b5 >> 16);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_LOWER, b6 & 0xFFFFu);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_UPPER, b6 >> 16);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_LOWER, b7 & 0xFFFFu);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_UPPER, b7 >> 16);
}

__attribute__((noinline)) void window_exp_fp32_exact_core() {
    TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG12, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATA, 0x15A5u);
    TTI_SFP_STOCH_RND(
        sfpi::SFPSTOCHRND_RND_NEAREST, 0, p_sfpu::LREG0, p_sfpu::LREG3, p_sfpu::LREG3,
        sfpi::SFPSTOCHRND_MOD1_FP32_TO_SMAG16);
    TTI_SFPCAST(p_sfpu::LREG3, p_sfpu::LREG2, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG13, p_sfpu::LREG1, p_sfpu::LREG1, 0);
    TTI_SFPCAST(p_sfpu::LREG3, p_sfpu::LREG3, sfpi::SFPCAST_MOD1_INT32_TO_SM32);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG1, p_sfpu::LREG1, 0);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG4, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG5, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG1, 0);
    TTI_SFPMULI(0x7F80u, p_sfpu::LREG0, 0);
    TTI_SFPEXEXP(0, p_sfpu::LREG1, p_sfpu::LREG2, sfpi::SFPEXEXP_MOD1_NODEBIAS);
    TTI_SFPIADD(0, p_sfpu::LREG3, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
    TTI_SFPIADD(0xF01, p_sfpu::LREG2, p_sfpu::LREG3, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_LT0);
    TTI_SFPMOV(0, p_sfpu::LREG2, p_sfpu::LREG0, 0);
    TTI_SFPSETEXP(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
    TTI_SFPIADD(0xFFF, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_LT0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
    TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);
}

template<uint32_t R>
__attribute__((always_inline)) inline void window_exp_c() {
    TTI_SFPLOAD(p_sfpu::LREG1, load_f32, ADDR_MOD_7, 2u * R);
    window_exp_fp32_exact_core();
    TTI_SFPSTORE(p_sfpu::LREG0, store_f32, ADDR_MOD_7, 2u * R);
}

__attribute__((noinline)) void window_exp_tile32_and_alpha8() {
    window_load_exp_fp32_poly();
    window_exp_c<0u>();  window_exp_c<1u>();  window_exp_c<2u>();  window_exp_c<3u>();
    window_exp_c<4u>();  window_exp_c<5u>();  window_exp_c<6u>();  window_exp_c<7u>();
    window_exp_c<8u>();  window_exp_c<9u>();  window_exp_c<10u>(); window_exp_c<11u>();
    window_exp_c<12u>(); window_exp_c<13u>(); window_exp_c<14u>(); window_exp_c<15u>();
    window_exp_c<16u>(); window_exp_c<17u>(); window_exp_c<18u>(); window_exp_c<19u>();
    window_exp_c<20u>(); window_exp_c<21u>(); window_exp_c<22u>(); window_exp_c<23u>();
    window_exp_c<24u>(); window_exp_c<25u>(); window_exp_c<26u>(); window_exp_c<27u>();
    window_exp_c<28u>(); window_exp_c<29u>(); window_exp_c<30u>(); window_exp_c<31u>();
    window_exp_c<72u>(); window_exp_c<74u>(); window_exp_c<76u>(); window_exp_c<78u>();
    window_exp_c<88u>(); window_exp_c<90u>(); window_exp_c<92u>(); window_exp_c<94u>();
}

// The softmax with a mask over the tiles t = 0..4, whose scale is known only behind the last one:
// DST[0]=QK->P, DST[1]=mask, DST[2]=state(m,l,alpha,inv_l), DST[3]=packed alpha_1..4.
inline void window_online_exact(uint32_t sink_bits, uint32_t t) {
    const bool first = (t == 0u);
    const bool last = (t == 4u);
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 1
    for (uint32_t strip = 0u; strip < 8u; ++strip) {
        const uint32_t a = (strip >> 2) * 16u + (strip & 3u) * 2u;
        const vFloat m = first ? ckernel::sfpu::Converter::as_float(sink_bits) : ld(64u + a);
        vFloat peak = m;
#pragma GCC unroll 4
        for (uint32_t f = 0u; f < 4u; ++f) {
            const uint32_t j = a + 8u * (f >> 1) + (f & 1u);
            vFloat x = ld(j) * 0.04419417382415922f;
            v_if (!sfpi::is_finite(ld(32u + j))) { x = -__builtin_inff(); }
            v_endif;
            peak = sfpi::max(peak, x);
            st(j, x);
        }
        peak = sfpi::max(peak, rot<4>(peak));
        peak = sfpi::max(peak, rot<2>(peak));
        peak = sfpi::max(peak, rot<1>(peak));
        st(64u + a, peak);
        st(72u + a, m - peak);
#pragma GCC unroll 4
        for (uint32_t f = 0u; f < 4u; ++f) {
            const uint32_t j = a + 8u * (f >> 1) + (f & 1u);
            st(j, ld(j) - peak);
        }
    }
    window_exp_tile32_and_alpha8();
#pragma GCC unroll 1
    for (uint32_t strip = 0u; strip < 8u; ++strip) {
        const uint32_t a = (strip >> 2) * 16u + (strip & 3u) * 2u;
        vFloat partial = 0.f;
#pragma GCC unroll 4
        for (uint32_t f = 0u; f < 4u; ++f) {
            const uint32_t j = a + 8u * (f >> 1) + (f & 1u);
            vFloat p = ld(j);
            v_if (!sfpi::is_finite(ld(32u + j))) { p = 0.f; st(j, p); }
            v_endif;
            partial += p;
        }
        partial += rot<4>(partial);
        partial += rot<2>(partial);
        partial += rot<1>(partial);
        const vFloat alpha = ld(72u + a);
        vFloat l = first ? vFloat(1.f) : ld(65u + a);
        l = l * alpha + partial;
        st(65u + a, l);
        if (t == 1u) st(96u + a, alpha);
        else if (t == 2u) st(97u + a, alpha);
        else if (t == 3u) st(104u + a, alpha);
        else if (t == 4u) st(105u + a, alpha);
    }
    _llk_math_eltwise_sfpu_done_();
    if (last) {
        _llk_math_eltwise_unary_sfpu_init_<SfpuType::reciprocal>();
        sfpu::sfpu_reciprocal_init<false>();
        _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 1
        for (uint32_t strip = 0u; strip < 8u; ++strip) {
            const uint32_t a = (strip >> 2) * 16u + (strip & 3u) * 2u;
            st(73u + a, sfpu::sfpu_reciprocal<false>(ld(65u + a)));
        }
        _llk_math_eltwise_sfpu_done_();
    }
}

// Clear only DST[0..B-1] (4*B faces = 64*B rows), keeping DST[B..2*B-1] (O_acc), DST[2*B..2*B+1] (CB27/25) intact.
template<uint32_t F, uint32_t NF>
__attribute__((always_inline)) inline void window_zero_faces_tti() {
    TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, F);
    if constexpr (F + 1u < NF) window_zero_faces_tti<F + 1u, NF>();
}

template<uint32_t B>
inline void window_zero_pv_tti() {
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    window_zero_faces_tti<0u, 4u * B>();
}

// Copy DST[0..B-1] (PV) -> DST[B..2*B-1] (O_acc).
template<uint32_t K, uint32_t B>
__attribute__((always_inline)) inline void window_copy_quad_b_tti() {
    constexpr uint32_t r = 2u * (4u * K);
    constexpr uint32_t o_off = 64u * B;
    TTI_SFPLOAD(p_sfpu::LREG0, load_f32, ADDR_MOD_7, r + 0u);
    TTI_SFPLOAD(p_sfpu::LREG1, load_f32, ADDR_MOD_7, r + 2u);
    TTI_SFPLOAD(p_sfpu::LREG2, load_f32, ADDR_MOD_7, r + 4u);
    TTI_SFPLOAD(p_sfpu::LREG3, load_f32, ADDR_MOD_7, r + 6u);
    TTI_SFPSTORE(p_sfpu::LREG0, store_f32, ADDR_MOD_7, o_off + r + 0u);
    TTI_SFPSTORE(p_sfpu::LREG1, store_f32, ADDR_MOD_7, o_off + r + 2u);
    TTI_SFPSTORE(p_sfpu::LREG2, store_f32, ADDR_MOD_7, o_off + r + 4u);
    TTI_SFPSTORE(p_sfpu::LREG3, store_f32, ADDR_MOD_7, o_off + r + 6u);
    if constexpr (K + 1u < 8u * B) window_copy_quad_b_tti<K + 1u, B>();
}

template<uint32_t B>
__attribute__((noinline)) void window_copy_pv_to_o_tti() {
    _llk_math_eltwise_sfpu_start_(0);
    window_copy_quad_b_tti<0u, B>();
    _llk_math_eltwise_sfpu_done_();
}

// Software-pipelined pure-RoCC TTI strip update across C=0..B-1:
// DST[B+C] = DST[C] + DST[B+C] * AREG (exact `pv + prev * alpha`).
template<uint32_t C, uint32_t B, uint32_t AREG, uint32_t BASE_A>
__attribute__((always_inline)) inline void window_update_strip_b_tti() {
    constexpr uint32_t o_off = 64u * B;
    constexpr uint32_t r0 = 2u * (32u * C + BASE_A);
    constexpr uint32_t r1 = 2u * (32u * C + BASE_A + 1u);
    constexpr uint32_t r2 = 2u * (32u * C + BASE_A + 8u);
    constexpr uint32_t r3 = 2u * (32u * C + BASE_A + 9u);
    TTI_SFPLOAD(p_sfpu::LREG0, load_f32, ADDR_MOD_7, r0);
    TTI_SFPLOAD(p_sfpu::LREG1, load_f32, ADDR_MOD_7, o_off + r0);
    TTI_SFPLOAD(p_sfpu::LREG2, load_f32, ADDR_MOD_7, r1);
    TTI_SFPLOAD(p_sfpu::LREG3, load_f32, ADDR_MOD_7, o_off + r1);
    TTI_SFPMAD(p_sfpu::LREG1, AREG, p_sfpu::LREG0, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG3, AREG, p_sfpu::LREG2, p_sfpu::LREG2, 0);
    TTI_SFPLOAD(p_sfpu::LREG1, load_f32, ADDR_MOD_7, o_off + r2);
    TTI_SFPLOAD(p_sfpu::LREG3, load_f32, ADDR_MOD_7, o_off + r3);
    TTI_SFPSTORE(p_sfpu::LREG0, store_f32, ADDR_MOD_7, o_off + r0);
    TTI_SFPSTORE(p_sfpu::LREG2, store_f32, ADDR_MOD_7, o_off + r1);
    TTI_SFPLOAD(p_sfpu::LREG0, load_f32, ADDR_MOD_7, r2);
    TTI_SFPLOAD(p_sfpu::LREG2, load_f32, ADDR_MOD_7, r3);
    TTI_SFPMAD(p_sfpu::LREG1, AREG, p_sfpu::LREG0, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG3, AREG, p_sfpu::LREG2, p_sfpu::LREG2, 0);
    TTI_SFPSTORE(p_sfpu::LREG0, store_f32, ADDR_MOD_7, o_off + r2);
    TTI_SFPSTORE(p_sfpu::LREG2, store_f32, ADDR_MOD_7, o_off + r3);
    if constexpr (C + 1u < B) window_update_strip_b_tti<C + 1u, B, AREG, BASE_A>();
}

template<uint32_t B, uint32_t HBASE>
__attribute__((noinline)) void window_update_half_body_b_tti() {
    window_update_strip_b_tti<0u, B, p_sfpu::LREG4, HBASE + 0u>();
    window_update_strip_b_tti<0u, B, p_sfpu::LREG5, HBASE + 2u>();
    window_update_strip_b_tti<0u, B, p_sfpu::LREG6, HBASE + 4u>();
    window_update_strip_b_tti<0u, B, p_sfpu::LREG7, HBASE + 6u>();
}

template<uint32_t B, uint32_t AOFF>
inline void window_update_step_b_tti() {
    _llk_math_eltwise_sfpu_start_(0);
    constexpr uint32_t ab0 = 2u * (32u * (2u * B) + AOFF);
    TTI_SFPLOAD(p_sfpu::LREG4, load_f32, ADDR_MOD_7, ab0 + 0u);
    TTI_SFPLOAD(p_sfpu::LREG5, load_f32, ADDR_MOD_7, ab0 + 4u);
    TTI_SFPLOAD(p_sfpu::LREG6, load_f32, ADDR_MOD_7, ab0 + 8u);
    TTI_SFPLOAD(p_sfpu::LREG7, load_f32, ADDR_MOD_7, ab0 + 12u);
    window_update_half_body_b_tti<B, 0u>();
    constexpr uint32_t ab1 = 2u * (32u * (2u * B) + 16u + AOFF);
    TTI_SFPLOAD(p_sfpu::LREG4, load_f32, ADDR_MOD_7, ab1 + 0u);
    TTI_SFPLOAD(p_sfpu::LREG5, load_f32, ADDR_MOD_7, ab1 + 4u);
    TTI_SFPLOAD(p_sfpu::LREG6, load_f32, ADDR_MOD_7, ab1 + 8u);
    TTI_SFPLOAD(p_sfpu::LREG7, load_f32, ADDR_MOD_7, ab1 + 12u);
    window_update_half_body_b_tti<B, 16u>();
    _llk_math_eltwise_sfpu_done_();
}

// Final step t=4: DST[0..B-1] = (DST[0..B-1] + DST[B..2*B-1] * alpha_4) * inv_l (+ inverse RoPE on cols 14..15).
template<uint32_t C, uint32_t B, uint32_t BASE_A>
__attribute__((always_inline)) inline void window_last_col_b_tti() {
    constexpr uint32_t o_off = 64u * B;
    constexpr uint32_t r0 = 2u * (32u * C + BASE_A);
    constexpr uint32_t r1 = 2u * (32u * C + BASE_A + 1u);
    constexpr uint32_t r2 = 2u * (32u * C + BASE_A + 8u);
    constexpr uint32_t r3 = 2u * (32u * C + BASE_A + 9u);
    TTI_SFPLOAD(p_sfpu::LREG0, load_f32, ADDR_MOD_7, r0);
    TTI_SFPLOAD(p_sfpu::LREG1, load_f32, ADDR_MOD_7, o_off + r0);
    TTI_SFPLOAD(p_sfpu::LREG2, load_f32, ADDR_MOD_7, r1);
    TTI_SFPLOAD(p_sfpu::LREG3, load_f32, ADDR_MOD_7, o_off + r1);
    TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG4, p_sfpu::LREG0, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG4, p_sfpu::LREG2, p_sfpu::LREG2, 0);
    TTI_SFPLOAD(p_sfpu::LREG1, load_f32, ADDR_MOD_7, o_off + r2);
    TTI_SFPLOAD(p_sfpu::LREG3, load_f32, ADDR_MOD_7, o_off + r3);
    TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
    TTI_SFPMUL(p_sfpu::LREG2, p_sfpu::LREG5, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
    TTI_SFPSTORE(p_sfpu::LREG0, store_f32, ADDR_MOD_7, r0);
    TTI_SFPSTORE(p_sfpu::LREG2, store_f32, ADDR_MOD_7, r1);
    TTI_SFPLOAD(p_sfpu::LREG0, load_f32, ADDR_MOD_7, r2);
    TTI_SFPLOAD(p_sfpu::LREG2, load_f32, ADDR_MOD_7, r3);
    TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG4, p_sfpu::LREG0, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG4, p_sfpu::LREG2, p_sfpu::LREG2, 0);
    TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
    TTI_SFPMUL(p_sfpu::LREG2, p_sfpu::LREG5, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
    TTI_SFPSTORE(p_sfpu::LREG0, store_f32, ADDR_MOD_7, r2);
    TTI_SFPSTORE(p_sfpu::LREG2, store_f32, ADDR_MOD_7, r3);
    if constexpr (C + 1u < B) window_last_col_b_tti<C + 1u, B, BASE_A>();
}

template<uint32_t B, uint32_t BASE_A>
__attribute__((always_inline)) inline void window_last_strip_b_tti() {
    constexpr uint32_t alpha_base = 32u * (2u * B) + 9u;
    constexpr uint32_t invl_base = 32u * (2u * B + 1u) + 9u;
    TTI_SFPLOAD(p_sfpu::LREG4, load_f32, ADDR_MOD_7, 2u * (alpha_base + BASE_A));
    TTI_SFPLOAD(p_sfpu::LREG5, load_f32, ADDR_MOD_7, 2u * (invl_base + BASE_A));
    window_last_col_b_tti<0u, B, BASE_A>();
}

template<uint32_t B>
__attribute__((noinline)) void window_last_body_b_tti() {
    window_last_strip_b_tti<B, 0u>();
    window_last_strip_b_tti<B, 2u>();
    window_last_strip_b_tti<B, 4u>();
    window_last_strip_b_tti<B, 6u>();
    window_last_strip_b_tti<B, 16u>();
    window_last_strip_b_tti<B, 18u>();
    window_last_strip_b_tti<B, 20u>();
    window_last_strip_b_tti<B, 22u>();
}

template<uint32_t B, bool ROPE>
inline void window_update_last_b_tti() {
    _llk_math_eltwise_sfpu_start_(0);
    window_last_body_b_tti<B>();
    if constexpr (ROPE) {
        // B==2, cols 14..15: PV[0..1] at ld(0..31)/ld(32..63), CB5[0..1] in DST[6]/DST[7] at ld(192..223)/ld(224..255).
        for (uint32_t j = 0u; j < 32u; j += 2u) {
            const vFloat a0 = ld(j), b0 = ld(j + 1u), c0 = ld(192u + j), sn0 = -ld(192u + j + 1u);
            st(j, a0 * c0 - b0 * sn0);
            st(j + 1u, a0 * sn0 + b0 * c0);
            const vFloat a1 = ld(32u + j), b1 = ld(32u + j + 1u), c1 = ld(224u + j), sn1 = -ld(224u + j + 1u);
            st(32u + j, a1 * c1 - b1 * sn1);
            st(32u + j + 1u, a1 * sn1 + b1 * c1);
        }
    }
    _llk_math_eltwise_sfpu_done_();
}
}
#endif

// Batched 32x32 FP32 direct-to-DEST unpack.
template<uint32_t N, bool RESTORE_HALOIZE = false>
inline void unpack_fp32_32x32_to_dest_batch(
    const uint32_t (&cbs)[N],
    const uint32_t (&tile_idxs)[N],
    const uint32_t (&dst_rows)[N])
{
    UNPACK(({
        using namespace ckernel;
        using namespace ckernel::unpacker;
        wait_for_idle();
        semaphore_post(semaphore::UNPACK_SYNC);
        t6_semaphore_get<p_stall::UNPACK0>(semaphore::UNPACK_SYNC);
        wait_for_idle();

        volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
        const uint32_t s_td1  = cfg[THCON_SEC0_REG0_TileDescriptor_ADDR32 + 1];
        const uint32_t s_reg2 = cfg[THCON_SEC0_REG2_Out_data_format_ADDR32];
        const uint32_t s_sel  = cfg[THCON_SEC0_REG2_Unpack_if_sel_cntx0_ADDR32];

        if constexpr (RESTORE_HALOIZE) {
            cfg[THCON_SEC0_REG2_Out_data_format_ADDR32] = s_reg2 & ~THCON_SEC0_REG2_Haloize_mode_MASK;
        }
        cfg[THCON_SEC0_REG0_TileDescriptor_ADDR32 + 1] = (s_td1 & ~TILE_DESC_UPPER_HALFWORD_MASK) | (4u << 16);
        cfg[THCON_SEC0_REG2_Unpack_if_sel_cntx0_ADDR32] =
            s_sel | THCON_SEC0_REG2_Unpack_if_sel_cntx0_MASK | THCON_SEC0_REG2_Unpack_if_sel_cntx1_MASK;
        TTI_SETADCXX(p_setadc::UNP_A, FACE_R_DIM * FACE_C_DIM - 1, 0x0);
        TTI_SETC16(SRCA_SET_Base_ADDR32, 0x0);

        const uint32_t dest_base = mailbox_read(ThreadId::MathThreadId);
        wait_for_dest_available();

        uint32_t reg5_cur = (4u * 16u) | ((4u * 16u) << 16);
        for (uint32_t k = 0u; k < N; ++k) {
            const uint32_t oid = get_operand_id(cbs[k]);
            const auto& cb = get_local_cb_interface(oid);
            const uint32_t l1_addr = (cb.fifo_rd_ptr - 1) + cb.fifo_page_size * tile_idxs[k];
            const uint32_t dst_byte_addr = 16u * (4u + dest_base + dst_rows[k]);

            TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
            wait_for_next_context(2);
            if (unp_cfg_context == 0) {
                cfg[THCON_SEC0_REG3_Base_address_ADDR32] = l1_addr;
                reg5_cur = (reg5_cur & 0xffff0000u) | (dst_byte_addr & 0xffffu);
            } else {
                cfg[THCON_SEC0_REG3_Base_cntx1_address_ADDR32] = l1_addr;
                reg5_cur = (reg5_cur & 0x0000ffffu) | (dst_byte_addr << 16);
            }
            cfg[THCON_SEC0_REG5_Dest_cntx0_address_ADDR32] = reg5_cur;
            semaphore_post(semaphore::UNPACK_SYNC);
            TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
            TTI_UNPACR(SrcA, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
            TTI_UNPACR(SrcA, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
            TTI_UNPACR(SrcA, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
            TTI_UNPACR(SrcA, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
            t6_semaphore_get(semaphore::UNPACK_SYNC);
            switch_config_context(unp_cfg_context);
        }

        TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
        t6_semaphore_post<p_stall::UNPACK0>(semaphore::UNPACK_TO_DEST);

        semaphore_post(semaphore::UNPACK_SYNC);
        t6_semaphore_get(semaphore::UNPACK_SYNC);
        wait_for_idle();
        cfg[THCON_SEC0_REG2_Unpack_if_sel_cntx0_ADDR32] = s_sel;
        cfg[THCON_SEC0_REG5_Dest_cntx0_address_ADDR32] = (4u * 16u) | ((4u * 16u) << 16);
        if constexpr (RESTORE_HALOIZE) {
            cfg[THCON_SEC0_REG2_Out_data_format_ADDR32] = s_reg2;
        }
        cfg[THCON_SEC0_REG0_TileDescriptor_ADDR32 + 1] = s_td1;
        TTI_SETC16(SRCA_SET_Base_ADDR32, 0x4);
        TT_SETADCXX(p_setadc::UNP_A, 4 * FACE_R_DIM * FACE_C_DIM - 1, 0x0);
    }));
    MATH(({
        using namespace ckernel;
        using namespace ckernel::math;
        math_unpack_to_dest_math_ready();
        mailbox_write(ThreadId::UnpackThreadId, get_dest_buffer_base());
        math_unpack_to_dest_tile_ready();
        TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, get_dest_buffer_base());
        for (uint32_t k = 0u; k < N; ++k) {
            const uint32_t f0 = dst_rows[k] >> 4;
            TT_ZEROACC(p_zeroacc::CLR_16, 1, 1, ADDR_MOD_7, f0 + 0u);
            TT_ZEROACC(p_zeroacc::CLR_16, 1, 1, ADDR_MOD_7, f0 + 1u);
            TT_ZEROACC(p_zeroacc::CLR_16, 1, 1, ADDR_MOD_7, f0 + 2u);
            TT_ZEROACC(p_zeroacc::CLR_16, 1, 1, ADDR_MOD_7, f0 + 3u);
        }
    }));
}

inline void window_pv_matmul_init(uint32_t ct_dim) {
    UNPACK((llk_unpack_AB_matmul_init(24, 3, 0, ct_dim, 1, 1)));
    MATH((llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE>(24, 3, 0, ct_dim, 1)));
}

inline void window_pv_matmul_run(uint32_t p_idx, uint32_t v_idx, uint32_t ct_dim) {
    UNPACK((llk_unpack_AB_matmul(24, 3, p_idx, v_idx, ct_dim, 1, 1)));
    MATH((llk_math_matmul<MATH_FIDELITY, MM_THROTTLE>(0, ct_dim, 1, 1)));
}

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(2, 3, 26);
    cb_wait_front(8, 1);
    const uint32_t header = read_tile_value(8, 0, 0);
    const uint32_t tiles = header & 0xffffu;
    [[maybe_unused]] const uint32_t sink = read_tile_value(8, 0, 1);
    cb_pop_front(8, 1);
    if (!tiles) return;
    cb_wait_front(2, 16);
    MATH((window_init_exp_fp32_exact()));

    // Phase 1: QK^T + masked online softmax across all 5 window KV tiles.
    matmul_init(2, 3, 1);
    for (uint32_t t = 0u; t < 5u; ++t) {
        cb_wait_front(3, 16u * (t + 1u));
        cb_wait_front(4, 1);
        tile_regs_acquire();
        for (uint32_t k = 0u; k < 16u; ++k) matmul_tiles(2, 3, k, 16u * t + k, 0);
        if (t == 0u) {
            const uint32_t cbs[1] = {4}, idxs[1] = {0}, rows[1] = {64};
            unpack_fp32_32x32_to_dest_batch<1, true>(cbs, idxs, rows);
            cb_pop_front(4, 1);
        } else if (t == 1u) {
            cb_wait_front(25, 1);
            const uint32_t cbs[2] = {4, 25}, idxs[2] = {0, 0}, rows[2] = {64, 128};
            unpack_fp32_32x32_to_dest_batch<2, true>(cbs, idxs, rows);
            cb_pop_front(4, 1);
            cb_pop_front(25, 1);
        } else {
            cb_wait_front(25, 1);
            cb_wait_front(27, 1);
            const uint32_t cbs[3] = {4, 25, 27}, idxs[3] = {0, 0, 0}, rows[3] = {64, 128, 192};
            unpack_fp32_32x32_to_dest_batch<3, true>(cbs, idxs, rows);
            cb_pop_front(4, 1);
            cb_pop_front(25, 1);
            cb_pop_front(27, 1);
        }
        MATH((window_online_exact(sink, t)));
        tile_regs_commit();
        cb_reserve_back(24, 1);
        cb_reserve_back(25, 1);
        if (t >= 1u) cb_reserve_back(27, 1);
        tile_regs_wait();
        pack_tile(0, 24);
        pack_tile(2, 25);
        if (t >= 1u) pack_tile(3, 27);
        tile_regs_release();
        cb_push_back(24, 1);
        cb_push_back(25, 1);
        if (t >= 1u) cb_push_back(27, 1);
    }
    cb_pop_front(2, 16);

    // Phase 2: SyncFull B=3,3,3,3,2,2 DEST-resident PV + O accumulation.
    //   cols 0..11 (B=3):  DST[0..2]=PV, DST[3..5]=O_acc, DST[6]=CB27, DST[7]=CB25
    //   cols 12..13 (B=2): DST[0..1]=PV, DST[2..3]=O_acc, DST[4]=CB27, DST[5]=CB25
    //   cols 14..15 (B=2): DST[0..1]=PV, DST[2..3]=O_acc, DST[4]=CB27, DST[5]=CB25, DST[6..7]=CB5[0..1]
    cb_wait_front(24, 5);
    cb_wait_front(25, 1);
    cb_wait_front(27, 1);
    window_pv_matmul_init(3u);
    pack_reconfig_data_format(26, 17);
    for (uint32_t col = 0u; col < 12u; col += 3u) {
        tile_regs_acquire();
        window_pv_matmul_run(0u, col, 3u);
        {
            const uint32_t cbs[2] = {27, 25}, idxs[2] = {0, 0}, rows[2] = {384, 448};
            unpack_fp32_32x32_to_dest_batch<2, false>(cbs, idxs, rows);
        }
        MATH((window_copy_pv_to_o_tti<3u>()));
        MATH((window_zero_pv_tti<3u>()));
        window_pv_matmul_run(1u, 16u + col, 3u);
        MATH((window_update_step_b_tti<3u, 0u>()));
        MATH((window_zero_pv_tti<3u>()));
        window_pv_matmul_run(2u, 32u + col, 3u);
        MATH((window_update_step_b_tti<3u, 1u>()));
        MATH((window_zero_pv_tti<3u>()));
        window_pv_matmul_run(3u, 48u + col, 3u);
        MATH((window_update_step_b_tti<3u, 8u>()));
        MATH((window_zero_pv_tti<3u>()));
        window_pv_matmul_run(4u, 64u + col, 3u);
        MATH((window_update_last_b_tti<3u, false>()));
        tile_regs_commit();
        cb_reserve_back(17, 3);
        tile_regs_wait();
        pack_tile(0, 17);
        pack_tile(1, 17);
        pack_tile(2, 17);
        tile_regs_release();
        cb_push_back(17, 3);
    }
    window_pv_matmul_init(2u);
    {
        tile_regs_acquire();
        window_pv_matmul_run(0u, 12u, 2u);
        {
            const uint32_t cbs[2] = {27, 25}, idxs[2] = {0, 0}, rows[2] = {256, 320};
            unpack_fp32_32x32_to_dest_batch<2, false>(cbs, idxs, rows);
        }
        MATH((window_copy_pv_to_o_tti<2u>()));
        MATH((window_zero_pv_tti<2u>()));
        window_pv_matmul_run(1u, 16u + 12u, 2u);
        MATH((window_update_step_b_tti<2u, 0u>()));
        MATH((window_zero_pv_tti<2u>()));
        window_pv_matmul_run(2u, 32u + 12u, 2u);
        MATH((window_update_step_b_tti<2u, 1u>()));
        MATH((window_zero_pv_tti<2u>()));
        window_pv_matmul_run(3u, 48u + 12u, 2u);
        MATH((window_update_step_b_tti<2u, 8u>()));
        MATH((window_zero_pv_tti<2u>()));
        window_pv_matmul_run(4u, 64u + 12u, 2u);
        MATH((window_update_last_b_tti<2u, false>()));
        tile_regs_commit();
        cb_reserve_back(17, 2);
        tile_regs_wait();
        pack_tile(0, 17);
        pack_tile(1, 17);
        tile_regs_release();
        cb_push_back(17, 2);
    }
    {
        cb_wait_front(5, 2);
        tile_regs_acquire();
        window_pv_matmul_run(0u, 14u, 2u);
        {
            const uint32_t cbs[4] = {27, 25, 5, 5}, idxs[4] = {0, 0, 0, 1}, rows[4] = {256, 320, 384, 448};
            unpack_fp32_32x32_to_dest_batch<4, false>(cbs, idxs, rows);
        }
        cb_pop_front(5, 2);
        MATH((window_copy_pv_to_o_tti<2u>()));
        MATH((window_zero_pv_tti<2u>()));
        window_pv_matmul_run(1u, 16u + 14u, 2u);
        MATH((window_update_step_b_tti<2u, 0u>()));
        MATH((window_zero_pv_tti<2u>()));
        window_pv_matmul_run(2u, 32u + 14u, 2u);
        MATH((window_update_step_b_tti<2u, 1u>()));
        MATH((window_zero_pv_tti<2u>()));
        window_pv_matmul_run(3u, 48u + 14u, 2u);
        MATH((window_update_step_b_tti<2u, 8u>()));
        MATH((window_zero_pv_tti<2u>()));
        window_pv_matmul_run(4u, 64u + 14u, 2u);
        MATH((window_update_last_b_tti<2u, true>()));
        tile_regs_commit();
        cb_reserve_back(17, 2);
        tile_regs_wait();
        pack_tile(0, 17);
        pack_tile(1, 17);
        tile_regs_release();
        cb_push_back(17, 2);
    }
    cb_pop_front(24, 5);
    cb_pop_front(25, 1);
    cb_pop_front(27, 1);
    cb_pop_front(3, 80);
}
#else
#ifdef TRISC_MATH
#include "sfpu/ckernel_sfpu_converter.h"
namespace {
using sfpi::vFloat;
sfpi_inline vFloat ld(uint32_t i) { return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>(); }
sfpi_inline void st(uint32_t i,vFloat v) { sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>()=v; }
template<int offset> sfpi_inline vFloat rot(vFloat x) {
#pragma GCC unroll 4
    for (int i=0;i<offset;++i) x=sfpi::subvec_shflror1(x);
    return x;
}
// Four physical rows in a pair of faces: even/odd columns of L and R.
// DST0 = QK -> exp(S-m'), DST1 = mask, DST2 = m,l,alpha,1/l'.
inline void online(uint32_t sink_bits,bool first,bool last,bool active,bool masked) {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t strip=0;strip<(active?4u:8u);++strip) {
        const uint32_t a=strip/4*16+strip%4*2;
        vFloat m=ckernel::sfpu::Converter::as_float(sink_bits);
        if (!first) m=ld(64+a);
        else if (active) m=ld(32+a);
        vFloat peak=m;
#pragma GCC unroll 4
        for (uint32_t f=0;f<4;++f) {
            const uint32_t j=a+8*(f/2)+f%2;
            vFloat x=ld(j)*0.04419417382415922f;
            if (masked) {
                v_if (!sfpi::is_finite(ld(32+j))) { x=-__builtin_inff(); }
                v_endif;
            }
            peak=sfpi::max(peak,x);
            st(j,x);
        }
        peak=sfpi::max(peak,rot<4>(peak));
        peak=sfpi::max(peak,rot<2>(peak));
        peak=sfpi::max(peak,rot<1>(peak));
        const vFloat alpha=sfpu::_sfpu_exp_accurate_<true>(m-peak);
        st(64+a,peak); st(72+a,alpha);
        vFloat partial=0.f;
#pragma GCC unroll 1
        for (uint32_t f=0;f<4;++f) {
            const uint32_t j=a+8*(f/2)+f%2;
            vFloat p=sfpu::_sfpu_exp_accurate_<true>(ld(j)-peak);
            if (masked) {
                v_if (!sfpi::is_finite(ld(32+j))) {p=0.f;}
                v_endif;
            }
            st(j,p); partial+=p;
        }
        partial+=rot<4>(partial);
        partial+=rot<2>(partial);
        partial+=rot<1>(partial);
        // One zero-valued sink, included exactly once in the denominator.
        vFloat l=1.f;
        if (!first) l=ld(65+a);
        l=l*ld(72+a)+partial;
        st(65+a,l);
        if (last) st(73+a,sfpu::sfpu_reciprocal<false>(l));
    }
    _llk_math_eltwise_sfpu_done_();
}
// Interior: two independent PV columns per acquire. DST2 holds m/l/alpha,
// DST3 is loaded from the *same* ordered FP32 accumulator FIFO per column.
// In the last step keep single-column inverse RoPE with DST3 for phases.
template<uint32_t pv=0,uint32_t state=1,uint32_t previous=2>
inline void update(bool first,bool last,bool active,uint32_t col) {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t strip=0;strip<(active?4u:8u);++strip) {
        const uint32_t a=strip/4*16+strip%4*2;
#pragma GCC unroll 4
        for (uint32_t f=0;f<4;++f) {
            const uint32_t j=a+8*(f/2)+f%2;
            vFloat v=ld(32*pv+j);
            if (!first) v+=ld(32*previous+j)*ld(32*state+8+a);
            if (last) v*=ld(32*state+9+a);
            st(32*pv+j,v);
        }
    }
    // The final two FP32 feature tiles share exactly the inverse RoPE
    // formula of v41_rope_sfpu.hpp. Use the same interleaved phases as Q.
    if(last && col>=14){
        for(uint32_t j=0;j<32;j+=2){
            const vFloat a=ld(j),b=ld(j+1),c=ld(96+j),sn=-ld(97+j);
            st(j,a*c-b*sn);st(j+1,a*sn+b*c);
        }
    }
    _llk_math_eltwise_sfpu_done_();
}
}
#endif

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(2,3,26);
    cb_wait_front(8,1);
    const uint32_t header=read_tile_value(8,0,0);
    const bool active=CHUNK_ADAPT && (header&0x80000000u);
    const uint32_t tiles=header&0xffffu;
    [[maybe_unused]] const uint32_t sink=read_tile_value(8,0,1);
    cb_pop_front(8,1);
    if (!tiles) return;
    cb_wait_front(2,16); // Q unchanged throughout the stream
    for (uint32_t t=0;t<tiles;++t) {
        const bool last=t+1==tiles;
        const bool masked=!active || (last && (header&0x40000000u));
        cb_wait_front(3,16);
        if (masked || !t) cb_wait_front(4,1);
        matmul_init(2,3,1);
        tile_regs_acquire();
        for (uint32_t k=0;k<16;++k) matmul_tiles(2,3,k,k,0);
        reconfig_data_format_srca(3,4);
        copy_init(4);
        if (masked || !t) { copy_tile(4,0,1); cb_pop_front(4,1); }
        if (t) { copy_tile(25,0,2); cb_pop_front(25,1); }
        MATH((_llk_math_eltwise_unary_sfpu_init_<SfpuType::reciprocal>()));
        MATH((sfpu::sfpu_reciprocal_init<false>()));
        MATH((online(sink,t==0,last,active,masked)));
        tile_regs_commit();
        cb_reserve_back(24,1); cb_reserve_back(25,1);
        tile_regs_wait();
        pack_tile(0,24); pack_tile(2,25);
        tile_regs_release();
        cb_push_back(24,1); cb_push_back(25,1);
        cb_wait_front(24,1); cb_wait_front(25,1);
        if(!last){
            for(uint32_t col=0;col<16;col+=2){
                reconfig_data_format_srca(25,3);
                matmul_init(24,3,0);
                tile_regs_acquire();
                matmul_tiles(24,3,0,col,0);
                matmul_tiles(24,3,0,col+1,1);
                if(t){
                    reconfig_data_format_srca(3,25);
                    copy_init(25);copy_tile(25,0,2);
                    cb_wait_front(26,2);
                    copy_tile(26,0,3);
                    MATH((update<0,2,3>(false,false,active,0)));
                    copy_tile(26,1,3);
                    MATH((update<1,2,3>(false,false,active,0)));
                    cb_pop_front(26,2);
                }else reconfig_data_format_srca(3,25);
                tile_regs_commit();tile_regs_wait();
                cb_reserve_back(26,1);pack_tile(0,26);cb_push_back(26,1);
                cb_reserve_back(26,1);pack_tile(1,26);cb_push_back(26,1);
                tile_regs_release();
            }
        }else for (uint32_t col=0;col<16;++col) {
            constexpr uint32_t dst=17;
            reconfig_data_format_srca(25,3);
            matmul_init(24,3,0);
            tile_regs_acquire();
            matmul_tiles(24,3,0,col,0);
            reconfig_data_format_srca(3,25);
            copy_init(25); copy_tile(25,0,1);
            if (t) { cb_wait_front(26,1); copy_tile(26,0,2); cb_pop_front(26,1); }
            if(last && col>=14){
                cb_wait_front(5,1);copy_tile(5,0,3);cb_pop_front(5,1);
            }
            MATH((update(t==0,last,active,col)));
            tile_regs_commit();
            cb_reserve_back(dst,1);
            tile_regs_wait();
            if(last && !col)pack_reconfig_data_format(26,17);
            pack_tile(0,dst);tile_regs_release();
            cb_push_back(dst,1);
        }
        reconfig_data_format_srca(25,3);
        cb_pop_front(24,1); cb_pop_front(3,16);
    }
    cb_pop_front(25,1); cb_pop_front(2,16);
}
#endif
