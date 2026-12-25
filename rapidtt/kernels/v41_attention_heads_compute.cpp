#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/exp.h"
#include "v41_attention_heads.hpp"
#if defined(RAPIDTT_CRUSH_ROTATE) || defined(RAPIDTT_CRUSH_BUNDLE)
#include "v41_rope_sfpu.hpp"
#endif
#ifdef RAPIDTT_CRUSH_BUNDLE
#include "api/compute/tilize.h"
#endif

#ifdef TRISC_MATH
namespace {
using sfpi::vFloat;

sfpi_inline auto vec(uint32_t i) {
    return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>();
}

template <int steps>
sfpi_inline vFloat rotate(vFloat x) {
#pragma GCC unroll 4
    for (int i = 0; i < steps; ++i) x = sfpi::subvec_shflror1(x);
    return x;
}

sfpi_inline void mask_tail(uint32_t end, int valid, vFloat pad) {
    const sfpi::vInt col = sfpi::vConstTileId & 14;
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) {
        v_if (col + (j/2*16 + j%2) >= valid) { vec(end-4+j) = pad; }
        v_endif;
    }
}

#ifndef DISABLE_SFPLOADMACRO
// Exact bit-identical hardware-replayed FP32 exp over `count` contiguous DEST vectors
// starting at vec(1) (identical instruction stream & constants to ckernel_sfpu_exp.h
// _sfpu_exp_fp32_accurate_tti_<false>, with runtime `count` instead of compile-time ITERATIONS).
// From that file of TT-Metal, changed: (c) 2026 Tenstorrent USA, Inc. and (c) 2026 Jason Davies, Apache-2.0 (THIRD_PARTY.md).
inline void exp_from_vec1(uint32_t count) {
    using namespace ckernel;
    sfpu::_sfpu_exp_fp32_load_imm32_<p_sfpu::LREG4, sfpu::Converter::as_uint(sfpu::EXP_FP32_P1)>();
    sfpu::_sfpu_exp_fp32_load_imm32_<p_sfpu::LREG5, sfpu::Converter::as_uint(sfpu::EXP_FP32_C2)>();
    sfpu::_sfpu_exp_fp32_load_imm32_<p_sfpu::LREG6, sfpu::Converter::as_uint(sfpu::EXP_FP32_C3)>();
    sfpu::_sfpu_exp_fp32_load_imm32_<p_sfpu::LREG7, sfpu::Converter::as_uint(sfpu::EXP_FP32_C4)>();

    constexpr uint32_t HEAD_LEN = 15;
    static_assert(HEAD_LEN <= ckernel::math::replay_buf_offset);
    auto head = [] {
        TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG12, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATA, sfpu::EXP_FP32_R0_FP16A);
        TTI_SFP_STOCH_RND(
            sfpi::SFPSTOCHRND_RND_NEAREST, 0, p_sfpu::LREG0, p_sfpu::LREG3, p_sfpu::LREG3,
            sfpi::SFPSTOCHRND_MOD1_FP32_TO_SMAG16);
        TTI_SFPCAST(p_sfpu::LREG3, p_sfpu::LREG2, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG13, p_sfpu::LREG1, p_sfpu::LREG1, 0);
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG1, p_sfpu::LREG1, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG4, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG5, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LREG0, 0);
        TTI_SFPCAST(p_sfpu::LREG3, p_sfpu::LREG3, sfpi::SFPCAST_MOD1_INT32_TO_SM32);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG1, 0);
        TTI_SFPMULI(sfpu::EXP_FP32_INF_FP16B, p_sfpu::LREG0, 0);
    };
    auto tail = [] {
        TTI_SFPEXEXP(0, p_sfpu::LREG1, p_sfpu::LREG2, sfpi::SFPEXEXP_MOD1_NODEBIAS);
        TTI_SFPIADD(0, p_sfpu::LREG3, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPIADD(0xF01, p_sfpu::LREG2, p_sfpu::LREG3, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_LT0);
        TTI_SFPMOV(0, p_sfpu::LREG2, p_sfpu::LREG0, 0);
        TTI_SFPSETEXP(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        TTI_SFPIADD(0xFFF, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_LT0);
        TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
        TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
    };

    // Advance RWCR.D from vec(0) -> vec(1) (+2 rows), run count vectors, then reset RWCR.D = 0.
    TTI_INCRWC(0, 2, 0, 0);
    load_replay_buf<Exec>(0, HEAD_LEN, head);
    tail();
    for (uint32_t d = 1; d < count; ++d) {
        TTI_REPLAY(0, HEAD_LEN, 0, 0);
        tail();
    }
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}
#endif

// The softmax in FP32, recorded in the replay buffer. The sums run from left to right.
inline void normalize(uint32_t n, uint32_t live) {
    _llk_math_eltwise_sfpu_start_(0);
    const uint32_t end = 2 + live*4;
    if (n%32) mask_tail(end, n%32, -__builtin_inff());

    vFloat peak = vec(1);
    v_if (!sfpi::is_finite(peak)) { peak = -__FLT_MAX__; }
    v_endif;
    vec(1) = peak;
    vFloat scale = 0.04419417382415922f;
    for (uint32_t i = 2; i < end; i += 4) {
#pragma GCC unroll 4
        for (uint32_t j = 0; j < 4; ++j) {
            vFloat x = vec(i + j);
            v_if (!sfpi::is_finite(x)) { x = -__builtin_inff(); }
            v_endif;
            x *= scale;
            vec(i + j) = x;
            peak = sfpi::max(peak, x);
        }
    }
    peak = sfpi::max(peak, rotate<4>(peak));
    peak = sfpi::max(peak, rotate<2>(peak));
    peak = sfpi::max(peak, rotate<1>(peak));

#ifndef DISABLE_SFPLOADMACRO
    vec(1) = vFloat(vec(1)) - peak;
    for (uint32_t i = 2; i < end; i += 4) {
#pragma GCC unroll 4
        for (uint32_t j = 0; j < 4; ++j) vec(i + j) = vFloat(vec(i + j)) - peak;
    }
    exp_from_vec1(1 + live * 4);
#else
    vec(1) = sfpu::_sfpu_exp_accurate_<true>(vFloat(vec(1)) - peak);
    for (uint32_t i = 2; i < end; i += 4) {
#pragma GCC unroll 4
        for (uint32_t j = 0; j < 4; ++j) {
            const vFloat x = vec(i + j);
            vec(i + j) = sfpu::_sfpu_exp_accurate_<true>(x - peak);
        }
    }
#endif
    if (n%32) mask_tail(end, n%32, 0.0f);

    vFloat sum = 0.0f;
    for (uint32_t i = 2; i < end; i += 4) {
#pragma GCC unroll 4
        for (uint32_t j = 0; j < 4; ++j) sum += vFloat(vec(i + j));
    }
    sum += rotate<4>(sum);
    sum += rotate<2>(sum);
    sum += rotate<1>(sum);
    sfpu::sfpu_reciprocal_init<false>();
    const vFloat inv = sfpu::sfpu_reciprocal<false>(sum + vFloat(vec(1)));
    for (uint32_t i = 2; i < end; i += 4) {
#pragma GCC unroll 4
        for (uint32_t j = 0; j < 4; ++j) vec(i + j) = vFloat(vec(i + j))*inv;
    }
    _llk_math_eltwise_sfpu_done_();
}

#ifdef RAPIDTT_CRUSH_BUNDLE
inline void q_rotate() {
    _llk_math_eltwise_sfpu_start_(0);
    const sfpi::vFloat inv = dsa_row::load(2);
#pragma GCC unroll 16
    for (uint32_t j = 0; j < dsa_row::head / 32; ++j) {
        dsa_row::store(dsa_row::data + j, dsa_row::load(dsa_row::data + j) * inv);
    }
    dsa_row::rotate_tail<false>();
    _llk_math_eltwise_sfpu_done_();
}
#endif

#ifdef RAPIDTT_CRUSH_ROTATE
// A column is a 16x32 product with one head per line. In each face the SFPU sees four lines at a time,
// first their even, then their odd elements. Like dsa_row::rotate_tail<true>, but all 16 heads at once.
inline void inv_rotate() {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t f = 0; f < 2; ++f) {
        const uint32_t at = 32 * crush::parts + 2 * f;
        const vFloat c = vec(at), s = -vFloat(vec(at + 1));
        for (uint32_t part = 0; part < crush::parts; ++part) {
#pragma GCC unroll 4
            for (uint32_t i = 0; i < 8; i += 2) {
                const uint32_t j = part * 32 + f * 8 + i;
                const vFloat a = vec(j), b = vec(j + 1);
                vec(j) = a*c - b*s;
                vec(j + 1) = a*s + b*c;
            }
        }
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif
}  // namespace
#endif

namespace {
inline uint32_t header() {
    cb_wait_front(9, 1);
    const uint32_t n = read_tile_value(9, 0, 0);
    cb_pop_front(9, 1);
    return n;
}

using crush::parts;

// Adds the products of a tile of keys or values with `count` parts' tiles of queries or scores, 4 tiles apart in CB0: DEST[j] += a[j] @ b.
// It is unpacked once for all of them.
template <bool transpose>
inline void multiply_init(uint32_t count) {
    if constexpr (parts == 1) matmul_init(0, 1, transpose);
    else matmul_block_init(0, 1, transpose, 1, count, 4);
}

template <bool transpose>
inline void multiply(uint32_t a, uint32_t b, uint32_t count) {
    if constexpr (parts == 1) matmul_tiles(0, 1, a, b, 0);
    else matmul_block(0, 1, a, b, 0, transpose, 1, count, 4);
}

inline void pack_parts(uint32_t count) {
    tile_regs_commit();
    cb_reserve_back(16, parts);
    tile_regs_wait();
    CRUSH_EACH(j, count) pack_tile(j, 16);
    tile_regs_release();
    cb_push_back(16, parts);
}

inline void product_qk(bool stream_q, uint32_t part, uint32_t count) {
    if (parts > 1 && !stream_q) multiply_init<true>(count);
    tile_regs_acquire();
    for (uint32_t k0 = 0; k0 < 16; k0 += 4) {
        if (stream_q) {
            cb_wait_front(0, (k0 + 4) * parts);
            cb_wait_front(3, (k0 + 4) * parts);
        }
        cb_wait_front(1, 4);
        cb_wait_front(4, 4);
        for (uint32_t k = 0; k < 4; ++k) multiply<true>(k0 * parts + part * 4 + k, k, count);
        cb_pop_front(1, 4);
        cb_pop_front(4, 4);
    }
    pack_parts(count);
}

// keep: another column needs the same probabilities.
inline void product_pv(uint32_t depth, bool keep, uint32_t col) {
    tile_regs_acquire();
    for (uint32_t k0 = 0; k0 < depth; k0 += 4) {
        const uint32_t n = depth - k0 < 4 ? depth - k0 : 4, p0 = keep ? k0 : 0;
        cb_wait_front(0, (p0 + 4) * parts);
        cb_wait_front(3, (p0 + 4) * parts);
        cb_wait_front(1, 4);
        cb_wait_front(4, 4);
        for (uint32_t k = 0; k < n; ++k) multiply<false>(p0 + k, k, parts);
        if (!keep) {
            cb_pop_front(0, 4 * parts);
            cb_pop_front(3, 4 * parts);
        }
        cb_pop_front(1, 4);
        cb_pop_front(4, 4);
    }
#ifdef RAPIDTT_CRUSH_ROTATE
    if (col >= 14) {
        reconfig_data_format_srca(13);
        copy_init(13);
        cb_wait_front(13, 1);
        copy_tile(13, 0, parts);
        cb_pop_front(13, 1);
        MATH((inv_rotate()));
    }
    crush::stamp(17);
    tile_regs_commit();
    cb_reserve_back(22, parts);
    cb_reserve_back(23, parts);
    tile_regs_wait();
    CRUSH_EACH(k, parts) pack_tile(k, 22);
    tile_regs_release();
    cb_push_back(22, parts);
    cb_push_back(23, parts);
    crush::stamp(19);
#else
    pack_parts(parts);
#endif
}
}  // namespace

void kernel_main() {
    using namespace crush;
    stamp(0);
    const uint32_t i = get_arg_val<uint32_t>(0);
#ifdef RAPIDTT_CRUSH_BUNDLE
    compute_kernel_hw_startup<SrcOrder::Reverse>(6, 13, 24);
    const uint32_t hdr = header();
    stamp(3);
    const uint32_t my_panels = hdr >> 16;
    const uint32_t n = hdr & 0xffffu;
    // Stage 0A: Q-rotate (CB13 UnpackToDestFp32 -> CB24/25 FP32 32x32).
    if (i < queries) copy_init(13);
    for (uint32_t t = i; t < queries; t += 110) {
        cb_wait_front(13, 1);
        tile_regs_acquire();
        copy_tile(13, 0, 0);
        cb_pop_front(13, 1);
        MATH((q_rotate()));
        tile_regs_commit();
        cb_reserve_back(24, 1);
        cb_reserve_back(25, 1);
        tile_regs_wait();
        pack_tile(0, 24);
        tile_regs_release();
        cb_push_back(24, 1);
        cb_push_back(25, 1);
    }
    stamp(4);
    // Stage 0B: Panel tilize via Blackhole fast_tilize_block.
    if (my_panels > 0) {
        PACK((tensix_sync()));
        PACK((llk_pack_hw_configure<true>(20)));
        fast_tilize_init_with_dt(6, 4, 20);
        for (uint32_t t = 0; t < my_panels; ++t) {
            cb_wait_front(6, 4);
            cb_wait_front(7, 4);
            stamp(5);
            cb_reserve_back(20, 4);
            cb_reserve_back(21, 4);
            fast_tilize_block(6, 4, 20);
            cb_pop_front(6, 4);
            cb_pop_front(7, 4);
            cb_push_back(20, 4);
            cb_push_back(21, 4);
            stamp(6);
        }
        fast_tilize_uninit(6, 20, 4);
    }
    if (i >= wide * batch || !n) return;
    reconfig_data_format(1, 0);
    PACK((tensix_sync()));
    PACK((llk_pack_hw_configure<true>(16)));
    PACK((llk_pack_init(16)));
    stamp(8);
#else
    if (i >= wide * batch) return;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    const uint32_t n = header();
    if (!n) return;
#endif

    const uint32_t col = i % wide;
    const uint32_t live = (n + 31) / 32;

    // Phase 1: QK (all col < live), 4-tile streamed Q+K.
    if (col < live) {
        multiply_init<true>(parts);
        stamp(9);
        bool first_p = true;
        for (uint32_t p = col; p < live; p = next_panel(p, col)) {
            product_qk(first_p, first_part(p, col), count_parts(p));
            first_p = false;
        }
        cb_wait_front(0, 20 * parts);
        cb_wait_front(3, 20 * parts);
        cb_pop_front(0, 20 * parts);
        cb_pop_front(3, 20 * parts);
        stamp(11);
    }

    // Phase 2: 4-way parallel Softmax for every part (1 strip each, direct CB2 receive).
    if (col >= soft) {
        const uint32_t used = 1 + live / 8;
        reconfig_data_format_srca(2);
        copy_init(2);
        MATH((_llk_math_eltwise_unary_sfpu_init_<SfpuType::exponential>()));
        MATH((sfpu::exp_init<false, false, false, true>()));
        PACK((tensix_sync()));
        PACK((llk_pack_hw_configure<true>(18)));
        PACK((llk_pack_init(18)));
        cb_reserve_back(18, pages);
        cb_reserve_back(19, pages);
        cb_wait_front(2, pages);
        stamp(13);
        tile_regs_acquire();
        for (uint32_t j = 0; j < used; ++j) copy_tile(2, j, j);
        cb_pop_front(2, pages);
        MATH((normalize(n, live)));
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < used; ++j) pack_tile(j, 18);
        tile_regs_release();
        cb_push_back(18, pages);
        cb_push_back(19, pages);
        stamp(14);
        if (col < columns) reconfig_data_format_srca(1);
    }

    // Phase 3: columns of PV. The last column of a worker can use the phase tile behind the products in DEST.
    if (col < columns) {
        PACK((tensix_sync()));
#ifdef RAPIDTT_CRUSH_ROTATE
        PACK((llk_pack_hw_configure<true>(22)));
        PACK((llk_pack_init(22)));
#else
        PACK((llk_pack_hw_configure<true>(16)));
        PACK((llk_pack_init(16)));
#endif
        multiply_init<false>(parts);
        stamp(15);
        for (uint32_t c = col; c < 16; c += columns) product_pv(live, each > 1, c);
    }
}
