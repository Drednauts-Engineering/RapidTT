#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/log1p.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "v41_expert_router_row.hpp"

#ifdef TRISC_MATH
namespace hwroute {
using sfpi::vFloat;
using sfpi::vInt;
constexpr int vectors = experts/32, raw = weights/32;
constexpr int saved = 1024/32;  // second DEST tile, never packed
constexpr int tmp_s = saved + vectors + top, tmp_id = tmp_s + 1, tmp_peak = tmp_s + 2;
static_assert(tmp_peak < 64);

sfpi_inline vInt load(int i) {
    return sfpi::dst_reg[i].mode<sfpi::DataLayout::I32>();
}
sfpi_inline void store(int i, vInt x) {
    sfpi::dst_reg[i].mode<sfpi::DataLayout::I32>() = x;
}
sfpi_inline vFloat fp32(int i) { return sfpi::as<vFloat>(load(i)); }

template<int steps, typename V>
sfpi_inline V rotate(V x) {
#pragma GCC unroll 4
    for (int i = 0; i < steps; ++i) x = sfpi::subvec_shflror1(x);
    return x;
}

sfpi_inline vInt larger(vInt a, vInt b) {
    return sfpi::as<vInt>(sfpi::max(sfpi::as<sfpi::vSMag>(a), sfpi::as<sfpi::vSMag>(b)));
}

sfpi_inline vInt smaller_id(vInt a, vInt b) {
    // All expert IDs are in [0, 384] (sign bit 0), where vSMag min is 1 single sfpswap.
    return sfpi::as<vInt>(sfpi::min(sfpi::as<sfpi::vSMag>(a), sfpi::as<sfpi::vSMag>(b)));
}

sfpi_inline vInt reduce_max_smag(vInt a) {
    a = larger(a, rotate<4>(a));
    a = larger(a, rotate<2>(a));
    a = larger(a, rotate<1>(a));
    vInt b = a, c = a, d = a, e = a, f = a, g = a, h = a;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    return larger(larger(a, b), larger(c, d));
}

sfpi_inline vInt reduce_min_id(vInt a) {
    a = smaller_id(a, rotate<4>(a));
    a = smaller_id(a, rotate<2>(a));
    a = smaller_id(a, rotate<1>(a));
    vInt b = a, c = a, d = a, e = a, f = a, g = a, h = a;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    return smaller_id(smaller_id(a, b), smaller_id(c, d));
}

#ifndef DISABLE_SFPLOADMACRO
// Exact bit-identical hardware-replayed FP32 exp over `vectors` contiguous DEST
// vectors starting at `saved` (row offset 64). Requires LREG12..14 from exp_init.
// From ckernel_sfpu_exp.h of TT-Metal, changed: (c) 2026 Tenstorrent USA, Inc. and (c) 2026 Jason Davies, Apache-2.0 (THIRD_PARTY.md).
inline void exp_saved() {
    using namespace ckernel;
    constexpr uint32_t base_row = saved * 2;
    sfpu::_sfpu_exp_fp32_load_imm32_<p_sfpu::LREG4, sfpu::Converter::as_uint(sfpu::EXP_FP32_P1)>();
    sfpu::_sfpu_exp_fp32_load_imm32_<p_sfpu::LREG5, sfpu::Converter::as_uint(sfpu::EXP_FP32_C2)>();
    sfpu::_sfpu_exp_fp32_load_imm32_<p_sfpu::LREG6, sfpu::Converter::as_uint(sfpu::EXP_FP32_C3)>();
    sfpu::_sfpu_exp_fp32_load_imm32_<p_sfpu::LREG7, sfpu::Converter::as_uint(sfpu::EXP_FP32_C4)>();

    constexpr uint32_t HEAD_LEN = 15;
    static_assert(HEAD_LEN <= ckernel::math::replay_buf_offset);
    auto head = [] {
        TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, base_row);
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
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_6, base_row);
    };

    load_replay_buf<Exec>(0, HEAD_LEN, head);
    tail();
    for (int d = 1; d < vectors; ++d) {
        TTI_REPLAY(0, HEAD_LEN, 0, 0);
        tail();
    }
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}
#endif

// One pass of the SFPU: softplus (exp from the replay buffer, log1p), the root, the ranking, the choice of the best, and the weights of the chosen.
inline void route_row() {
    _llk_math_eltwise_sfpu_start_(0);

    // 1. Softplus: logaddexp(0, x) = max(x, 0) + log1p(exp(-abs(x))), with <-80 shift.
#ifndef DISABLE_SFPLOADMACRO
#pragma GCC unroll 12
    for (int i = 0; i < vectors; ++i) {
        vFloat x = fp32(i);
        v_if (x < -80.f) { x += 32.f; }
        v_endif;
        store(saved+i, sfpi::as<vInt>(-sfpi::abs(x)));
    }
    exp_saved();
    sfpi::vConstFloatPrgm0 = 0.693147182f * 1.19209290e-7f;
    sfpi::vConstFloatPrgm1 = -0x1.00001ap-2f;
    sfpi::vConstFloatPrgm2 = 0x1.555572p-2f;
#pragma GCC unroll 1
    for (int i = 0; i < vectors; ++i) {
        vFloat x = fp32(i);
        v_if (x < -80.f) { x += 32.f; }
        v_endif;
        const vFloat positive = sfpi::max(x, 0.f);
        const vFloat p = positive + sfpu::calculate_log1p_fp32<true>(fp32(saved+i));
        store(saved+i, sfpi::as<vInt>(p));
    }
#else
    sfpi::vConstFloatPrgm0 = 0.693147182f * 1.19209290e-7f;
    sfpi::vConstFloatPrgm1 = -0x1.00001ap-2f;
    sfpi::vConstFloatPrgm2 = 0x1.555572p-2f;
#pragma GCC unroll 1
    for (int i = 0; i < vectors; ++i) {
        vFloat x = fp32(i);
        v_if (x < -80.f) { x += 32.f; }
        v_endif;
        const vFloat positive = sfpi::max(x, 0.f);
        const vFloat z = sfpu::_sfpu_exp_accurate_<true>(-sfpi::abs(x));
        const vFloat p = positive + sfpu::calculate_log1p_fp32<true>(z);
        store(saved+i, sfpi::as<vInt>(p));
    }
#endif

    // 2. The root (subnormals are scaled) and the rank: score + bias, whether it is finite, -0 -> +0.
    sfpi::vConstIntPrgm0 = 0x5f1110a0;
    sfpi::vConstFloatPrgm1 = 2.2825186f;
    sfpi::vConstFloatPrgm2 = 2.2533049f;
    {
        vInt bad = 0;
#pragma GCC unroll 1
        for (int i = 0; i < vectors; ++i) {
            const vFloat raw_x = fp32(i);
            vFloat p = fp32(saved+i);
            v_if (raw_x < -80.f) {
                p *= 2.124694408769116e-7f;  // exp(-32) * 2^24
                v_if (p < 0x1p-102f) { p = (p+0x1p-102f)-0x1p-102f; }
                v_endif;
            }
            v_endif;
            vFloat score = sfpu::_calculate_sqrt_body_<false, false>(p);
            v_if (raw_x < -80.f) { score *= 0x1p-12f; }
            v_endif;

            const vFloat bias = fp32(raw+i);
            const vFloat ranked = score + bias;
            v_if (!sfpi::is_finite(raw_x)) { bad = 1; }
            v_endif;
            v_if (!sfpi::is_finite(bias)) { bad = 1; }
            v_endif;
            v_if (!sfpi::is_finite(ranked)) { bad = 1; }
            v_endif;
            vInt bits = sfpi::as<vInt>(ranked);
            v_if ((bits & 0x7fffffff) == 0) { bits = 0; }
            v_endif;
            store(raw+i, sfpi::as<vInt>(score));
            store(saved+i, bits);
        }
        store(status_vec, bad);
    }

    // 3. Exact top-K selection.
    // Split k == 0 (no prev_win masking) from k = 1..top-1 with hoisted neg_inf sentinel.
    {
        {
            vInt best_s = load(saved);
            vInt best_id = sfpi::vConstTileId;
#pragma GCC unroll 11
            for (int i = 1; i < vectors; ++i) {
                const vInt s = load(saved+i);
                const vInt m = larger(s, best_s);
                v_if (m != best_s) {
                    best_id = sfpi::vConstTileId + first_word(i);
                }
                v_endif;
                best_s = m;
            }
            store(tmp_s, best_s);
            store(tmp_id, best_id);
        }
        store(tmp_peak, reduce_max_smag(load(tmp_s)));
        {
            vInt cand = vInt(experts);
            v_if (load(tmp_s) == load(tmp_peak)) { cand = load(tmp_id); }
            v_endif;
            store(tmp_id, cand);
        }
        store(saved+vectors, reduce_min_id(load(tmp_id)));
    }
#pragma GCC unroll 1
    for (int k = 1; k < top; ++k) {
        {
            const vInt prev_win = load(saved+vectors+k-1);
            const vInt neg_inf = vInt(0xff800000u);
            vInt s0 = load(saved);
            v_if (sfpi::vConstTileId == prev_win) {
                s0 = neg_inf;
                store(saved, s0);
            }
            v_endif;
            vInt best_s = s0;
            vInt best_id = sfpi::vConstTileId;
#pragma GCC unroll 11
            for (int i = 1; i < vectors; ++i) {
                const vInt id = sfpi::vConstTileId + first_word(i);
                vInt s = load(saved+i);
                v_if (id == prev_win) {
                    s = neg_inf;
                    store(saved+i, s);
                }
                v_endif;
                const vInt m = larger(s, best_s);
                v_if (m != best_s) {
                    best_id = id;
                }
                v_endif;
                best_s = m;
            }
            store(tmp_s, best_s);
            store(tmp_id, best_id);
        }
        store(tmp_peak, reduce_max_smag(load(tmp_s)));
        {
            vInt cand = vInt(experts);
            v_if (load(tmp_s) == load(tmp_peak)) { cand = load(tmp_id); }
            v_endif;
            store(tmp_id, cand);
        }
        store(saved+vectors+k, reduce_min_id(load(tmp_id)));
    }

    // 4. Leave out what is not chosen, sum in FP32 in the order of the experts, normalize, and write the row.
    {
        const vInt last_win = load(saved+vectors+top-1);
        const vInt neg_inf = vInt(0xff800000u);
        vFloat sum = 0.f;
#pragma GCC unroll 12
        for (int i = 0; i < vectors; ++i) {
            const vInt id = sfpi::vConstTileId + first_word(i);
            vFloat sc = fp32(raw+i);
            v_if (load(saved+i) != neg_inf) {
                v_if (id != last_win) { sc = 0.f; }
                v_endif;
            }
            v_endif;
            sum += sc;
            store(raw+i, sfpi::as<vInt>(sc));
        }
        for (int k = 0; k < top; ++k) store(k, load(saved+vectors+k));

        vFloat b = sum, c = sum, d = sum, e = sum, f = sum, g = sum, h = sum;
        sfpi::subvec_transp(sum, b, c, d, e, f, g, h);
        sum = (sum+b)+(c+d);
        sum += rotate<4>(sum);
        sum += rotate<2>(sum);
        sum += rotate<1>(sum);
        sfpu::sfpu_reciprocal_init<false>();
        const vFloat inv = sfpu::sfpu_reciprocal<false>(sum+1.e-20f);
        vInt bad = load(status_vec);
#pragma GCC unroll 12
        for (int i = 0; i < vectors; ++i) {
            const vFloat coeff = (1.5f*fp32(raw+i))*inv;
            v_if (!sfpi::is_finite(coeff)) { bad = 1; }
            v_endif;
            store(raw+i, sfpi::as<vInt>(coeff));
        }
        vInt bb = bad, cc = bad, dd = bad, ee = bad, ff = bad, gg = bad, hh = bad;
        sfpi::subvec_transp(bad, bb, cc, dd, ee, ff, gg, hh);
        bad |= bb | cc | dd;
        bad |= rotate<4>(bad);
        bad |= rotate<2>(bad);
        bad |= rotate<1>(bad);
        v_if (bad != 0) {
            for (int k = 0; k < top; ++k) store(k, vInt(0));
            store(raw, vInt(0));
        }
        v_endif;
        store(status_vec, bad);
    }

    _llk_math_eltwise_sfpu_done_();
}
} // namespace hwroute
#endif

void kernel_main() {
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    const uint32_t tasks = get_arg_val<uint32_t>(0);
    for (uint32_t task = 0; task < tasks; ++task) {
        // Hide SFPU constant programming behind product + reduce_k.
        MATH((_llk_math_eltwise_unary_sfpu_init_<SfpuType::exponential>()));
        MATH((sfpu::exp_init<false, false, false, true>()));
        cb_wait_front(0, 1);
        tile_regs_acquire();
        copy_tile(0, 0, 0);
        cb_pop_front(0, 1);
        MATH((hwroute::route_row()));
        tile_regs_commit();
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
}
