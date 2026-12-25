// The best three of 128 experts for a row of the draft model, on 5 cores at (0..4, 0) (draft_fused.router): of equal scores the one with the lower number, weights
// in FP32, and a mark for a row that is not valid, as v41_expert_router_compute.cpp does it for the target.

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
static_assert(experts == 128 && top == 3 && vectors == 4 && tmp_peak < 64);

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

// logaddexp(0,x) = max(x,0) + log1p(exp(-abs(x))). The FP32 exp
// helper uses literals; the three programmable constants are for log1p.
inline void softplus() {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 1
    for (int i = 0; i < vectors; ++i) {
        vFloat x = fp32(i);
        // Below -80 the softplus is exp(x) to FP32 precision. Shift it
        // into the normal range so SFPU flush-to-zero cannot erase the
        // square root of a subnormal, which can be comparable to 1e-20.
        v_if (x < -80.f) { x += 32.f; }
        v_endif;
        const vFloat positive = sfpi::max(x, 0.f);
        const vFloat z = sfpu::_sfpu_exp_accurate_<true>(-sfpi::abs(x));
        const vFloat p = positive+sfpu::calculate_log1p_fp32<true>(z);
        store(saved+i, sfpi::as<vInt>(p));
    }
    _llk_math_eltwise_sfpu_done_();
}

inline void activate() {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 1
    for (int i = 0; i < vectors; ++i) {
        vFloat p = fp32(saved+i);
        v_if (fp32(i) < -80.f) {
            p *= 2.124694408769116e-7f;  // exp(-32) * 2^24
            // Round at the original FP32 subnormal step, scaled by 2^24.
            v_if (p < 0x1p-102f) { p = (p+0x1p-102f)-0x1p-102f; }
            v_endif;
        }
        v_endif;
        vFloat score = sfpu::_calculate_sqrt_body_<false, false>(p);
        v_if (fp32(i) < -80.f) { score *= 0x1p-12f; }
        v_endif;
        store(saved+i, sfpi::as<vInt>(score));
    }
    _llk_math_eltwise_sfpu_done_();
}

inline void rank() {
    _llk_math_eltwise_sfpu_start_(0);
    vInt bad = 0;
    for (int i = 0; i < vectors; ++i) {
        const vFloat score = fp32(saved+i);
        const vFloat bias = fp32(raw+i);
        const vFloat ranked = score+bias;
        // Even a losing -inf logit must invalidate the entire row.
        v_if (!sfpi::is_finite(fp32(i))) { bad = 1; }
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
        store(i, vInt(0));  // selected mask for select_top()
    }
    store(status_vec, bad);
    _llk_math_eltwise_sfpu_done_();
}

sfpi_inline vInt larger(vInt a, vInt b) {
    return sfpi::as<vInt>(sfpi::max(sfpi::as<sfpi::vSMag>(a), sfpi::as<sfpi::vSMag>(b)));
}

sfpi_inline vInt smaller_id(vInt a, vInt b) {
    // All expert IDs are in [0, 128] (sign bit 0), where vSMag min is 1 single sfpswap.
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

// Three passes over four vectors. A pass leaves out what the ones before have chosen and keeps the best score of every lane with its number. Of equal scores
// the lower number wins, for first_word(i) only rises.
inline void select_top() {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 1
    for (int k = 0; k < top; ++k) {
        {
            const vInt prev_win = k > 0 ? load(saved+vectors+k-1) : vInt(experts);
            vInt s0 = load(saved);
            if (k > 0) {
                v_if (sfpi::vConstTileId == prev_win) {
                    s0 = vInt(0xff800000u);
                    store(saved, s0);
                    store(0, vInt(1));
                }
                v_endif;
            }
            vInt best_s = s0;
            vInt best_id = sfpi::vConstTileId;
#pragma GCC unroll 3
            for (int i = 1; i < vectors; ++i) {
                const vInt id = sfpi::vConstTileId + first_word(i);
                vInt s = load(saved+i);
                if (k > 0) {
                    v_if (id == prev_win) {
                        s = vInt(0xff800000u);
                        store(saved+i, s);
                        store(i, vInt(1));
                    }
                    v_endif;
                }
                const vInt m = larger(s, best_s);
                v_if (m != best_s) {
                    best_s = s;
                    best_id = id;
                }
                v_endif;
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
    {
        const vInt last_win = load(saved+vectors+top-1);
#pragma GCC unroll 4
        for (int i = 0; i < vectors; ++i) {
            const vInt id = sfpi::vConstTileId + first_word(i);
            vInt sc = load(raw+i);
            v_if (load(i) == 0) {
                v_if (id != last_win) { sc = 0; }
                v_endif;
            }
            v_endif;
            store(raw+i, sc);
        }
    }
    for (int k = 0; k < top; ++k) store(k, load(saved+vectors+k));
    _llk_math_eltwise_sfpu_done_();
}

inline void normalize() {
    _llk_math_eltwise_sfpu_start_(0);
    vFloat sum = 0.f;
    for (int i = 0; i < vectors; ++i) sum += fp32(raw+i);
    vFloat b = sum, c = sum, d = sum, e = sum, f = sum, g = sum, h = sum;
    sfpi::subvec_transp(sum, b, c, d, e, f, g, h);
    sum = (sum+b)+(c+d);
    sum += rotate<4>(sum);
    sum += rotate<2>(sum);
    sum += rotate<1>(sum);
    const vFloat inv = sfpu::sfpu_reciprocal<false>(sum+1.e-20f);
    vInt bad = load(status_vec);
    for (int i = 0; i < vectors; ++i) {
        const vFloat coeff = (1.5f*fp32(raw+i))*inv;
        v_if (!sfpi::is_finite(coeff)) { bad = 1; }
        v_endif;
        store(raw+i, sfpi::as<vInt>(coeff));
    }
    store(status_vec, bad);
    _llk_math_eltwise_sfpu_done_();
}

inline void finish_row() {
    _llk_math_eltwise_sfpu_start_(0);
    vInt bad = load(status_vec);
    vInt b = bad, c = bad, d = bad, e = bad, f = bad, g = bad, h = bad;
    sfpi::subvec_transp(bad, b, c, d, e, f, g, h);
    bad |= b | c | d;
    bad |= rotate<4>(bad);
    bad |= rotate<2>(bad);
    bad |= rotate<1>(bad);
    v_if (bad != 0) {
        for (int k = 0; k < top; ++k) store(k, vInt(0));
        store(raw, vInt(0));
    }
    v_endif;
    store(status_vec, bad);
    _llk_math_eltwise_sfpu_done_();
}
} // namespace hwroute
#endif

void kernel_main() {
    compute_kernel_hw_startup(0, 16);
    const uint32_t tasks = 1u;
    for (uint32_t task = 0; task < tasks; ++task) {
        cb_wait_front(0, 1);
        copy_init(0);
        tile_regs_acquire();
        copy_tile(0, 0, 0);
        cb_pop_front(0, 1);
        log1p_tile_init<false, true>();
        MATH((hwroute::softplus()));
        sqrt_tile_init();
        MATH((hwroute::activate()));
        MATH((hwroute::rank()));
        MATH((hwroute::select_top()));
        MATH((_llk_math_eltwise_unary_sfpu_init_<SfpuType::reciprocal>()));
        MATH((sfpu::sfpu_reciprocal_init<false>()));
        MATH((hwroute::normalize()));
        MATH((hwroute::finish_row()));
        tile_regs_commit();
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
}
