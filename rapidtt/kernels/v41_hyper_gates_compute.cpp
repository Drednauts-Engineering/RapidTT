#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "v41_hyper_gates.hpp"

#ifdef TRISC_MATH
namespace hyper_gates {
using sfpi::vFloat;
#ifdef VEC_PUSH
constexpr uint32_t partial = 2*tile_words/32, state = tile_words/32; // CB0 will overwrite DST0
#else
constexpr uint32_t partial = scratch/32, state = tile_words/32;
#endif
constexpr float epsilon = 1.e-6f;

sfpi_inline vFloat load(uint32_t i) {
    return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>();
}

sfpi_inline void store(uint32_t i, vFloat x) {
    sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = x;
}

template<int steps>
sfpi_inline vFloat rotate(vFloat x) {
#pragma GCC unroll 4
    for (int i = 0; i < steps; ++i) x = sfpi::subvec_shflror1(x);
    return x;
}

sfpi_inline vFloat row_sum(vFloat x) {
    x += rotate<2>(x);
    return x+rotate<1>(x);
}

sfpi_inline vFloat column_sum(vFloat a) {
    // Transpose four copies to broadcast each subvector to all four rows.
    vFloat b = a, c = a, d = a;
    vFloat e = 0.f, f = 0.f, g = 0.f, h = 0.f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    return ((a+b)+c)+d;
}

#if defined(HC_SQ_FWD) && defined(MIRROR_VEC_TAIL)
// Precompute inv = rsqrt(sum(H^2)/width + 1e-20) before CB0 arrives.
inline void fold_squares_inv() {
    _llk_math_eltwise_sfpu_start_(0);
    vFloat acc = load(state);
#pragma GCC unroll 19
    for (uint32_t t = 1; t < tiles; ++t) acc = load(state + 2*t) + acc;
    const vFloat cols = column_sum(acc);
    const vFloat sq = row_sum(cols+rotate<4>(cols));
    const vFloat inv = ckernel::sfpu::_calculate_sqrt_body_<false, true>(sq*(1.f/width)+1.e-20f);
    store(partial, inv);
    _llk_math_eltwise_sfpu_done_();
}

// One pass of the SFPU when CB0 is there: affine, sigmoid, exp and 20 rounds of Sinkhorn. sigmoid_tile_init() (Prgm0 = 2.0f, Prgm1 = 1/ln2) has run before.
inline void affine_and_activate() {
    _llk_math_eltwise_sfpu_start_(0);
    {
        const vFloat inv = load(partial);
        const vFloat a0 = (load(0)*inv)*load(scale_at/32)+load(bias_at/32);
        vFloat p = ckernel::sfpu::_sfpu_sigmoid_prgm_<true>(
            sfpi::clamp(a0, -80.f, 80.f),
            ckernel::sfpu::EXP_21F_C0, ckernel::sfpu::EXP_21F_C1, ckernel::sfpu::EXP_21F_C2,
            ckernel::sfpu::EXP_FP32_NEG_LN2_HI, ckernel::sfpu::EXP_FP32_P0, ckernel::sfpu::EXP_FP32_P1);
        const sfpi::vInt post = sfpi::vConstTileId & 8;
        v_if (post == 0) { p += epsilon; }
        v_else { p *= 2.f; }
        v_endif;
        store(0, p);
    }

    const vFloat x = (load(1)*load(partial))*load(scale_at/32+1)+load(bias_at/32+1);
    vFloat peak = sfpi::max(x, rotate<2>(x));
    peak = sfpi::max(peak, rotate<1>(peak));
    vFloat m = ckernel::sfpu::_sfpu_exp_fp32_accurate_prgm_<false>(
        x-peak, ckernel::sfpu::EXP_FP32_NEG_LN2_HI, ckernel::sfpu::EXP_FP32_P0, ckernel::sfpu::EXP_FP32_P1);
#pragma GCC unroll 1
    for (uint32_t i = 0; i < 20; ++i) {
        m *= ckernel::sfpu::sfpu_reciprocal<false>(row_sum(m)+epsilon);
        if (i == 0) m += epsilon;
        store(1, m);
        const vFloat col_inv = ckernel::sfpu::sfpu_reciprocal<false>(column_sum(m)+epsilon);
        m = load(1)*col_inv;
    }
    store(1, m);
    _llk_math_eltwise_sfpu_done_();
}
#endif

inline void squares(bool first) {
    _llk_math_eltwise_sfpu_start_(0);
    vFloat a = 0.f, b = 0.f;
#pragma GCC unroll 16
    for (uint32_t i = 0; i < tile_words/32; i += 2) {
        const vFloat x = load(state+i), y = load(state+i+1);
        a = x*x+a;
        b = y*y+b;
    }
    vFloat sum = a+b;
    if (!first) sum += load(partial);
    store(partial, sum);
    _llk_math_eltwise_sfpu_done_();
}

inline void affine() {
    _llk_math_eltwise_sfpu_start_(0);
    const vFloat cols = column_sum(load(partial));
    const vFloat sq = row_sum(cols+rotate<4>(cols));
    const vFloat inv = ckernel::sfpu::_calculate_sqrt_body_<false, true>(sq*(1.f/width)+1.e-20f);
#pragma GCC unroll 2
    for (uint32_t i = 0; i < 2; ++i)
        store(i, (load(i)*inv)*load(scale_at/32+i)+load(bias_at/32+i));
    _llk_math_eltwise_sfpu_done_();
}

inline void activate() {
    _llk_math_eltwise_sfpu_start_(0);
    vFloat p = ckernel::sfpu::_sfpu_sigmoid_<true>(sfpi::clamp(load(0), -80.f, 80.f));
    const sfpi::vInt post = sfpi::vConstTileId & 8;
    v_if (post == 0) { p += epsilon; }
    v_else { p *= 2.f; }
    v_endif;
    store(0, p);

    const vFloat x = load(1);
    vFloat peak = sfpi::max(x, rotate<2>(x));
    peak = sfpi::max(peak, rotate<1>(peak));
    vFloat m = ckernel::sfpu::_sfpu_exp_accurate_<true>(x-peak);
#pragma GCC unroll 1
    for (uint32_t i = 0; i < 20; ++i) {
        m *= ckernel::sfpu::sfpu_reciprocal<false>(row_sum(m)+epsilon);
        if (i == 0) m += epsilon;
        store(1, m);
        const vFloat inv = ckernel::sfpu::sfpu_reciprocal<false>(column_sum(m)+epsilon);
        m = load(1)*inv;
    }
    store(1, m);
    _llk_math_eltwise_sfpu_done_();
}
} // namespace hyper_gates
#endif

void kernel_main() {
    const uint32_t tasks = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    for (uint32_t task = 0; task < tasks; ++task) {
#if defined(HC_SQ_FWD) && defined(MIRROR_VEC_TAIL)
        tile_regs_acquire();
        rsqrt_tile_init();
        cb_wait_front(1, 2);
        copy_tile(1, 0, 1);
        copy_tile(1, 1, 2);
        cb_pop_front(1, 2);
        MATH((hyper_gates::fold_squares_inv()));
        sigmoid_tile_init();
        cb_wait_front(0, 1);
        copy_tile(0, 0, 0);
        cb_pop_front(0, 1);
        MATH((hyper_gates::affine_and_activate()));
#else
#ifdef VEC_PUSH
        tile_regs_acquire();
#else
        cb_wait_front(0, 1);
        tile_regs_acquire();
        copy_tile(0, 0, 0);
        cb_pop_front(0, 1);
#endif
        rsqrt_tile_init();
        for (uint32_t t = 0; t < hyper_gates::tiles; ++t) {
#if defined(RAPIDTT_HC_BURST) && defined(RAPIDTT_HC_DUAL)
            const uint32_t state_cb = ((t / RAPIDTT_HC_BURST) & 1u) ? 2u : 1u;
#elif defined(RAPIDTT_HC_BURST)
            constexpr uint32_t state_cb = 1;
#else
            constexpr uint32_t state_cb = 0;
#endif
            cb_wait_front(state_cb, 1);
            copy_tile(state_cb, 0, 1);
            cb_pop_front(state_cb, 1);
            MATH((hyper_gates::squares(t == 0)));
        }
#ifdef VEC_PUSH
        cb_wait_front(0, 1);
        copy_tile(0, 0, 0);
        cb_pop_front(0, 1);
#endif
        MATH((hyper_gates::affine()));
        sigmoid_tile_init();
        MATH((hyper_gates::activate()));
#endif
        tile_regs_commit();
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
}
