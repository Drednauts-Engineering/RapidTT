#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "v41_engram_gates.hpp"

#ifdef TRISC_MATH
namespace engram_gates {
using sfpi::vFloat;
constexpr uint32_t vectors = tile / 32u, aux = 2u * vectors, acc_off = 3u * vectors;

sfpi_inline auto vec(uint32_t i) {
    return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>();
}

inline void moments() {
    _llk_math_eltwise_sfpu_start_(0);
    vFloat hh = 0.f, kk = 0.f, dot = 0.f;
#pragma GCC unroll 32
    for (uint32_t i = 0; i < vectors; ++i) {
        const vFloat h = vec(i), k = vec(vectors + i);
        hh = h * h + hh;
        kk = k * k + kk;
        dot = (h * k) * vFloat(vec(aux + i)) + dot;
    }
    vFloat d = 0.f, e = 0.f, f = 0.f, g = 0.f, j = 0.f;
    sfpi::subvec_transp(hh, kk, dot, d, e, f, g, j);
    vec(0) = hh + kk;
    vec(1) = dot + d;
    _llk_math_eltwise_sfpu_done_();
}

sfpi_inline vFloat inverse_rms(vFloat sum) {
    return ckernel::sfpu::_calculate_sqrt_body_<false, true>(sum * (1.f / width) + 1.e-20f);
}

#if RAPIDTT_ENGRAM_FUSED
// The moments in one pass, in the order ((((0 + s0) + s1) + s2) + s3) + s4.
template<bool first>
inline void moments_fused() {
    _llk_math_eltwise_sfpu_start_(0);
    vFloat hh = 0.f, kk = 0.f, dot = 0.f;
#pragma GCC unroll 32
    for (uint32_t i = 0; i < vectors; ++i) {
        const vFloat h = vec(i), k = vec(vectors + i);
        hh = h * h + hh;
        kk = k * k + kk;
        dot = (h * k) * vFloat(vec(aux + i)) + dot;
    }
    vFloat d = 0.f, e = 0.f, f = 0.f, g = 0.f, j = 0.f;
    sfpi::subvec_transp(hh, kk, dot, d, e, f, g, j);
    const vFloat ev = hh + kk;
    const vFloat od = dot + d;
    if constexpr (first) {
        vec(0) = vFloat(0.f) + ev;
        vec(1) = vFloat(0.f) + od;
    } else {
        vec(0) = vFloat(vec(acc_off + 0u)) + ev;
        vec(1) = vFloat(vec(acc_off + 1u)) + od;
    }
    _llk_math_eltwise_sfpu_done_();
}

inline void signed_root_fused() {
    _llk_math_eltwise_sfpu_start_(0);
    vFloat sum = vFloat(vec(0)) + vFloat(vec(1));
#pragma GCC unroll 3
    for (int offset = 4; offset; offset /= 2) {
        vFloat t = sum;
#pragma GCC unroll 4
        for (int i = 0; i < offset; ++i) t = sfpi::subvec_shflror1(t);
        sum += t;
    }
    vFloat hh = sum, kk = sum, dot = sum, d = sum;
    vFloat e = 0.f, f = 0.f, g = 0.f, j = 0.f;
    sfpi::subvec_transp(hh, kk, dot, d, e, f, g, j);
    vec(aux) = hh;
    vec(aux + 1u) = kk;
    vec(aux + 2u) = dot;
    vec(aux) = inverse_rms(vec(aux));
    const vFloat inv_k = inverse_rms(vec(aux + 1u));
    const vFloat corr = (vFloat(vec(aux + 2u)) * vFloat(vec(aux))) * inv_k;
    const vFloat scaled = sfpi::max(sfpi::abs(corr) * 0.013975424859373685f, 1.e-6f);
    const vFloat mag = ckernel::sfpu::_calculate_sqrt_body_<false, false>(scaled);
    vec(0) = sfpi::copysgn(mag, corr);
    _llk_math_eltwise_sfpu_done_();
}

inline void gate_sigmoid_fused() {
    _llk_math_eltwise_sfpu_start_(0);
    const vFloat logit = vec(0);
    vec(0) = ckernel::sfpu::_sfpu_sigmoid_<true>(sfpi::clamp(logit, -80.f, 80.f));
    _llk_math_eltwise_sfpu_done_();
}

inline void residual_fused() {
    _llk_math_eltwise_sfpu_start_(0);
    const vFloat gate = vec(aux);
#pragma GCC unroll 32
    for (uint32_t i = 0; i < vectors; ++i) vec(i) = gate * vFloat(vec(vectors + i)) + vFloat(vec(i));
    _llk_math_eltwise_sfpu_done_();
}
#else
inline void signed_root() {
    _llk_math_eltwise_sfpu_start_(0);
    vFloat even = 0.f, odd = 0.f;
#pragma GCC unroll 5
    for (uint32_t i = 0; i < stripes; ++i) {
        even += vFloat(vec(aux + 2u * i));
        odd += vFloat(vec(aux + 2u * i + 1u));
    }
    vFloat sum = even + odd;
#pragma GCC unroll 3
    for (int offset = 4; offset; offset /= 2) {
        vFloat t = sum;
#pragma GCC unroll 4
        for (int i = 0; i < offset; ++i) t = sfpi::subvec_shflror1(t);
        sum += t;
    }
    vFloat hh = sum, kk = sum, dot = sum, d = sum;
    vFloat e = 0.f, f = 0.f, g = 0.f, j = 0.f;
    sfpi::subvec_transp(hh, kk, dot, d, e, f, g, j);
    vec(aux) = hh;
    vec(aux + 1u) = kk;
    vec(aux + 2u) = dot;
    vec(aux) = inverse_rms(vec(aux));
    const vFloat inv_k = inverse_rms(vec(aux + 1u));
    const vFloat corr = (vFloat(vec(aux + 2u)) * vFloat(vec(aux))) * inv_k;
    const vFloat scaled = sfpi::max(sfpi::abs(corr) * 0.013975424859373685f, 1.e-6f);
    const vFloat mag = ckernel::sfpu::_calculate_sqrt_body_<false, false>(scaled);
    vec(aux) = sfpi::copysgn(mag, corr);
    _llk_math_eltwise_sfpu_done_();
}

inline void residual() {
    _llk_math_eltwise_sfpu_start_(0);
    const vFloat logit = vec(aux);
    const vFloat gate = ckernel::sfpu::_sfpu_sigmoid_<true>(sfpi::clamp(logit, -80.f, 80.f));
#pragma GCC unroll 32
    for (uint32_t i = 0; i < vectors; ++i) vec(i) = gate * vFloat(vec(vectors + i)) + vFloat(vec(i));
    _llk_math_eltwise_sfpu_done_();
}
#endif
}  // namespace engram_gates
#endif

void kernel_main() {
    using namespace engram_gates;
#if RAPIDTT_ENGRAM_FUSED
    const uint32_t cnt = get_arg_val<uint32_t>(0);
    const uint32_t lo  = get_arg_val<uint32_t>(1);
    if (!cnt) return;
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    cb_wait_front(2, streams * stripes);

    auto run_stream = [&](uint32_t s) {
        cb_wait_front(0, stripes);
        cb_wait_front(1, stripes);
        for (uint32_t p = 0u; p < stripes; ++p) {
            if (p > 0u) cb_wait_front(4, 1);
            tile_regs_acquire();
            copy_tile(0, p, 0);
            copy_tile(1, p, 1);
            copy_tile(2, s * stripes + p, 2);
            if (p > 0u) {
                copy_tile(4, 0, 3);
                cb_pop_front(4, 1);
            }
            if (p == 0u) {
                MATH((engram_gates::moments_fused<true>()));
            } else {
                MATH((engram_gates::moments_fused<false>()));
            }
            if (p == stripes - 1u) {
                rsqrt_tile_init();
                MATH((engram_gates::signed_root_fused()));
                sigmoid_tile_init();
                MATH((engram_gates::gate_sigmoid_fused()));
            }
            tile_regs_commit();
            cb_reserve_back(4, 1);
            tile_regs_wait();
            pack_tile(0, 4);
            tile_regs_release();
            cb_push_back(4, 1);
        }
        cb_pop_front(1, stripes);
        cb_wait_front(4, 1);
        cb_reserve_back(16, stripes);
        for (uint32_t p = 0u; p < stripes; ++p) {
            tile_regs_acquire();
            copy_tile(0, p, 0);
            copy_tile(3, p, 1);
            copy_tile(4, 0, 2);
            MATH((engram_gates::residual_fused()));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, 16);
            tile_regs_release();
        }
        cb_push_back(16, stripes);
        cb_pop_front(0, stripes);
        cb_pop_front(4, 1);
    };

    for (uint32_t idx = 0u; idx < cnt; ++idx) {
        cb_wait_front(3, stripes);
        if constexpr (row_mode) {
            for (uint32_t s = 0u; s < streams; ++s) run_stream(s);
        } else {
            run_stream((lo + idx) % streams);
        }
        cb_pop_front(3, stripes);
    }
    cb_pop_front(2, streams * stripes);
#else
    const uint32_t tasks = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    if constexpr (!update) mul_binary_tile_init();
    for (uint32_t task = 0; task < tasks; ++task) {
        cb_wait_front(0, inputs);
#ifdef RAPIDTT_DUAL_NOC
        cb_wait_front(1, inputs);
#endif
        tile_regs_acquire();
        for (uint32_t i = 0; i < inputs; ++i) copy_tile(0, i, i);
        cb_pop_front(0, inputs);
#ifdef RAPIDTT_DUAL_NOC
        cb_pop_front(1, inputs);
#endif
        if constexpr (update) {
            rsqrt_tile_init();
            MATH((engram_gates::signed_root()));
            sigmoid_tile_init();
            MATH((engram_gates::residual()));
        } else {
            MATH((engram_gates::moments()));
        }
        tile_regs_commit();
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
#endif
}
