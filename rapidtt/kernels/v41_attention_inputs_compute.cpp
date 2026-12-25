#include "v41_rope_sfpu.hpp"
#include "api/compute/eltwise_unary/rsqrt.h"
#ifdef RAPIDTT_KVFMT
#include "v41_kv_formats.hpp"
#endif

#ifndef RAPIDTT_PREP_BATCH
#define RAPIDTT_PREP_BATCH 0
#endif

#ifdef TRISC_MATH
namespace dsa_row {
// Reduce four subvectors and then their eight lanes. Pairing distances 4,
// 2, 1 give the same sum in every lane without a scalar read or broadcast.
sfpi_inline sfpi::vFloat reduce_all(sfpi::vFloat x) {
    sfpi::vFloat b = x, c = x, d = x;
    sfpi::vFloat e = 0.f, f = 0.f, g = 0.f, h = 0.f;
    sfpi::subvec_transp(x, b, c, d, e, f, g, h);
    x = (x+b)+(c+d);
#pragma GCC unroll 3
    for (int offset = 4; offset; offset /= 2) {
        sfpi::vFloat t = x;
#pragma GCC unroll 4
        for (int i = 0; i < offset; ++i) t = sfpi::subvec_shflror1(t);
        x += t;
    }
    return x;
}

template<uint32_t width>
sfpi_inline void normalize() {
    constexpr uint32_t vectors = width/32;
    constexpr bool kv = width == head;
    // deepseek41.attention.layer_norm_rms_epsilon, for both K/V and Q_a.
    constexpr float epsilon = 1.e-20f;
    sfpi::vFloat even = 0.f, odd = 0.f;
#pragma GCC unroll 20
    for (uint32_t i = 0; i < vectors; i += 2) {
        const sfpi::vFloat a = load(data+i), b = load(data+i+1);
        even = a*a+even;
        odd = b*b+odd;
    }
    const sfpi::vFloat mean_eps = reduce_all(even+odd)*(1.f/width)+epsilon;
    const sfpi::vFloat inv = ckernel::sfpu::_calculate_sqrt_body_<false, true>(mean_eps);
    if constexpr (!kv) {
        store(2, inv);
        store(3, inv);
    }
    if constexpr (kv || RAPIDTT_DSA_QR) {
#pragma GCC unroll 40
        for (uint32_t i = 0; i < vectors; ++i)
            store(data+i, (load(data+i)*inv)*load(data+vectors+i));
    }
    if constexpr (kv) rotate_tail<false>();
}

inline void prepare(bool kv) {
    _llk_math_eltwise_sfpu_start_(0);
    if (kv) normalize<head>();
    else normalize<rank>();
#ifdef RAPIDTT_KVFMT
    // kv_formats: the window keeps model.py's act_quant(kv, 32, "ue8m0") values,
    // FP8 E4M3 with a power-of-two scale per 32, stored dequantized (FP32).
    if (kv) kv_formats::mx_bands<true>(data, head/64, 96);
#endif
    _llk_math_eltwise_sfpu_done_();
}

#if RAPIDTT_PREP_BATCH
// Batched paired (q, kv) SFPU helpers with identical FP32 reduction & rounding order.
// Input DST tiles 0..1 hold: [phase (0..3) | q_x (4..43) | kv_x (44..59)].
// Hoisted gamma loaded into DST tile 2 (vectors 64..): kvnorm (64..79) or qnorm (64..103).
inline void prepare_batch_fused_wf() {
    constexpr float epsilon = 1.e-20f;
    _llk_math_eltwise_sfpu_start_(0);
    // 1. Q_a RMSNorm inverse RMS (vectors 4..43) -> DST vectors 2..3 (coeffs).
    {
        sfpi::vFloat even = 0.f, odd = 0.f;
#pragma GCC unroll 20
        for (uint32_t i = 0; i < rank/32; i += 2) {
            const sfpi::vFloat a = load(data+i), b = load(data+i+1);
            even = a*a+even;
            odd = b*b+odd;
        }
        const sfpi::vFloat mean_eps = reduce_all(even+odd)*(1.f/rank)+epsilon;
        const sfpi::vFloat inv_q = ckernel::sfpu::_calculate_sqrt_body_<false, true>(mean_eps);
        store(2, inv_q);
        store(3, inv_q);
    }
    // 2. KV RMSNorm (vectors 44..59) * kvnorm (64..79) -> DST vectors 4..19, rotate tail, kv_formats.
    {
        constexpr uint32_t kv_in = data + rank/32;  // vector 44
        sfpi::vFloat even = 0.f, odd = 0.f;
#pragma GCC unroll 8
        for (uint32_t i = 0; i < head/32; i += 2) {
            const sfpi::vFloat a = load(kv_in+i), b = load(kv_in+i+1);
            even = a*a+even;
            odd = b*b+odd;
        }
        const sfpi::vFloat mean_eps = reduce_all(even+odd)*(1.f/head)+epsilon;
        const sfpi::vFloat inv_kv = ckernel::sfpu::_calculate_sqrt_body_<false, true>(mean_eps);
#pragma GCC unroll 16
        for (uint32_t i = 0; i < head/32; ++i)
            store(data+i, (load(kv_in+i)*inv_kv)*load(64+i));
        rotate_tail<false>();
#ifdef RAPIDTT_KVFMT
        kv_formats::mx_bands<true>(data, head/64, 96);
#endif
    }
    _llk_math_eltwise_sfpu_done_();
}

inline void prepare_batch_q_lookup() {
    constexpr float epsilon = 1.e-20f;
    _llk_math_eltwise_sfpu_start_(0);
    sfpi::vFloat even = 0.f, odd = 0.f;
#pragma GCC unroll 20
    for (uint32_t i = 0; i < rank/32; i += 2) {
        const sfpi::vFloat a = load(data+i), b = load(data+i+1);
        even = a*a+even;
        odd = b*b+odd;
    }
    const sfpi::vFloat mean_eps = reduce_all(even+odd)*(1.f/rank)+epsilon;
    const sfpi::vFloat inv = ckernel::sfpu::_calculate_sqrt_body_<false, true>(mean_eps);
    store(2, inv);
    store(3, inv);
#pragma GCC unroll 40
    for (uint32_t i = 0; i < rank/32; ++i)
        store(data+i, (load(data+i)*inv)*load(64+i));
    _llk_math_eltwise_sfpu_done_();
}

inline void prepare_batch_kv_only() {
    constexpr float epsilon = 1.e-20f;
    constexpr uint32_t kv_in = data + rank/32;  // vector 44
    _llk_math_eltwise_sfpu_start_(0);
    sfpi::vFloat even = 0.f, odd = 0.f;
#pragma GCC unroll 8
    for (uint32_t i = 0; i < head/32; i += 2) {
        const sfpi::vFloat a = load(kv_in+i), b = load(kv_in+i+1);
        even = a*a+even;
        odd = b*b+odd;
    }
    const sfpi::vFloat mean_eps = reduce_all(even+odd)*(1.f/head)+epsilon;
    const sfpi::vFloat inv_kv = ckernel::sfpu::_calculate_sqrt_body_<false, true>(mean_eps);
#pragma GCC unroll 16
    for (uint32_t i = 0; i < head/32; ++i)
        store(data+i, (load(kv_in+i)*inv_kv)*load(64+i));
    rotate_tail<false>();
#ifdef RAPIDTT_KVFMT
    kv_formats::mx_bands<true>(data, head/64, 96);
#endif
    _llk_math_eltwise_sfpu_done_();
}
#endif
} // namespace dsa_row
#endif

void kernel_main() {
    const uint32_t tasks = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    rsqrt_tile_init();
#if RAPIDTT_PREP_BATCH
    if (!tasks) return;
    constexpr uint32_t norm_tiles = 1 + 2*RAPIDTT_DSA_QR;
    cb_wait_front(10, norm_tiles);
    for (uint32_t task = 0; task < tasks; ++task) {
        cb_wait_front(0, 2);
#if RAPIDTT_DSA_QR
        // Pass 1: Q_a norm + qr (tiles 0..1 -> CB16 tiles 0..1)
        tile_regs_acquire();
        copy_tile(0, 0, 0);
        copy_tile(0, 1, 1);
        copy_tile(10, 1, 2);
        copy_tile(10, 2, 3);
        MATH((dsa_row::prepare_batch_q_lookup()));
        tile_regs_commit();
        cb_reserve_back(16, 3);
        tile_regs_wait();
        pack_tile(0, 16);
        pack_tile(1, 16);
        tile_regs_release();
        // Pass 2: KV norm + rotate + kv_formats (tile 0 -> CB16 tile 2)
        tile_regs_acquire();
        copy_tile(0, 0, 0);
        copy_tile(0, 1, 1);
        copy_tile(10, 0, 2);
        cb_pop_front(0, 2);
        MATH((dsa_row::prepare_batch_kv_only()));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 3);
#else
        // Q_a with its norm, and K and V with norm, rotation and format, in one pass: one tile.
        tile_regs_acquire();
        copy_tile(0, 0, 0);
        copy_tile(0, 1, 1);
        copy_tile(10, 0, 2);
        cb_pop_front(0, 2);
        MATH((dsa_row::prepare_batch_fused_wf()));
        tile_regs_commit();
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
#endif
    }
    cb_pop_front(10, norm_tiles);
#else
    constexpr uint32_t inputs = 2+RAPIDTT_DSA_QR, outputs = 1+RAPIDTT_DSA_QR;
    for (uint32_t task = 0; task < tasks; ++task) {
        cb_wait_front(9, 1);
        [[maybe_unused]] const bool kv = read_tile_value(9, 0, 0);
        cb_pop_front(9, 1);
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
        MATH((dsa_row::prepare(kv)));
        tile_regs_commit();
        cb_reserve_back(16, outputs);
        tile_regs_wait();
        for (uint32_t i = 0; i < outputs; ++i) pack_tile(i, 16);
        tile_regs_release();
        cb_push_back(16, outputs);
    }
#endif
}
