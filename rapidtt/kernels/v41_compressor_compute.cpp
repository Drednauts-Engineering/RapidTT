#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "v41_compressor.hpp"
#ifdef RAPIDTT_KVFMT
#include "api/compute/reconfig_data_format.h"
#include "v41_kv_formats.hpp"
#endif

#ifdef TRISC_MATH
namespace dsa_entry {
inline void blend_pair() {
    _llk_math_eltwise_sfpu_start_(0);
    constexpr uint32_t gate = 512/32, previous = 1024/32;
#pragma GCC unroll 1
    for (uint32_t i = 0; i < gate; ++i) {
        const vFloat diff = load(previous+gate+i)-load(gate+i);
        const vFloat p = ckernel::sfpu::_sfpu_sigmoid_<true>(sfpi::clamp(diff, -80.0f, 80.0f));
        store(i, p*load(previous+i)+(1.0f-p)*load(i));
    }
    _llk_math_eltwise_sfpu_done_();
}

template<int shift>
sfpi_inline vFloat add_rotated(vFloat x) {
    vFloat other = x;
#pragma GCC unroll 4
    for (int i = 0; i < shift; ++i) other = sfpi::subvec_shflror1(other);
    return x+other;
}

sfpi_inline vFloat horizontal_sum(vFloat a) {
    // SFPTRANSP maps four registers of four subvectors to four subvectors
    // of four registers. Duplicating the source broadcasts each 8-lane band.
    vFloat b = a, c = a, d = a;
    vFloat e = 0.0f, f = 0.0f, g = 0.0f, h = 0.0f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    const vFloat columns = (a+b)+(c+d);
    return add_rotated<1>(add_rotated<2>(add_rotated<4>(columns)));
}

constexpr bool norm_in_cb10 = (batched_panels != 0u) && (gated || !latent);
constexpr uint32_t gamma_vec = norm_in_cb10 ? (3u * 32u) : (gamma_at / 32u);

inline void normalize_rotate() {
    _llk_math_eltwise_sfpu_start_(0);
    constexpr uint32_t vectors = width/32;
    vFloat squares = 0.0f;
#pragma GCC unroll 16
    for (uint32_t i = 0; i < vectors; ++i) {
        const vFloat x = load(i);
        squares = squares+x*x;
    }
    const vFloat mean = horizontal_sum(squares)*(1.0f/width);
    const vFloat inv = ckernel::sfpu::_calculate_sqrt_body_<false, true>(mean+1.e-20f);
#pragma GCC unroll 16
    for (uint32_t i = 0; i < vectors; ++i) store(i, load(i)*inv*load(gamma_vec+i));
    rope(vectors-2, latent ? vectors : vectors-2);
#ifdef RAPIDTT_KVFMT
    // kv_formats: the official formats of model.py of the release. The cache row (dims 448..511
    // rotated into vectors 16/17) becomes an FP4/E4M3-16 record in DST tile 3;
    // an index key is quantized in place to MXFP4 (FP4, power-of-two scale/32).
    if constexpr (latent) {
        kv_formats::nvfp4_record([](uint32_t t) { return t < 7 ? 2*t : 16u; }, 96, 100);
    } else {
        kv_formats::mx_bands<false>(0, 2, 96);
    }
#endif
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace dsa_entry
#endif

void kernel_main() {
    using namespace dsa_entry;
    constexpr bool norm_in_cb10 = (batched_panels != 0u) && (gated || !latent);
    const uint32_t tasks = (batched_panels && gated) ? (get_arg_val<uint32_t>(0) * 2u) : get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    if constexpr (!gated) rsqrt_tile_init();
    if constexpr (norm_in_cb10) cb_wait_front(10, 1);
    for (uint32_t i = 0; i < tasks; ++i) {
        cb_wait_front(0, tiles);
        const bool merge = gated && read_tile_value(0, tiles-1, meta_at%1024);
        tile_regs_acquire();
        for (uint32_t t = 0; t < tiles; ++t) copy_tile(0, t, t);
        if constexpr (norm_in_cb10) copy_tile(10, 0, 3);
        cb_pop_front(0, tiles);
        if (merge) {
            sigmoid_tile_init();
            MATH((blend_pair()));
        }
        if constexpr (gated) rsqrt_tile_init();
        MATH((normalize_rotate()));
        tile_regs_commit();
        cb_reserve_back(16, 1);
#ifdef RAPIDTT_KVFMT
        if constexpr (latent) {
            cb_reserve_back(17, 1);
            cb_reserve_back(18, 1);
        }
#endif
        tile_regs_wait();
        pack_tile(0, 16);
#ifdef RAPIDTT_KVFMT
        if constexpr (latent) {
            pack_reconfig_data_format(16, 17);
            pack_tile(3, 17);
            pack_reconfig_data_format(17, 18);
            pack_tile(3, 18);
            pack_reconfig_data_format(18, 16);
            cb_push_back(17, 1);
            cb_push_back(18, 1);
        }
#endif
        tile_regs_release();
        cb_push_back(16, 1);
    }
    if constexpr (norm_in_cb10) cb_pop_front(10, 1);
}
