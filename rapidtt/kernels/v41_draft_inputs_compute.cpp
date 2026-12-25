// The norms and rotations before the attention of the draft model, with the arithmetic of attention_inputs.
#define RAPIDTT_DSA_QR 0
#include "v41_rope_sfpu.hpp"
#include "api/compute/eltwise_unary/rsqrt.h"

#ifdef TRISC_MATH
namespace dsa_row {
sfpi_inline sfpi::vFloat reduce_all(sfpi::vFloat x) {
    sfpi::vFloat b = x, c = x, d = x;
    sfpi::vFloat e = 0.f, f = 0.f, g = 0.f, h = 0.f;
    sfpi::subvec_transp(x, b, c, d, e, f, g, h);
    x = (x + b) + (c + d);
#pragma GCC unroll 3
    for (int offset = 4; offset; offset /= 2) {
        sfpi::vFloat t = x;
#pragma GCC unroll 4
        for (int i = 0; i < offset; ++i) t = sfpi::subvec_shflror1(t);
        x += t;
    }
    return x;
}

template <uint32_t width>
sfpi_inline void normalize() {
    constexpr uint32_t vectors = width / 32u;
    constexpr bool kv = width == head;
    constexpr float epsilon = 1.e-20f;
    sfpi::vFloat even = 0.f, odd = 0.f;
#pragma GCC unroll 20
    for (uint32_t i = 0; i < vectors; i += 2u) {
        const sfpi::vFloat a = load(data + i), b = load(data + i + 1u);
        even = a * a + even;
        odd = b * b + odd;
    }
    const sfpi::vFloat mean_eps = reduce_all(even + odd) * (1.f / width) + epsilon;
    const sfpi::vFloat inv = ckernel::sfpu::_calculate_sqrt_body_<false, true>(mean_eps);
    if constexpr (!kv) {
        store(2, inv);
        store(3, inv);
    }
    if constexpr (kv) {
#pragma GCC unroll 16
        for (uint32_t i = 0; i < vectors; ++i)
            store(data + i, (load(data + i) * inv) * load(data + vectors + i));
        rotate_tail<false>();
    }
}

inline void prepare(bool kv) {
    _llk_math_eltwise_sfpu_start_(0);
    if (kv) normalize<head>();
    else normalize<rank>();
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace dsa_row
#endif

void kernel_main() {
#ifdef DRAFT_PREP_SEED
    const uint32_t batch = get_common_arg_val<uint32_t>(0);
    const uint32_t gx = get_common_arg_val<uint32_t>(1);
    const uint32_t idx = get_absolute_logical_y() * gx + get_absolute_logical_x();
    if (idx >= 3u * batch) return;
    constexpr bool kv = true;
#else
    [[maybe_unused]] const bool kv = (get_absolute_logical_y() == 3u);
#endif
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    rsqrt_tile_init();
    cb_wait_front(0, 2);
    tile_regs_acquire();
    copy_tile(0, 0, 0);
    copy_tile(0, 1, 1);
    cb_pop_front(0, 2);
    MATH((dsa_row::prepare(kv)));
    tile_regs_commit();
    cb_reserve_back(16, 1);
    tile_regs_wait();
    pack_tile(0, 16);
    tile_regs_release();
    cb_push_back(16, 1);
}
