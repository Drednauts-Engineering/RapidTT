// The features of the target for the draft model: the sum of their three parts, the norm, and BF16.
// Pass 1: 5 tiles s = (p37 + p38) + p39 -> CB1, and the sum of their squares -> inv = rsqrt(sq/5120 + 1e-20) in CB2.
// Pass 2: 5 tiles (s * inv) * gamma, rounded to the nearest even -> BF16 in CB16.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/rsqrt.h"

#ifdef TRISC_MATH
namespace feat {
using sfpi::vFloat;
using sfpi::vUInt;

sfpi_inline vFloat load(uint32_t i) { return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>(); }
sfpi_inline void store(uint32_t i, vFloat x) { sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = x; }

template <int steps>
sfpi_inline vFloat rotate(vFloat x) {
#pragma GCC unroll 4
    for (int i = 0; i < steps; ++i) x = sfpi::subvec_shflror1(x);
    return x;
}

sfpi_inline vFloat reduce_all(vFloat a) {
    vFloat b = a, c = a, d = a;
    vFloat e = 0.f, f = 0.f, g = 0.f, h = 0.f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    vFloat x = (a + b) + (c + d);
    x += rotate<4>(x);
    x += rotate<2>(x);
    return x + rotate<1>(x);
}

sfpi_inline vFloat rne(vFloat x) {
    const vUInt bits = sfpi::as<vUInt>(x);
    vUInt rounded = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    v_if (!sfpi::is_finite(x)) { rounded = bits & 0xffff0000u; }
    v_endif;
    return sfpi::as<vFloat>(rounded);
}

inline void sum_and_sq(bool first, bool last) {
    _llk_math_eltwise_sfpu_start_(0);
    vFloat even = 0.f, odd = 0.f;
#pragma GCC unroll 16
    for (uint32_t i = 0; i < 32u; i += 2u) {
        const vFloat s0 = (load(i) + load(32u + i)) + load(64u + i);
        const vFloat s1 = (load(i + 1u) + load(33u + i)) + load(65u + i);
        store(i, s0);
        store(i + 1u, s1);
        even = s0 * s0 + even;
        odd = s1 * s1 + odd;
    }
    vFloat acc = even + odd;
    if (!first) acc += load(96u);
    if (last) {
        const vFloat sq = reduce_all(acc);
        acc = ckernel::sfpu::_calculate_sqrt_body_<false, true>(sq * (1.f / 5120.f) + 1.e-20f);
    }
    store(96u, acc);
    _llk_math_eltwise_sfpu_done_();
}

inline void norm_and_rne() {
    _llk_math_eltwise_sfpu_start_(0);
    const vFloat inv = load(64u);
#pragma GCC unroll 16
    for (uint32_t i = 0; i < 32u; ++i) {
        store(i, rne((load(i) * inv) * load(32u + i)));
    }
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace feat
#endif

void kernel_main() {
    const uint32_t batch = get_common_arg_val<uint32_t>(0);
    const uint32_t gx = get_common_arg_val<uint32_t>(1);
    const uint32_t row = get_absolute_logical_y() * gx + get_absolute_logical_x();
    if (row >= batch) return;

    constexpr uint32_t tiles = 5u;
    compute_kernel_hw_startup(0, 1);
    copy_init(0);
    rsqrt_tile_init();

    // Pass 1: sum parts 37+38+39 into L1 CB1 and accumulate sq -> inv in CB2.
    for (uint32_t t = 0; t < tiles; ++t) {
        cb_wait_front(0, 3);
        if (t > 0) cb_wait_front(2, 1);
        tile_regs_acquire();
        copy_tile(0, 0, 0);
        copy_tile(0, 1, 1);
        copy_tile(0, 2, 2);
        if (t > 0) {
            copy_tile(2, 0, 3);
            cb_pop_front(2, 1);
        }
        cb_pop_front(0, 3);
        MATH((feat::sum_and_sq(t == 0, t == tiles - 1u)));
        tile_regs_commit();
        cb_reserve_back(1, 1);
        cb_reserve_back(2, 1);
        tile_regs_wait();
        pack_tile(0, 1);
        pack_tile(3, 2);
        tile_regs_release();
        cb_push_back(1, 1);
        cb_push_back(2, 1);
    }

    // Switch packer from FP32 (CB1/CB2) to BF16 (CB16) for Pass 2.
    pack_reconfig_data_format(1, 16);

    // Pass 2: normalize s[t] * inv * gamma[t], round-to-nearest-even, pack BF16 to CB16.
    cb_wait_front(2, 1);
    for (uint32_t t = 0; t < tiles; ++t) {
        cb_wait_front(1, 1);
        cb_wait_front(0, 1);
        tile_regs_acquire();
        copy_tile(1, 0, 0);
        copy_tile(0, 0, 1);
        copy_tile(2, 0, 2);
        cb_pop_front(1, 1);
        cb_pop_front(0, 1);
        if (t == tiles - 1u) cb_pop_front(2, 1);
        MATH((feat::norm_and_rne()));
        tile_regs_commit();
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
}
