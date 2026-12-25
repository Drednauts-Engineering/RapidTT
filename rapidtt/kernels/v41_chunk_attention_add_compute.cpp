// The attention into the streams of 512 rows, and the input of the experts, with the arithmetic of chunk_hyper_streams and hyper_gates:
// 1. The tiles of the scales are made once per launch and stay (CB7, 8 tiles). The streams' input (CB6, 8 tiles for a row) and the sums (CB1, 2 tiles for a
//    row) have room for two rows.
// 2. CB2 has two rows of 20 tiles. One pass over a row gives the sums of the squares and counts what is not finite.
#include "v41_chunk_compute_fence.hpp"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_api.h"
#include "v41_chunk_streams.hpp"

namespace {
constexpr uint32_t cb_in = 0, cb_sums = 1, cb_row = 2, cb_x_in = 6, cb_gamma_t = 7;
constexpr uint32_t cb_out = 16, cb_bf = 17, cb_x = 18, cb_act = 19, cb_sq = 20, cb_inv = 21;
#ifdef ROWS_FFN
constexpr uint32_t in_tiles = 4, meta = 4048 % 1024;
#else
constexpr uint32_t in_tiles = 2;
#endif

#ifdef TRISC_MATH
// Bit-identical to rows_sfpu::norm::normalize(): partials at DST vectors 0..39 -> inv stored at vector 0.
inline void norm_calc_inv() {
    using namespace rows_sfpu;
    _llk_math_eltwise_sfpu_start_(0);
    vFloat even = 0.f, odd = 0.f;
#pragma GCC unroll 20
    for (uint32_t i = 0; i < 40; i += 2) {
        even += load(i);
        odd += load(i + 1);
    }
    const vFloat sq = sum_lanes(sum_rows(even + odd));
    const vFloat inv = ckernel::sfpu::_calculate_sqrt_body_<false, true>(sq * (1.f / 5120.f) + 1.e-20f);
    store(0, inv);
    _llk_math_eltwise_sfpu_done_();
}

// Apply cached inv (DST tile 2 = vector 64) to 2 strips:
//   DST tile 0: [x_0 (0..9) | x_1 (10..19)]
//   DST tile 1: [gamma_0 (32..41) | gamma_1 (42..51)]
// Outputs: DST tile 0 [0..9] = (x_0 * inv) * gamma_0; DST tile 1 [0..9] = (x_1 * inv) * gamma_1.
inline void norm_apply2_split() {
    using namespace rows_sfpu;
    _llk_math_eltwise_sfpu_start_(0);
    const vFloat inv = load(64);
#pragma GCC unroll 10
    for (uint32_t i = 0; i < 10; ++i) store(i, (load(i) * inv) * load(32 + i));
#pragma GCC unroll 10
    for (uint32_t i = 0; i < 10; ++i) store(32 + i, (load(10 + i) * inv) * load(42 + i));
    _llk_math_eltwise_sfpu_done_();
}
#endif
}  // namespace

void kernel_main() {
    const uint32_t rows = get_arg_val<uint32_t>(0);
    if (!rows) return;
    compute_kernel_hw_startup(cb_in, cb_out);
    reconfig_data_format_srca(cb_in);
    copy_init(cb_in);
    pack_reconfig_data_format(cb_out);

    cb_wait_front(cb_gamma_t, 8);
    for (uint32_t row = 0; row < rows; ++row) {
        // 1. Residual (+ EP fold) + collapse (+ squares partials) per 320-column strip.
        mul_binary_tile_init();
#ifdef ROWS_FFN
        constexpr uint32_t count = SUMS_RCN_CONST_COUNT;
#endif
        for (uint32_t s = 0; s < 16; ++s) {
            cb_wait_front(cb_in, in_tiles);
            tile_regs_acquire();
            for (uint32_t i = 0; i < in_tiles; ++i) copy_tile(cb_in, i, i);
            cb_pop_front(cb_in, in_tiles);
#ifdef ROWS_FFN
            MATH((rows_sfpu::rcf::fold(count)));
            MATH((rows_sfpu::rcf::run()));
#else
            MATH((rows_sfpu::rc::run()));
#endif
            tile_regs_commit();
            cb_reserve_back(cb_out, 2);
            cb_reserve_back(cb_bf, 2);
            tile_regs_wait();
            if ((s & 1u) == 0u) {
                pack_tile(2, cb_out);
                pack_tile(3, cb_out);
                pack_reconfig_data_format(cb_out, cb_bf);
                pack_tile(2, cb_bf);
                pack_tile(3, cb_bf);
            } else {
                pack_tile(2, cb_bf);
                pack_tile(3, cb_bf);
                pack_reconfig_data_format(cb_bf, cb_out);
                pack_tile(2, cb_out);
                pack_tile(3, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, 2);
            cb_push_back(cb_bf, 2);
        }

        // 2. RMS normalization: all 2 sum tiles + all 8 x_in tiles + resident gamma_t are ready at once.
        rsqrt_tile_init();
        cb_wait_front(cb_sums, 2);
        tile_regs_acquire();
        copy_tile(cb_sums, 0, 0);
        copy_tile(cb_sums, 1, 1);
        MATH((norm_calc_inv()));
        cb_pop_front(cb_sums, 2);
        tile_regs_commit();
        cb_reserve_back(cb_inv, 1);
        tile_regs_wait();
        pack_tile(0, cb_inv);
        tile_regs_release();
        cb_push_back(cb_inv, 1);

        cb_wait_front(cb_inv, 1);
        cb_wait_front(cb_x_in, 8);
        for (uint32_t p = 0; p < 8; ++p) {
            tile_regs_acquire();
            copy_tile(cb_x_in, p, 0);
            copy_tile(cb_gamma_t, p, 1);
            copy_tile(cb_inv, 0, 2);
            MATH((norm_apply2_split()));
            tile_regs_commit();
            cb_reserve_back(cb_x, 2);
#ifdef ROWS_FFN
            cb_reserve_back(cb_act, 2);
#endif
            tile_regs_wait();
#ifdef ROWS_FFN
            if ((p & 1u) == 0u) {
                pack_tile(0, cb_x);
                pack_tile(1, cb_x);
                pack_reconfig_data_format(cb_x, cb_act);
                pack_tile(0, cb_act);
                pack_tile(1, cb_act);
            } else {
                pack_tile(0, cb_act);
                pack_tile(1, cb_act);
                pack_reconfig_data_format(cb_act, cb_x);
                pack_tile(0, cb_x);
                pack_tile(1, cb_x);
            }
#else
            pack_tile(0, cb_x);
            pack_tile(1, cb_x);
#endif
            tile_regs_release();
            cb_push_back(cb_x, 2);
#ifdef ROWS_FFN
            cb_push_back(cb_act, 2);
#endif
        }
        cb_pop_front(cb_x_in, 8);
        cb_pop_front(cb_inv, 1);

        // 3. The sums of the squares for the gates, and what is not finite, over all 20 tiles of cb_row.
        cb_wait_front(cb_row, 20);
        tile_regs_acquire();
        for (uint32_t t = 0; t < 20; ++t) {
            copy_tile(cb_row, t, 1);
            MATH((rows_sfpu::hc::squares_nonfinite(t == 0, t == 19)));
        }
        cb_pop_front(cb_row, 20);
        tile_regs_commit();
        cb_reserve_back(cb_sq, 1);
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
        cb_push_back(cb_sq, 1);
    }
    cb_pop_front(cb_gamma_t, 8);
}
