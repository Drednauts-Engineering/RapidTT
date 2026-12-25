// The gates of 512 rows in one launch: the products, their sums in groups of 16, 16 and 8, and the function of the gates.
//   Phase 1: the products of this core's part (6 at most) and of a second one (1 at most), as tiles in CB16.
//   Phase 2: for one or two groups the sum of 16+16+8 tiles (CB8/CB9 -> CB18), and the gates from it (CB10 -> CB19).
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "v41_chunk_streams.hpp"

#if defined(TRISC_MATH)
namespace nhc_fold {
// Exact bit-identical 40-split fold over 5x8-split pages (stride=2 for <=4 rows, stride=4 for 5..6 rows).
// Each 4-row block occupies two 4x8 SFPU vectors (cols 0..7 and 8..15), so stride=4 avoids cross-split mixing.
// Preserves exact hcfold::fold association: ((((s0+...+s15)) + (s16+...+s31)) + (s32+...+s39)).
inline void fold_8(uint32_t page, uint32_t stride) {
    using namespace rows_sfpu;
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t j = 0; j < stride; ++j) {
        if (page == 0u) {
            vFloat a = load(32u + j);
            for (uint32_t i = 1u; i < 8u; ++i) a += load(32u + j + i * stride);
            store(j, a);
        } else if (page == 1u) {
            vFloat a = load(j);
            for (uint32_t i = 0u; i < 8u; ++i) a += load(32u + j + i * stride);
            store(j, a);
        } else if (page == 2u) {
            vFloat b = load(32u + j);
            for (uint32_t i = 1u; i < 8u; ++i) b += load(32u + j + i * stride);
            store(8u + j, b);
        } else if (page == 3u) {
            vFloat b = load(8u + j);
            for (uint32_t i = 0u; i < 8u; ++i) b += load(32u + j + i * stride);
            store(j, b + load(j));
        } else {
            vFloat c = load(32u + j);
            for (uint32_t i = 1u; i < 8u; ++i) c += load(32u + j + i * stride);
            store(j, c + load(j));
        }
    }
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace nhc_fold
#endif

void kernel_main() {
    constexpr uint32_t cb_x0 = 0, cb_x1 = 4, cb_w = 1, cb_wd = 5, cb_t = 3;
    constexpr uint32_t cb_out_o = 16, tiles = 16, max_batch = 6;
    constexpr uint32_t cb_out_e = 16;  // Pack all Phase-1 tiles sequentially into L1 cb16
    constexpr uint32_t cb_f0 = 8, cb_f1 = 9, cb_sk = 10, cb_fout = 18, cb_gout = 19;
    const uint32_t j1 = get_arg_val<uint32_t>(0);
    const uint32_t j2 = get_arg_val<uint32_t>(1);
    const uint32_t r_cnt = get_arg_val<uint32_t>(2);
    if (!j1 && !j2 && !r_cnt) return;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_t, cb_w, cb_out_o);

    if (j1) {
        bool w_ready = false;
        for (uint32_t j0 = 0; j0 < j1; j0 += max_batch) {
            const uint32_t cnt = (j1 - j0 < max_batch) ? (j1 - j0) : max_batch;
            const uint32_t cnt_e = (cnt + 1u) >> 1;
            const uint32_t cnt_o = cnt >> 1;

            reconfig_data_format_srca(cb_x0);
            pack_reconfig_data_format(cb_t);
            fast_tilize_init_with_dt(cb_x0, tiles, cb_t);
            for (uint32_t e = 0; e < cnt_e; ++e) {
                cb_wait_front(cb_x0, tiles);
                cb_reserve_back(cb_t, tiles);
                fast_tilize_block(cb_x0, tiles, cb_t, 0, 0);
                cb_push_back(cb_t, tiles);
                cb_pop_front(cb_x0, tiles);
            }
            fast_tilize_uninit(cb_x0, cb_t, tiles);

            if (cnt_o) {
                fast_tilize_init_with_dt(cb_x1, tiles, cb_t);
                for (uint32_t o = 0; o < cnt_o; ++o) {
                    cb_wait_front(cb_x1, tiles);
                    cb_reserve_back(cb_t, tiles);
                    fast_tilize_block(cb_x1, tiles, cb_t, 0, 0);
                    cb_push_back(cb_t, tiles);
                    cb_pop_front(cb_x1, tiles);
                }
                fast_tilize_uninit(cb_x1, cb_t, tiles);
            }

            if (!w_ready) {
                cb_wait_front(cb_w, tiles);
                w_ready = true;
            }
            reconfig_data_format(cb_w, cb_t);
            pack_reconfig_data_format(cb_out_e);
            matmul_block_init<true>(cb_t, cb_w, 1, 1, 1, tiles);
            for (uint32_t e = 0; e < cnt_e; ++e) {
                cb_wait_front(cb_t, tiles);
                tile_regs_acquire();
                matmul_block_k<true>(cb_t, cb_w, 0, 0, 0, 1, 1, 1, tiles, tiles, 1);
                tile_regs_commit();
                cb_pop_front(cb_t, tiles);
                cb_reserve_back(cb_out_e, 1);
                tile_regs_wait();
                pack_tile(0, cb_out_e);
                tile_regs_release();
                cb_push_back(cb_out_e, 1);
            }
            for (uint32_t o = 0; o < cnt_o; ++o) {
                cb_wait_front(cb_t, tiles);
                tile_regs_acquire();
                matmul_block_k<true>(cb_t, cb_w, 0, 0, 0, 1, 1, 1, tiles, tiles, 1);
                tile_regs_commit();
                cb_pop_front(cb_t, tiles);
                cb_reserve_back(cb_out_o, 1);
                tile_regs_wait();
                pack_tile(0, cb_out_o);
                tile_regs_release();
                cb_push_back(cb_out_o, 1);
            }
        }
        if (w_ready) cb_pop_front(cb_w, tiles);
    }

    if (j2) {
        reconfig_data_format_srca(cb_x0);
        pack_reconfig_data_format(cb_t);
        fast_tilize_init_with_dt(cb_x0, tiles, cb_t);
        cb_wait_front(cb_x0, tiles);
        cb_reserve_back(cb_t, tiles);
        fast_tilize_block(cb_x0, tiles, cb_t, 0, 0);
        cb_push_back(cb_t, tiles);
        cb_pop_front(cb_x0, tiles);
        fast_tilize_uninit(cb_x0, cb_t, tiles);

        cb_wait_front(cb_wd, tiles);
        reconfig_data_format(cb_wd, cb_t);
        pack_reconfig_data_format(cb_out_e);
        matmul_block_init<true>(cb_t, cb_wd, 1, 1, 1, tiles);
        cb_wait_front(cb_t, tiles);
        tile_regs_acquire();
        matmul_block_k<true>(cb_t, cb_wd, 0, 0, 0, 1, 1, 1, tiles, tiles, 1);
        tile_regs_commit();
        cb_pop_front(cb_t, tiles);
        cb_pop_front(cb_wd, tiles);
        cb_reserve_back(cb_out_e, 1);
        tile_regs_wait();
        pack_tile(0, cb_out_e);
        tile_regs_release();
        cb_push_back(cb_out_e, 1);
    }

    if (r_cnt) {
        constexpr uint32_t fold_pages = 5;
        const uint32_t stride = (r_cnt <= 4u) ? 2u : 4u;
        compute_kernel_hw_startup(cb_f0, cb_fout);
        copy_init(cb_f0);
        mul_binary_tile_init();
        for (uint32_t side = 0; side < 2u; ++side) {
            const uint32_t cb_in = side ? cb_f1 : cb_f0;
            cb_wait_front(cb_in, fold_pages);
            tile_regs_acquire();
            for (uint32_t i = 0; i < fold_pages; ++i) {
                copy_tile(cb_in, i, 1);
                MATH((nhc_fold::fold_8(i, stride)));
            }
            tile_regs_commit();
            cb_pop_front(cb_in, fold_pages);
            cb_reserve_back(cb_fout, 1);
            tile_regs_wait();
            pack_tile(0, cb_fout);
            tile_regs_release();
            cb_push_back(cb_fout, 1);
        }
        for (uint32_t rr = 0; rr < r_cnt; ++rr) {
            cb_wait_front(cb_sk, 1);
            tile_regs_acquire();
            copy_tile(cb_sk, 0, 0);
            cb_pop_front(cb_sk, 1);
            rsqrt_tile_init();
            MATH((rows_sfpu::hc::affine()));
            sigmoid_tile_init();
            MATH((rows_sfpu::hc::activate()));
            tile_regs_commit();
            cb_reserve_back(cb_gout, 1);
            tile_regs_wait();
            pack_tile(0, cb_gout);
            tile_regs_release();
            cb_push_back(cb_gout, 1);
        }
    }
}
