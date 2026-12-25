// The router of 1,024 rows: the products, and their sums over five parts of K.
// - cb_x has room for two times four tiles.
// - The products of all groups come one after the other, into CB10 (g0), CB13 (g1) and CB16 (g2).
// - Behind the last one cb_ht and cb_lt are freed, which are the room of cb_fold (CB11, 64 KiB) and cb_uout (CB12, 16 KiB), and the last group is handed on.
//   Then all cores sum at the same time, (((s0+s1)+s2)+s3)+s4, and pack rows of 256 B.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tilize.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"

namespace chunk_router {
constexpr uint32_t cb_x = 0, cb_hi = 1, cb_lo = 2, cb_w = 3, cb_st = 4, cb_ht = 5, cb_lt = 6;
constexpr uint32_t cb_ar = 7, cb_at = 8, cb_sig = 9, cb_g0 = 10, cb_fold = 11, cb_uout = 12, cb_g1 = 13, cb_g2 = 16;
#ifdef TRISC_MATH
using sfpi::vFloat;
sfpi_inline vFloat load(uint32_t i) { return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>(); }
sfpi_inline void store(uint32_t i, vFloat x) { sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = x; }

sfpi_inline vFloat sum_lanes(vFloat x) {
#pragma GCC unroll 3
    for (int offset = 4; offset; offset /= 2) {
        vFloat other = x;
#pragma GCC unroll 4
        for (int i = 0; i < offset; ++i) other = sfpi::subvec_shflror1(other);
        x += other;
    }
    return x;
}

sfpi_inline vFloat sum_rows(vFloat a) {
    vFloat b = a, c = a, d = a;
    vFloat e = 0.f, f = 0.f, g = 0.f, h = 0.f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    return (a + b) + (c + d);
}

inline void split() {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 1
    for (uint32_t j = 0; j < 4u; ++j) {
        vFloat bad = 0.f;
#pragma GCC unroll 8
        for (uint32_t v = 0; v < 8u; ++v) {
            const uint32_t i = 8u * j + v;
            const vFloat x = load(i);
            v_if (!sfpi::is_finite(x)) { bad += 1.f; }
            v_endif;
            const sfpi::vUInt u = sfpi::as<sfpi::vUInt>(x);
            const vFloat hi = sfpi::as<vFloat>((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
            store(32 + i, hi);
            store(64 + i, x - hi);
        }
        store(96 + j, sum_rows(sum_lanes(bad)));
    }
    _llk_math_eltwise_sfpu_done_();
}

// Exact FP32 order: DEST[0] = ((DEST[0] + DEST[1]) + DEST[2]) + DEST[3], 4-way interleaved.
inline void fold_add4_0() {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 4
    for (uint32_t i = 0; i < 32u; i += 4u) {
        vFloat a0 = load(i), a1 = load(i + 1u), a2 = load(i + 2u), a3 = load(i + 3u);
        a0 += load(32u + i); a1 += load(33u + i); a2 += load(34u + i); a3 += load(35u + i);
        a0 += load(64u + i); a1 += load(65u + i); a2 += load(66u + i); a3 += load(67u + i);
        a0 += load(96u + i); a1 += load(97u + i); a2 += load(98u + i); a3 += load(99u + i);
        store(i, a0); store(i + 1u, a1); store(i + 2u, a2); store(i + 3u, a3);
    }
    _llk_math_eltwise_sfpu_done_();
}

// DEST[0] = DEST[0] + DEST[1]
inline void fold_add2_01() {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 4
    for (uint32_t i = 0; i < 32u; i += 4u) {
        vFloat a0 = load(i), a1 = load(i + 1u), a2 = load(i + 2u), a3 = load(i + 3u);
        a0 += load(32u + i); a1 += load(33u + i); a2 += load(34u + i); a3 += load(35u + i);
        store(i, a0); store(i + 1u, a1); store(i + 2u, a2); store(i + 3u, a3);
    }
    _llk_math_eltwise_sfpu_done_();
}

// DEST[1] = (DEST[1] + DEST[2]) + DEST[3]
inline void fold_add3_1() {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 4
    for (uint32_t i = 0; i < 32u; i += 4u) {
        vFloat a0 = load(32u + i), a1 = load(33u + i), a2 = load(34u + i), a3 = load(35u + i);
        a0 += load(64u + i); a1 += load(65u + i); a2 += load(66u + i); a3 += load(67u + i);
        a0 += load(96u + i); a1 += load(97u + i); a2 += load(98u + i); a3 += load(99u + i);
        store(32u + i, a0); store(33u + i, a1); store(34u + i, a2); store(35u + i, a3);
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif
}  // namespace chunk_router

void kernel_main() {
    using namespace chunk_router;
    const uint32_t jobs = get_arg_val<uint32_t>(0);
    const uint32_t w_id = get_arg_val<uint32_t>(1);
    const uint32_t my_split = w_id / 22u;
    const uint32_t row_in_split = (w_id % 22u) / 11u;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_ht, cb_w, cb_g2);
    bool w_waited = false;

    auto run_matmul = [&](uint32_t g, uint32_t nh, uint32_t w_col_off, uint32_t out_cb, bool pop_ht_lt) {
        const uint32_t ntiles = 2u * nh;
        tile_regs_acquire();
        {
            const uint32_t wbase = g * 128u + w_col_off;
            if (nh == 2u) {
                for (uint32_t j = 0; j < 32u; ++j) {
                    matmul_block_k<true>(cb_ht, cb_w, j, wbase + 4u * j, 0, 1, 4, 1, 32, 1, 0);
                    matmul_block_k<true>(cb_lt, cb_w, j, wbase + 4u * j, 0, 1, 4, 1, 32, 1, 0);
                }
            } else {
                for (uint32_t j = 0; j < 32u; ++j) {
                    matmul_block_k<true>(cb_ht, cb_w, j, wbase + 4u * j, 0, 1, 2, 1, 32, 1, 0);
                    matmul_block_k<true>(cb_lt, cb_w, j, wbase + 4u * j, 0, 1, 2, 1, 32, 1, 0);
                }
            }
        }
        tile_regs_commit();
        // Pop cb_ht/cb_lt before pushing the last group CB so Writer knows CB5/CB6 are 100% free.
        if (pop_ht_lt) {
            cb_pop_front(cb_ht, 32);
            cb_pop_front(cb_lt, 32);
        }
        cb_reserve_back(out_cb, 4);
        tile_regs_wait();
        for (uint32_t n = 0; n < ntiles; ++n) pack_tile<true>(n, out_cb, n);
        tile_regs_release();
        cb_push_back(out_cb, 4);
    };

    auto run_owner_fold = [&](uint32_t my_cb, uint32_t nh) {
        auto copy_split_tile = [&](uint32_t s, uint32_t tile_idx, uint32_t dst_tile) {
            if (s == my_split) {
                copy_tile(my_cb, tile_idx, dst_tile);
            } else {
                const uint32_t r = (s < my_split) ? s : (s - 1u);
                copy_tile(cb_fold, r * 4u + tile_idx, dst_tile);
            }
        };
        reconfig_data_format_srca(cb_fold);
        copy_init(cb_fold);
        pack_reconfig_data_format(cb_uout);
        pack_untilize_dest_init<2>(cb_uout);
        cb_wait_front(cb_fold, 16);
        for (uint32_t h = 0; h < nh; ++h) {
            tile_regs_acquire();
            // Tile k=0: DEST[0] = (((s0 + s1) + s2) + s3) + s4
            copy_split_tile(0u, 2u * h, 0u);
            copy_split_tile(1u, 2u * h, 1u);
            copy_split_tile(2u, 2u * h, 2u);
            copy_split_tile(3u, 2u * h, 3u);
            MATH((fold_add4_0()));
            copy_split_tile(4u, 2u * h, 1u);
            MATH((fold_add2_01()));
            // Tile k=1: DEST[1] = (((s0 + s1) + s2) + s3) + s4
            copy_split_tile(0u, 2u * h + 1u, 1u);
            copy_split_tile(1u, 2u * h + 1u, 2u);
            copy_split_tile(2u, 2u * h + 1u, 3u);
            MATH((fold_add3_1()));
            copy_split_tile(3u, 2u * h + 1u, 2u);
            copy_split_tile(4u, 2u * h + 1u, 3u);
            MATH((fold_add3_1()));
            if (h + 1u == nh) cb_pop_front(cb_fold, 16);
            tile_regs_commit();
            cb_reserve_back(cb_uout, 2);
            tile_regs_wait();
            pack_untilize_dest<2>(cb_uout, 1);
            tile_regs_release();
            cb_push_back(cb_uout, 2);
        }
        pack_untilize_uninit(cb_uout);
    };

    for (uint32_t job = 0; job < jobs; ++job) {
        cb_reserve_back(cb_ht, 32);
        cb_reserve_back(cb_lt, 32);
        const uint32_t q_start = (job == 0u) ? 0u : (row_in_split * 2u);
        const uint32_t q_end   = (job == 0u) ? 4u : (q_start + 2u);
        for (uint32_t q = q_start; q < q_end; ++q) {
            if (q > q_start) cb_reserve_back(cb_at, 8);
            reconfig_data_format_srca(cb_x);
            copy_init(cb_x);
            pack_reconfig_data_format(cb_hi);
            cb_reserve_back(cb_hi, 8);
            cb_reserve_back(cb_lo, 8);
            cb_reserve_back(cb_ar, 8);
            for (uint32_t qh = 0; qh < 2u; ++qh) {
                cb_wait_front(cb_x, 4);
                for (uint32_t ti = 0; ti < 4u; ++ti) {
                    const uint32_t t = qh * 4u + ti;
                    tile_regs_acquire();
                    copy_tile(cb_x, ti, 0);
                    MATH((split()));
                    tile_regs_commit();
                    cb_reserve_back(cb_st, 1);
                    tile_regs_wait();
                    pack_tile<true>(0, cb_ar, t);
                    pack_tile<true>(1, cb_hi, t);
                    pack_tile<true>(2, cb_lo, t);
                    pack_tile(3, cb_st);
                    tile_regs_release();
                    cb_push_back(cb_st, 1);
                }
                cb_pop_front(cb_x, 4);
            }
            cb_push_back(cb_hi, 8);
            cb_push_back(cb_lo, 8);
            cb_push_back(cb_ar, 8);

            cb_wait_front(cb_hi, 8);
            cb_wait_front(cb_lo, 8);
            cb_wait_front(cb_ar, 8);
            pack_reconfig_data_format(cb_ht);
            fast_tilize_init_with_dt(cb_hi, 8, cb_ht);
            fast_tilize_block(cb_hi, 8, cb_ht, 0, 8u * q);
            cb_pop_front(cb_hi, 8);
            fast_tilize_block(cb_lo, 8, cb_lt, 0, 8u * q);
            cb_pop_front(cb_lo, 8);
            cb_reserve_back(cb_at, 8);
            fast_tilize_block(cb_ar, 8, cb_at, 0, 0);
            cb_push_back(cb_at, 8);
            cb_pop_front(cb_ar, 8);
            fast_tilize_uninit(cb_hi, cb_ht, 8);
        }
        // Alias fence: wait for writer to pop last cb_at before matmul writes cb_g2 (CB16).
        cb_reserve_back(cb_at, 8);
        if (job == 1u) {
            cb_wait_front(cb_sig, 1);
            cb_pop_front(cb_sig, 1);
        }
        cb_push_back(cb_ht, 32);
        cb_push_back(cb_lt, 32);
        cb_wait_front(cb_ht, 32);
        cb_wait_front(cb_lt, 32);
        if (!w_waited) {
            cb_wait_front(cb_w, 384);
            w_waited = true;
        }

        reconfig_data_format(cb_w, cb_ht);
        pack_reconfig_data_format(cb_g2);
        matmul_block_init<true>(cb_ht, cb_w, 1, 4, 1, 32);
        if (job == 0u) {
            run_matmul(0u, 2u, 0u, cb_g0, false);
            run_matmul(1u, 2u, 0u, cb_g1, false);
            run_matmul(2u, 2u, 0u, cb_g2, true);
            if (my_split == 0u)      run_owner_fold(cb_g0, 2u);
            else if (my_split == 1u) run_owner_fold(cb_g1, 2u);
            else if (my_split == 2u) run_owner_fold(cb_g2, 2u);
        } else if (row_in_split == 0u) {
            run_matmul(0u, 2u, 0u, cb_g0, false);
            matmul_block_init<true>(cb_ht, cb_w, 1, 2, 1, 32);
            run_matmul(1u, 1u, 0u, cb_g1, true);
            if (my_split == 3u)      run_owner_fold(cb_g0, 2u);
            else if (my_split == 4u) run_owner_fold(cb_g1, 1u);
        } else {
            run_matmul(2u, 2u, 0u, cb_g2, false);
            matmul_block_init<true>(cb_ht, cb_w, 1, 2, 1, 32);
            run_matmul(1u, 1u, 2u, cb_g1, true);
            if (my_split == 3u)      run_owner_fold(cb_g2, 2u);
            else if (my_split == 4u) run_owner_fold(cb_g1, 1u);
        }
        // Alias fence: Writer pops cb_g0/g1/g2 only after sending all peers & draining cb_uout.
        if (job + 1u < jobs) {
            cb_reserve_back(cb_g0, 4);
            cb_reserve_back(cb_g1, 4);
            cb_reserve_back(cb_g2, 4);
        }
    }
    if (w_waited) cb_pop_front(cb_w, 384);
}
