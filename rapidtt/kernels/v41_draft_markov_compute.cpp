// The product and the best three of 640 columns in each step of the Markov chain (v41_draft_markov_io.cpp).
// CB0 (1x32 BF16 embedding) x CB1/CB4 (BFP4_B weights, HiFi2 with the phases 0 and 2) -> 20 contiguous 1x32 FP32 tiles in
// CB16. CB3 is the same memory as one UInt32 tile: with the logits in CB2 it gives the exact best three in CB17.
// With MARKOV_WINDOWS the core has more columns, and does this for 640 after 640 of them.
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "hifi2.hpp"

#ifndef MARKOV_RESIDENT
#define MARKOV_RESIDENT 0
#endif
#ifndef MARKOV_WINDOWS
#define MARKOV_WINDOWS 1
#endif

#ifdef TRISC_MATH
#include "sfpi.h"

namespace top2 {
using sfpi::vInt;
constexpr int poison = 0x7f800000;
constexpr int id_mask = (1 << 17) - 1;
constexpr int span = 640;
constexpr int vectors = span / 32;  // 20
static_assert(SAMPLE_PARTS * MARKOV_WINDOWS * span == SAMPLE_WIDTH && SAMPLE_WIDTH <= id_mask);
// Outputs occupy dst_reg[0..5]; scratch slots occupy [6..18] (after scan) and [22, 24] (live during scan).
constexpr int bids = 6;
constexpr int lane_s1 = 8, lane_i1 = 10;
constexpr int lane_s2 = 12, lane_i2 = 14;
constexpr int lane_s3 = 22, lane_i3 = 24;

sfpi_inline vInt load(int i) {
    return sfpi::dst_reg[i].mode<sfpi::DataLayout::I32>();
}

sfpi_inline void store(int i, vInt value) {
    sfpi::dst_reg[i].mode<sfpi::DataLayout::I32>() = value;
}

sfpi_inline vInt larger(vInt a, vInt b) {
    return sfpi::as<vInt>(sfpi::max(sfpi::as<sfpi::vSMag>(a), sfpi::as<sfpi::vSMag>(b)));
}

sfpi_inline vInt maximum(vInt x) {
    vInt b = x, c = x, d = x, e = 0, f = 0, g = 0, h = 0;
    sfpi::subvec_transp(x, b, c, d, e, f, g, h);
    x = larger(larger(x, b), larger(c, d));
#pragma GCC unroll 3
    for (int offset = 4; offset; offset /= 2) {
        vInt t = x;
#pragma GCC unroll 4
        for (int i = 0; i < offset; ++i) t = sfpi::subvec_shflror1(t);
        x = larger(x, t);
    }
    return x;
}

inline void scan(int base) {
    _llk_math_eltwise_sfpu_start_(0);
    vInt p1(0xff800000u), i1 = 0;
    vInt p2(0xff800000u), i2 = 0;
    // Keep 3rd-best in unused DST[22, 24] during the 20-vector scan to stay <= 7 SFPU LRegs.
    store(lane_s3, p1);
    store(lane_i3, i1);
#pragma GCC unroll 2
    for (int i = 0; i < vectors; ++i) {
        vInt x = load(i);
        x = sfpi::as<vInt>(sfpi::as<sfpi::vFloat>(x) + sfpi::as<sfpi::vFloat>(load(32 + i)));
        const vInt mag = x & 0x7fffffff;
        v_if (mag == 0) { x = 0; }
        v_endif;
        v_if (mag >= poison) { x = poison; }
        v_endif;
        const int cid = i / 2 * 64 + i % 2;
        vInt t = larger(p2, x);
        v_if (t != p2) {
            store(lane_s3, p2);
            store(lane_i3, i2);
            vInt t1 = larger(p1, x);
            v_if (t1 != p1) {
                p2 = p1;
                i2 = i1;
                p1 = t1;
                i1 = cid;
            } v_else {
                p2 = t;
                i2 = cid;
            }
            v_endif;
        } v_else {
            const vInt p3 = load(lane_s3);
            t = larger(p3, x);
            v_if (t != p3) {
                store(lane_s3, t);
                vInt c = cid;
                store(lane_i3, c);
            }
            v_endif;
        }
        v_endif;
    }
    const vInt lane = sfpi::vConstTileId;
    const vInt off = lane + base;
    store(lane_s1, p1);
    store(lane_i1, i1 + off);
    store(lane_s2, p2);
    store(lane_i2, i2 + off);
    store(lane_i3, load(lane_i3) + off);
    _llk_math_eltwise_sfpu_done_();
}

__attribute__((noinline)) void fold_scores(int dst_score) {
    _llk_math_eltwise_sfpu_start_(0);
    const vInt peak = maximum(load(lane_s1));
    vInt rank = (~load(lane_i1)) & id_mask;
    v_if (load(lane_s1) != peak) { rank = 0; }
    v_endif;
    store(bids, rank);
    store(dst_score, peak);
    _llk_math_eltwise_sfpu_done_();
}

__attribute__((noinline)) void fold_ids(int dst_id) {
    _llk_math_eltwise_sfpu_start_(0);
    const vInt rank = maximum(load(bids));
    const vInt id = (~rank) & id_mask;
    store(dst_id, id);
    _llk_math_eltwise_sfpu_done_();
}

__attribute__((noinline)) void promote_lane(int win_id_dst) {
    _llk_math_eltwise_sfpu_start_(0);
    const vInt win_id = load(win_id_dst);
    vInt s = load(lane_s1);
    vInt id = load(lane_i1);
    v_if (id == win_id) {
        s = load(lane_s2);
        id = load(lane_i2);
        store(lane_s2, load(lane_s3));
        store(lane_i2, load(lane_i3));
    }
    v_endif;
    store(lane_s1, s);
    store(lane_i1, id);
    _llk_math_eltwise_sfpu_done_();
}

inline void reduce(int base) {
    scan(base);
    fold_scores(0);
    fold_ids(1);
    promote_lane(1);
    fold_scores(2);
    fold_ids(3);
    promote_lane(3);
    fold_scores(4);
    fold_ids(5);
}
}  // namespace top2
#endif

void kernel_main() {
    const uint32_t idx = get_absolute_logical_y() * 11u + get_absolute_logical_x();
    const uint32_t part = idx - (idx > 6u ? 1u : 0u) - (idx > 12u ? 1u : 0u);
    if (part >= SAMPLE_PARTS) return;
    // Four stripes at once in DST[0..3], with the phases 0 and 2, for one step or for all five.
    constexpr uint32_t windows = MARKOV_WINDOWS, scans = MARKOV_PERSISTENT_STEPS * windows;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    matmul_init(0, 1, 1);
#if defined(TRISC_MATH) && RAPIDTT_BFP_PHASE == 2
    bfp_second_phase();
#endif
    for (uint32_t scan = 0; scan < scans; ++scan) {
        const uint32_t w = scan % windows;
        if (scan > 0) {
            reconfig_data_format_srca(2, 1);
            matmul_init(0, 1, 1);
#if defined(TRISC_MATH) && RAPIDTT_BFP_PHASE == 2
            bfp_second_phase();
#endif
            PACK((tensix_sync()));
            PACK((llk_pack_hw_configure<true>(16)));
            PACK((llk_pack_init(16)));
        }
        cb_wait_front(0, 8);
        for (uint32_t b = 0; b < 5u; ++b) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4u; ++j) {
#if MARKOV_RESIDENT
                const uint32_t stripe = w * 20u + b * 4u + j;
                const uint32_t w_off = stripe * 8u;
                if (scan < windows) {
                    cb_wait_front(1, (stripe + 1u) * 8u);
                    cb_wait_front(4, (stripe + 1u) * 8u);
                }
#pragma GCC unroll 4
                for (uint32_t k = 0; k < 8u; ++k) matmul_tiles(0, 1, k, w_off + k, j);
#else
                cb_wait_front(1, 8);
                cb_wait_front(4, 8);
#pragma GCC unroll 4
                for (uint32_t k = 0; k < 8u; ++k) matmul_tiles(0, 1, k, k, j);
                cb_pop_front(1, 8);
                cb_pop_front(4, 8);
#endif
            }
            tile_regs_commit();
            cb_reserve_back(16, 4);
            tile_regs_wait();
            for (uint32_t j = 0; j < 4u; ++j) pack_tile(j, 16);
            tile_regs_release();
            cb_push_back(16, 4);
        }
        if (w + 1u == windows) cb_pop_front(0, 8);

        // Phase 2: when all 20 tiles of the bias (CB 16 == CB 3) and the logits (CB 2) are there, the best three of them, with one bank of DST (UInt32,
        // UnpackToDestFp32, PACK CB 17).
        cb_wait_front(16, 20);
        cb_wait_front(2, 1);
        reconfig_data_format_srca(1, 2);
        copy_init(2);
        MATH((_llk_math_eltwise_unary_sfpu_init_<SfpuType::max>()));
        PACK((tensix_sync()));
        PACK((llk_pack_hw_configure<true>(17)));
        PACK((llk_pack_init(17)));

        tile_regs_acquire();
        copy_tile(2, 0, 0);
        copy_tile(3, 0, 1);
        cb_pop_front(2, 1);
        cb_pop_front(16, 20);
        MATH((top2::reduce(static_cast<int>((part * windows + w) * 640u + SAMPLE_OFFSET))));
        tile_regs_commit();
        cb_reserve_back(17, 1);
        tile_regs_wait();
        pack_tile(0, 17);
        tile_regs_release();
        cb_push_back(17, 1);
        if (scan + 1u < scans) {
            // Wrap 32-tile (4096B) CB 16 wr_ptr & rd_ptr (20 + 12 = 32 -> 0) to stay aligned with CB 3.
            cb_reserve_back(16, 12);
            cb_push_back(16, 12);
            cb_wait_front(16, 12);
            cb_pop_front(16, 12);
        }
    }
#if MARKOV_RESIDENT
    cb_pop_front(1, windows * 160u);
    cb_pop_front(4, windows * 160u);
#endif
}
