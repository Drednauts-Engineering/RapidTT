#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "v41_greedy.hpp"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace sample {
using sfpi::vInt;
constexpr int poison = 0x7f800000;
constexpr int id_mask = (1 << 17) - 1;
static_assert(width <= id_mask);
constexpr int lane_score = 2, lane_id = 4, bids = 6;

sfpi_inline vInt load(int i) {
    return sfpi::dst_reg[i].mode<sfpi::DataLayout::I32>();
}

sfpi_inline void store(int i, vInt value) {
    sfpi::dst_reg[i].mode<sfpi::DataLayout::I32>() = value;
}

// SFPSWAP orders all 32 sign-magnitude bits, including subnormals. Never
// subtract floats or squeeze a token ID into the low bits of the score.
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

// A vector visits the even or odd columns of four 16-word rows. During
// merge those columns hold score/ID pairs in ascending window order.
inline void scan(int base) {
    _llk_math_eltwise_sfpu_start_(0);
    constexpr int vectors = merge ? parts/32 : span/32;
    vInt peak(0xff800000u), id = 0;
#pragma GCC unroll 2
    for (int i = 0; i < vectors; ++i) {
        vInt x = load(merge ? 2*i : i);
        if constexpr (check) {
            peak = larger(peak, x & 0x7fffffff);
        } else {
            if constexpr (!merge) {
                const vInt mag = x & 0x7fffffff;
                v_if (mag == 0) { x = 0; }
                v_endif;
                v_if (mag >= poison) { x = poison; }
                v_endif;
            }
            const vInt next = larger(peak, x);
            v_if (next != peak) {
                if constexpr (merge) id = load(2*i+1);
                else id = i/2*64 + i%2;
            }
            v_endif;
            peak = next;
        }
    }
    if constexpr (!merge && !check) {
        const vInt lane = sfpi::vConstTileId;
        id += lane + base;
    }
    store(lane_score, peak);
    if constexpr (!check) store(lane_id, id);
    _llk_math_eltwise_sfpu_done_();
}

// SFPTRANSP owns all eight registers. Keep lane winners in DEST across
// transposes, then let only lanes with the exact peak bid for lowest ID.
__attribute__((noinline)) void fold_scores() {
    _llk_math_eltwise_sfpu_start_(0);
    const vInt peak = maximum(load(lane_score));
    if constexpr (check && merge) {
        vInt bad = 0;
        v_if (peak >= poison) { bad = -1; }
        v_endif;
        v_if (sfpi::vConstTileId != 0) { bad = 0; }
        v_endif;
        store(0, bad);
    } else {
        if constexpr (!check) {
            vInt rank = (~load(lane_id)) & id_mask;
            v_if (load(lane_score) != peak) { rank = 0; }
            v_endif;
            store(bids, rank);
        }
        store(0, peak);
    }
    if constexpr (check) store(1, vInt(0));
    _llk_math_eltwise_sfpu_done_();
}

// Reduce the bids in their own SFPU pass. Keep the peak in vector 0
// for the poison decision; only the completed pair uses vectors 0/1.
__attribute__((noinline)) void fold_ids() {
    _llk_math_eltwise_sfpu_start_(0);
    const vInt rank = maximum(load(bids));
    vInt id = (~rank) & id_mask;
    if constexpr (merge) {
        v_if (load(0) == poison) { id = -1; }
        v_endif;
        store(0, id);
    }
    store(1, id);
    _llk_math_eltwise_sfpu_done_();
}

inline void reduce(int base) {
    scan(base);
    fold_scores();
    if constexpr (!check) fold_ids();
}
} // namespace sample
#endif

void kernel_main() {
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    MATH((_llk_math_eltwise_unary_sfpu_init_<SfpuType::max>()));
    const uint32_t tasks = get_arg_val<uint32_t>(0);
    for (uint32_t task = 0; task < tasks; ++task) {
        [[maybe_unused]] uint32_t base = 0;
        if constexpr (!sample::merge && !sample::check) {
            cb_wait_front(9, 1);
            base = read_tile_value(9, 0, 0);
            cb_pop_front(9, 1);
        }
        cb_wait_front(0, 1);
        tile_regs_acquire();
        copy_tile(0, 0, 0);
        cb_pop_front(0, 1);
        MATH((sample::reduce(base)));
        tile_regs_commit();
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
}
