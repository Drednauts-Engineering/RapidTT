#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/experimental/topk_xl.h"

namespace {
#ifdef RAPIDTT_TREE_LEAF
constexpr uint32_t capacity = 2048;
#else
constexpr uint32_t capacity = RAPIDTT_ATTN_PREFIX, tiles = capacity/1024;
#endif
static_assert(capacity == 1024 || capacity == 2048);

#ifdef TRISC_MATH
using sfpi::vInt;
constexpr int vectors = capacity/32, groups = capacity/512, columns = 16/groups;

// Use SFPSWAP's sign-magnitude order also for the cutoff comparisons. No
// float subtraction (infinities, subnormals) or signed integer overflow.
sfpi_inline vInt larger(vInt x, vInt y) {
    return sfpi::as<vInt>(sfpi::max(sfpi::as<sfpi::vSMag>(x), sfpi::as<sfpi::vSMag>(y)));
}

template <int steps>
sfpi_inline vInt rotate(vInt x) {
#pragma GCC unroll 4
    for (int i = 0; i < steps; ++i) x = sfpi::subvec_shflror1(x);
    return x;
}

sfpi_inline vInt normalized(vInt bits) {
    const vInt magnitude = bits & 0x7fffffff;
    v_if (magnitude == 0) { bits = 0; }
    v_endif;
    v_if (magnitude > 0x7f800000) { bits = 0xff800000u; }
    v_endif;
    return bits;
}

inline void normalize(int visible) {
    _llk_math_eltwise_sfpu_start_(0);
    const vInt lowest(0xff800000u);
    // Two copies of the normalized words: sort one, keep one in ID order.
#pragma GCC unroll 2
    for (int i = 0; i < vectors; ++i) {
        vInt bits = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
        bits = normalized(bits);
        v_if (sfpi::vConstTileId >= visible - ((i/2)*64+i%2)) { bits = lowest; }
        v_endif;
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = bits;
        sfpi::dst_reg[vectors].mode<sfpi::DataLayout::I32>(ADDR_MOD_6) = bits;
    }
    _llk_math_eltwise_sfpu_done_();
}

sfpi_inline vInt broadcast_cutoff() {
    // Rank 511 from each end: row 0, col 16-columns (even) and the last
    // row, col columns-1 (odd). The larger is the 512th largest either way.
    vInt first = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
    vInt last = sfpi::dst_reg[vectors-1].mode<sfpi::DataLayout::I32>();
    v_if (sfpi::vConstTileId != 16-columns) { first = 0; }
    v_endif;
    v_if (sfpi::vConstTileId != 48+columns-2) { last = 0; }
    v_endif;
    // The two words occupy disjoint rows. Broadcast horizontally, then
    // transpose identical vectors to replicate each row across all four.
    vInt a = first | last;
    a |= rotate<4>(a);
    a |= rotate<2>(a);
    a |= rotate<1>(a);
    vInt b = a, c = a, d = a, e = a, f = a, g = a, h = a;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    return larger(a, d);
}

inline void prioritize() {
    _llk_math_eltwise_sfpu_start_(0);
    const vInt cutoff = broadcast_cutoff();
    const vInt lane = sfpi::vConstTileId;
#pragma GCC unroll 2
    for (int i = 0; i < vectors; ++i) {
        const vInt score = sfpi::dst_reg[vectors].mode<sfpi::DataLayout::I32>();
        const vInt peak = larger(score, cutoff);
        // Classes: above (11), equal (01), below (00). Earlier IDs win
        // within each class, so masked -inf tails lose even at cutoff -inf.
        vInt key = (static_cast<int>(capacity)-1 - ((i/2)*64+i%2)) - lane;
        v_if (peak == score) { key |= 0x1000; }
        v_endif;
        v_if (peak != cutoff) { key |= 0x2000; }
        v_endif;
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>(ADDR_MOD_6) = key;
    }
    _llk_math_eltwise_sfpu_done_();
}

// Every 4x8 vector contains the winning columns at one end. Folding the
// column groups with max replicates that group regardless of sort polarity.
template <int group>
sfpi_inline vInt winners() {
    vInt x = sfpi::dst_reg[group*16].mode<sfpi::DataLayout::I32>();
    x = larger(x, rotate<4>(x));
    if constexpr (groups == 4) x = larger(x, rotate<2>(x));
    return x;
}

// A zero mask preserves the raw winning scores or priority words.
template <int id_mask>
inline void fold() {
    _llk_math_eltwise_sfpu_start_(0);
    const vInt col = sfpi::vConstTileId & 14;
    // Fold groups of 32 rows into disjoint columns of a single half-tile.
    for (int i = 0; i < 16; ++i) {
        vInt packed = winners<0>();
        const vInt next = winners<1>();
        v_if (col >= columns) { packed = next; }
        v_endif;
        if constexpr (groups == 4) {
            const vInt third = winners<2>();
            v_if (col >= 2*columns) { packed = third; }
            v_endif;
            const vInt fourth = winners<3>();
            v_if (col >= 3*columns) { packed = fourth; }
            v_endif;
        }
        if constexpr (id_mask) packed = (~packed) & id_mask;
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>(ADDR_MOD_6) = packed;
    }
    _llk_math_eltwise_sfpu_done_();
}

inline void layout_mask() {
    _llk_math_eltwise_sfpu_start_(0);
    // Adjacent columns have strictly ordered IDs. Tell the writer which
    // endpoint starts the column-major permutation without a scalar compare.
    const vInt even = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
    const vInt odd = sfpi::dst_reg[1].mode<sfpi::DataLayout::I32>();
    vInt reverse = 0;
    v_if (even > odd) { reverse = 511; }
    v_endif;
    sfpi::dst_reg[16].mode<sfpi::DataLayout::I32>() = reverse;
    _llk_math_eltwise_sfpu_done_();
}
#endif
} // namespace

#ifndef RAPIDTT_TREE_LEAF
void kernel_main() {
    compute_kernel_hw_startup(0, 16);
    const uint32_t tasks = get_arg_val<uint32_t>(0);
    for (uint32_t task = 0; task < tasks; ++task) {
        cb_wait_front(9, 1);
        const uint32_t visible = read_tile_value(9, 0, 0);
        cb_pop_front(9, 1);
        if (visible <= 512) continue;

        cb_wait_front(0, tiles);
        copy_init(0);
        tile_regs_acquire();
        for (uint32_t i = 0; i < tiles; ++i) copy_tile(0, i, i);
        cb_pop_front(0, tiles);
        topk_xl_init<capacity>();
        MATH((normalize(visible)));
        topk_xl_local_sort<capacity>(0, false);
        MATH((prioritize()));
        topk_xl_local_sort<capacity>(0, false);
        MATH((fold<capacity-1>()));
        topk_xl_local_sort<512>(0, false);
        MATH((layout_mask()));
        tile_regs_commit();
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
}
#endif
