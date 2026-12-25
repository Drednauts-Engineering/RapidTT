#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/experimental/topk_xl.h"

#ifdef TRISC_MATH
namespace {
using sfpi::vInt;

// Canonicalize before reduction. A NaN, including the retired marker's
// bit pattern, is a legitimate -inf score here, never a retired block.
sfpi_inline vInt normalized(vInt bits) {
    const vInt magnitude = bits & 0x7fffffff;
    v_if (magnitude == 0) { bits = 0; }
    v_endif;
    v_if (magnitude > 0x7f800000) { bits = 0xff800000u; }
    v_endif;
    return bits;
}

// Compare the original FP32 bits in sign-magnitude order, as in TopK-XL.
sfpi_inline vInt larger(vInt x, vInt y) {
    return sfpi::as<vInt>(sfpi::max(sfpi::as<sfpi::vSMag>(x), sfpi::as<sfpi::vSMag>(y)));
}

inline void block_max(uint32_t left) {
    _llk_math_eltwise_sfpu_start_(0);
    const int last = (left-1)/8;
    for (int strip = 0; strip < 2048/64; ++strip) {
        // One 4x16 strip, even and odd columns in consecutive vectors.
        // Right rotations by 1 then 2 leave the two independent maxima in
        // instances 3 and 7 of each row, i.e. columns 6 and 14.
        const vInt even = sfpi::dst_reg[2*strip].mode<sfpi::DataLayout::I32>();
        const vInt odd = sfpi::dst_reg[2*strip+1].mode<sfpi::DataLayout::I32>();
        vInt peak = larger(normalized(even), normalized(odd));
        peak = larger(peak, sfpi::subvec_shflror1(peak));
        peak = larger(peak, sfpi::subvec_shflror1(sfpi::subvec_shflror1(peak)));
        // The only potentially partial block is pinned, so masking after
        // reduction discards every invisible score, even stale NaN padding.
        if (last < strip*8+8) {
            const vInt block = sfpi::vConstTileId >> 3;
            v_if (block == last-strip*8) { peak = vInt(0x7f800000u); }
            v_endif;
            v_if (block > last-strip*8) { peak = vInt(0xff800000u); }
            v_endif;
        }
        sfpi::dst_reg[2*strip].mode<sfpi::DataLayout::I32>() = peak;
    }
    _llk_math_eltwise_sfpu_done_();
}

inline void order_and_pin(uint32_t left) {
    _llk_math_eltwise_sfpu_start_(0);
    const vInt even = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
    const vInt odd = sfpi::dst_reg[1].mode<sfpi::DataLayout::I32>();
    vInt reverse = 0;
    v_if (even > odd) { reverse = 2047; }
    v_endif;
    sfpi::dst_reg[64].mode<sfpi::DataLayout::I32>() = reverse;
    // If 2048 older blocks also score +inf, stable selection returns their
    // earliest 2048 IDs. Replace the last with the pinned block. Otherwise
    // it is already last. No clamping or collision with FLT_MAX is needed.
    const vInt latest((left-1)/8);
    const vInt lane = sfpi::vConstTileId;
    const vInt end = reverse + lane;
    v_if (end == 2047) { sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = latest; }
    v_endif;
    v_if (end == 62) { sfpi::dst_reg[63].mode<sfpi::DataLayout::I32>() = latest; }
    v_endif;
    _llk_math_eltwise_sfpu_done_();
}
} // namespace
#endif

void kernel_main() {
    constexpr bool sort_ids = RAPIDTT_BLOCK_SORT;
    constexpr uint32_t out_tiles = sort_ids ? 4 : 2;
    compute_kernel_hw_startup(0, 16);
    const uint32_t tasks = get_arg_val<uint32_t>(0);
    for (uint32_t task = 0; task < tasks; ++task) {
        cb_wait_front(9, 1);
        const uint32_t left = read_tile_value(9, 0, 0);
        cb_pop_front(9, 1);
        if (!left) continue;
        cb_wait_front(0, 2);
        copy_init(0);
        tile_regs_acquire();
        copy_tile(0, 0, 0);
        copy_tile(0, 1, 1);
        cb_pop_front(0, 2);
        if constexpr (sort_ids) {
            topk_xl_init<2048>();
            topk_xl_local_sort<2048>(0, false);
            MATH((order_and_pin(left)));
        } else {
            MATH((_llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>()));
            MATH((block_max(left)));
        }
        tile_regs_commit();
        cb_reserve_back(16, out_tiles);
        tile_regs_wait();
        pack_tile(0, 16);
        pack_tile(1, 16);
        if constexpr (sort_ids) pack_tile(2, 16);
        tile_regs_release();
        cb_push_back(16, out_tiles);
    }
}
