#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "v41_expert_fold.hpp"

#ifdef TRISC_MATH
#include <limits>
namespace expert_fold {
using sfpi::vFloat;

sfpi_inline vFloat load(uint32_t i) {
    return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>();
}

// first: how many of the terms are of the first shard, if this rank has both. The others are added up as the other rank would.
inline void fold(uint32_t count, [[maybe_unused]] uint32_t first) {
    constexpr uint32_t vectors = lanes/32;
    constexpr float error = std::numeric_limits<float>::quiet_NaN();
    _llk_math_eltwise_sfpu_start_(0);
    if (count == missing) {
#pragma GCC unroll 4
        for (uint32_t i = 0; i < vectors; ++i)
            sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = error;
    } else {
#pragma GCC unroll 4
        for (uint32_t i = 0; i < vectors; ++i) {
            vFloat sum = 0.0f;
            // Match rapid_combine's two orders. The peer adds the head
            // to the folded tail, and copies a singleton including its sign.
            for (uint32_t k = owner ? 0 : 1; k < (both ? first : count); ++k) sum += load(k*vectors+i);
            if constexpr (both) {
                if (first < count) {
                    vFloat tail = 0.0f;
                    for (uint32_t k = first+1; k < count; ++k) tail += load(k*vectors+i);
                    const vFloat head = load(first*vectors+i);
                    sum += count == first+1 ? head : head+tail;
                }
            } else if constexpr (owner) {
                if constexpr (dual) sum += load((slots+1)*vectors+i);
            } else if (count) {
                const vFloat head = load(i);
                sum = count == 1 ? head : head+sum;
            }
            if constexpr (common) sum += load(slots*vectors+i);
            v_if (!sfpi::is_finite(sum)) { sum = error; }
            v_endif;
            sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = sum;
        }
    }
    _llk_math_eltwise_sfpu_done_();
}
} // namespace expert_fold
#endif

void kernel_main() {
    using namespace expert_fold;
    const uint32_t tasks = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    add_binary_tile_init();
    for (uint32_t t = 0; t < tasks; ++t) {
        cb_wait_front(0, tiles);
#ifdef RAPIDTT_COMBINE_DUAL
        cb_wait_front(1, tiles);
#endif
        const uint32_t count = read_tile_value(0, tiles-1, meta_at%1024);
        [[maybe_unused]] const uint32_t first = both ? read_tile_value(0, tiles-1, meta_at%1024+1) : 0;
        uint32_t mask = 0;
        if (count != missing) {
            if (count > 0) {
                const uint32_t last = (count*lanes - 1)/1024;
                mask |= (2u << last) - 1u;
            }
            if constexpr (common) {
                const uint32_t lo = (slots*lanes)/1024, hi = ((slots+1)*lanes - 1)/1024;
                mask |= ((2u << hi) - 1u) & ~((1u << lo) - 1u);
            }
            if constexpr (owner && dual) {
                const uint32_t lo = ((slots+1)*lanes)/1024, hi = ((slots+2)*lanes - 1)/1024;
                mask |= ((2u << hi) - 1u) & ~((1u << lo) - 1u);
            }
        }
        tile_regs_acquire();
        for (uint32_t j = 0; j < tiles; ++j)
            if (mask & (1u << j)) copy_tile(0, j, j);
        cb_pop_front(0, tiles);
#ifdef RAPIDTT_COMBINE_DUAL
        cb_pop_front(1, tiles);
#endif
        MATH((expert_fold::fold(count, first)));
        tile_regs_commit();
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
}
