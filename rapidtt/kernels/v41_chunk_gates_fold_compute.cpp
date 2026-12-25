#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"

namespace {
#ifdef TRISC_MATH
using sfpi::vFloat;
sfpi_inline vFloat load(uint32_t i) { return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>(); }
sfpi_inline void store(uint32_t i, vFloat x) { sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = x; }

// The arithmetic of v41_fpu_products_compute.cpp.
inline void fold(uint32_t page) {
    _llk_math_eltwise_sfpu_start_(0);
    // 40 partials of 4x16 (16+16+8 per tile).
    constexpr uint32_t stride = 2;
#pragma GCC unroll 4
    for (uint32_t j = 0; j < stride; ++j) {
        vFloat a = load(32+j);
#pragma GCC unroll 4
        for (uint32_t i = 1; i < (page == 2 ? 8u : 16u); ++i)
            a += load(32+j+i*stride);
        if (page) a += load(j);
        store(j, a);
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif
}

void kernel_main() {
    constexpr uint32_t pages=3;
    const uint32_t tasks=get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0,16);
    copy_init(0);
    mul_binary_tile_init();
    for (uint32_t t=0;t<tasks;++t) {
        cb_wait_front(0,pages);
        tile_regs_acquire();
        for (uint32_t i=0;i<pages;++i) {
            copy_tile(0,i,1);
            MATH((fold(i)));
        }
        tile_regs_commit();
        cb_pop_front(0,pages);
        cb_reserve_back(16,1);
        tile_regs_wait();
        pack_tile(0,16);
        tile_regs_release();
        cb_push_back(16,1);
    }
}
