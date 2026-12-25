#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"

#ifdef TRISC_MATH
#ifndef RAPIDTT_KVFMT
namespace {
using sfpi::vFloat;

sfpi_inline vFloat upper(vFloat x) {
    const sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(x) & 0xffff0000u;
    return sfpi::as<vFloat>(bits);
}

inline void split_key() {
    _llk_math_eltwise_sfpu_start_(0);
    // Keep the residual in FP32 until the subtraction. Mask both planes
    // before packing so a BF16 cast cannot round up either component.
#pragma GCC unroll 32
    for (uint32_t i = 0; i < 32; ++i) {
        const vFloat x = sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>();
        const vFloat hi = upper(x);
        sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = hi;
        sfpi::dst_reg[i+32].mode<sfpi::DataLayout::F32>() = upper(x-hi);
    }
    _llk_math_eltwise_sfpu_done_();
}
} // namespace
#endif
#endif

void kernel_main() {
    const uint32_t tasks = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
#ifndef RAPIDTT_KVFMT
    mul_binary_tile_init();
#endif
    for (uint32_t task = 0; task < tasks; ++task) {
        cb_wait_front(9, 1);
        const uint32_t page = read_tile_value(9, 0, 0);
        cb_pop_front(9, 1);
        if (!page) continue;
        cb_wait_front(0, 1);
#ifdef RAPIDTT_DUAL_NOC
        cb_wait_front(1, 1);
#endif
        tile_regs_acquire();
        copy_tile(0, 0, 0);
        cb_pop_front(0, 1);
#ifdef RAPIDTT_DUAL_NOC
        cb_pop_front(1, 1);
#endif
#ifdef RAPIDTT_KVFMT
        // kv_formats: the ring holds MXFP4 keys (E2M1 x 2^k per 32); the packer's BFP8_b
        // shared exponent per 16 represents them exactly, no hi/lo split.
        tile_regs_commit();
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
#else
        MATH((split_key()));
        tile_regs_commit();
        cb_reserve_back(16, 2);
        tile_regs_wait();
        pack_tile(0, 16);
        pack_tile(1, 16);
        tile_regs_release();
        cb_push_back(16, 2);
#endif
    }
}
