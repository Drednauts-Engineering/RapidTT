#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"

namespace {
constexpr uint32_t half_pages = 2;
#ifdef TRISC_MATH
using sfpi::vFloat;
sfpi_inline vFloat load(uint32_t i) { return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>(); }
sfpi_inline void store(uint32_t i, vFloat x) { sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = x; }

// The arithmetic of v41_fpu_products_compute.cpp.
inline void prepare() {
    _llk_math_eltwise_sfpu_start_(0);
    // Each group of four rows spans two even/odd vectors per face.
    // Keep separate row status: MFPU can turn a nonfinite input finite.
#pragma GCC unroll 2
    for (uint32_t half = 0; half < 2; ++half) {
        vFloat bad = 0.f;
#pragma GCC unroll 8
        for (uint32_t f = 0; f < 8*half_pages; ++f) {
#pragma GCC unroll 2
            for (uint32_t parity = 0; parity < 2; ++parity) {
                const uint32_t i = 4*f+2*half+parity;
                const vFloat x = load(i);
                v_if (!sfpi::is_finite(x)) { bad = 1.f; }
                v_endif;
            }
        }
#pragma GCC unroll 3
        for (int offset = 4; offset; offset /= 2) {
            vFloat other = bad;
#pragma GCC unroll 4
            for (int i = 0; i < offset; ++i) other = sfpi::subvec_shflror1(other);
            bad += other;
        }
        store(64+2*half, bad);
        store(65+2*half, bad);
    }
    _llk_math_eltwise_sfpu_done_();
}

#endif
}

void kernel_main() {
    constexpr uint32_t count=2;
    const uint32_t tasks=get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0,16);
    copy_init(0);
    mul_binary_tile_init();
    for (uint32_t t=0;t<tasks;++t) {
        cb_wait_front(0,count);
        tile_regs_acquire();
        for (uint32_t i=0;i<count;++i) copy_tile(0,i,i);
        cb_pop_front(0,count);
        MATH((prepare()));
        tile_regs_commit();
        cb_reserve_back(16,3);
        tile_regs_wait();
        for (uint32_t i=0;i<3;++i) pack_tile(i,16);
        tile_regs_release();
        cb_push_back(16,3);
    }
}
