#include "v41_rope_sfpu.hpp"

#ifdef TRISC_MATH
namespace dsa_row {
inline void rotate() {
    constexpr bool inverse = RAPIDTT_DSA_INVERSE;
    _llk_math_eltwise_sfpu_start_(0);
    if constexpr (!inverse) {
        const sfpi::vFloat inv = load(2);
#pragma GCC unroll 16
        for (uint32_t i = 0; i < head/32; ++i) store(data+i, load(data+i)*inv);
    }
    rotate_tail<inverse>();
    _llk_math_eltwise_sfpu_done_();
}
} // namespace dsa_row
#endif

#ifndef RAPIDTT_PANEL_TILES
void kernel_main() {
    const uint32_t tasks = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    mul_binary_tile_init();
    for (uint32_t task = 0; task < tasks; ++task) {
        cb_wait_front(0, 1);
        tile_regs_acquire();
        copy_tile(0, 0, 0);
        cb_pop_front(0, 1);
        MATH((dsa_row::rotate()));
        tile_regs_commit();
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
}
#endif
