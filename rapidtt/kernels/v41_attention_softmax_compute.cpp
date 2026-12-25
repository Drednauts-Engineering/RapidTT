#include "v41_attention_softmax.hpp"

void kernel_main() {
    constexpr uint32_t pages = 1 + RAPIDTT_TILED_CHUNKS/8;
    static_assert(pages <= 4);
    const uint32_t tasks = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    MATH((_llk_math_eltwise_unary_sfpu_init_<SfpuType::reciprocal>()));
    MATH((sfpu::sfpu_reciprocal_init<false>()));
    for (uint32_t task = 0; task < tasks; ++task) {
        cb_wait_front(9, 1);
        const uint32_t n = read_tile_value(9, 0, 0);
        cb_pop_front(9, 1);
        if (!n) continue;
        const uint32_t live = (n+31)/32;
        const uint32_t used = 1 + live/8;
        cb_wait_front(0, pages);
        cb_reserve_back(16, pages);
        tile_regs_acquire();
        for (uint32_t i = 0; i < used; ++i) copy_tile(0, i, i);
        cb_pop_front(0, pages);
        MATH((normalize(n, live)));
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < used; ++i) pack_tile(i, 16);
        tile_regs_release();
        cb_push_back(16, pages);
    }
}
