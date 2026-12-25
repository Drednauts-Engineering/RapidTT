#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"

void kernel_main() {
    constexpr uint32_t depth = get_compile_time_arg_val(0);
    const uint32_t tasks = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    matmul_init(0, 1, RAPIDTT_TILED_QK);
    for (uint32_t task = 0; task < tasks; ++task) {
        cb_wait_front(9, 1);
        const uint32_t live = read_tile_value(9, 0, 0);
        cb_pop_front(9, 1);
        if (!live) continue;
        cb_wait_front(0, depth);
        cb_wait_front(1, depth);
        tile_regs_acquire();
        for (uint32_t k = 0; k < live; ++k) matmul_tiles(0, 1, k, k, 0);
        tile_regs_commit();
        cb_pop_front(0, depth);
        cb_pop_front(1, depth);
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
}
