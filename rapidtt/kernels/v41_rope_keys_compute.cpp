#include "v41_rope_compute.cpp"
#include "api/compute/tilize.h"
#include "api/compute/reconfig_data_format.h"

void kernel_main() {
    constexpr uint32_t width = RAPIDTT_PANEL_TILES;
    const uint32_t tasks = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    mul_binary_tile_init();
    bool tiling = false;
    for (uint32_t task = 0; task < tasks; ++task) {
        cb_wait_front(9, 1);
        const uint32_t type = read_tile_value(9, 0, 0);
        cb_pop_front(9, 1);
        if (!type) continue;
        if (type == 1) {
            cb_reserve_back(16, 1);
            cb_wait_front(0, 1);
            tile_regs_acquire();
            copy_tile(0, 0, 0);
            MATH((dsa_row::rotate()));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, 16);
            tile_regs_release();
            cb_pop_front(0, 1);
            cb_push_back(16, 1);
        } else {
            // Each worker sees zero or more heads *before* its first panel.
            // One direction switch only; CB0/16 remain FP32 throughout.
            cb_wait_front(1, width);
            cb_reserve_back(17, width);
            if (!tiling) {
                reconfig_data_format_srca(1);
                tilize_init(1, width, 17);
            }
            tiling = true;
            tilize_block(1, width, 17);
            cb_pop_front(1, width);
            cb_push_back(17, width);
        }
    }
    if (tiling) tilize_uninit(1, 17);
}
