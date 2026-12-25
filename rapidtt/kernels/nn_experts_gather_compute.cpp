#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/tilize.h"
#include "api/compute/reconfig_data_format.h"

// The sums of the rows that nn_experts_gather_io.cpp brings, in FP32, and then tiles of them in BF16. To the FPU a row is `piece` tiles of
// 8 x 32: all of its numbers stay in the order in which they stand in memory.
void kernel_main() {
    constexpr uint32_t cb_parts = 0, cb_rows = 1, cb_counts = 3, cb_sums = 16, cb_tiles = 17, many = NN_MANY, width = NN_WIDTH, piece = width/8;
    compute_kernel_hw_startup(cb_parts, cb_parts, cb_sums);
    cb_wait_front(cb_counts, 1);
    for (uint32_t r = 0; r < NN_ROWS/NN_WORKERS; ++r) {
        const uint32_t n = read_tile_value(cb_counts, 0, r);
        cb_wait_front(cb_parts, many*piece);
        tile_regs_acquire();                            // DST is 0
        if (n % 2) {
            copy_init(cb_parts);
            for (uint32_t j = 0; j < piece; ++j) copy_tile(cb_parts, j, j);
        }
        if (n > 1) add_init(cb_parts, cb_parts, true);  // two of them, and what is in DST
        for (uint32_t k = n % 2; k < n; k += 2)
            for (uint32_t j = 0; j < piece; ++j) add_tiles(cb_parts, cb_parts, k*piece+j, (k+1)*piece+j, j);
        tile_regs_commit();
        cb_reserve_back(cb_sums, piece);
        tile_regs_wait();
        for (uint32_t j = 0; j < piece; ++j) pack_tile(j, cb_sums);
        tile_regs_release();
        cb_push_back(cb_sums, piece);
        cb_pop_front(cb_parts, many*piece);
        if (r % 32 != 31) continue;

        reconfig_full_operand_srca(cb_parts, cb_rows);  // tiles of 32 rows
        pack_reconfig_data_format(cb_sums, cb_tiles);
        tilize_init(cb_rows, width, cb_tiles);
        cb_wait_front(cb_rows, width);
        cb_reserve_back(cb_tiles, width);
        tilize_block(cb_rows, width, cb_tiles);
        cb_push_back(cb_tiles, width);
        tilize_uninit(cb_rows, cb_tiles);
        cb_pop_front(cb_rows, width);
        reconfig_full_operand_srca(cb_rows, cb_parts);
        pack_reconfig_data_format(cb_tiles, cb_sums);
        pack_init(cb_sums);
    }
}
