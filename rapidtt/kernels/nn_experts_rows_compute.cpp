#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack_untilize.h"
#include "nn_experts_spread.hpp"

// Rows of BF16 from tiles: nn_experts_rows_io.cpp
void kernel_main() {
    constexpr uint32_t width = NN_WIDTH, page = 8, high = NN_ROWS/32, cb_tiles = 0, cb_rows = 16;
    compute_kernel_hw_startup(cb_tiles, cb_rows);
    pack_untilize_init<page, width>(cb_tiles, cb_rows);
    for (uint32_t t = spread::number()-NN_FIRST; t < high; t += NN_MANY) {
        cb_reserve_back(cb_rows, width);
        for (uint32_t b = 0; b < width/page; ++b) {
            cb_wait_front(cb_tiles, page);
            pack_untilize_block<page, width>(cb_tiles, 1, cb_rows, b);
            cb_pop_front(cb_tiles, page);
        }
        cb_push_back(cb_rows, width);
    }
    pack_untilize_uninit(cb_rows);
}
