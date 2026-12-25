#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"

// Tiles from 32 rows of NN_MINE of them, as they are. NN_PIECE of them come at a time: all together would take as much of L1 as the rows.
void kernel_main() {
    constexpr uint32_t cb_rows = 0, cb_tiles = 16, width = 64 >> cb_addr_shift;     // of a tile in a row
    compute_kernel_hw_startup(cb_rows, cb_tiles);
    tilize_init(cb_rows, NN_MINE, cb_tiles);
    for (uint32_t t = 0; t < get_arg_val<uint32_t>(0); ++t) {
        cb_wait_front(cb_rows, NN_MINE);
        for (uint32_t c = 0; c < NN_MINE; c += NN_PIECE) {
            cb_reserve_back(cb_tiles, NN_PIECE);
            tilize_block(cb_rows, NN_PIECE, cb_tiles);
            cb_push_back(cb_tiles, NN_PIECE);
            UNPACK((get_local_cb_interface(cb_rows).fifo_rd_ptr += NN_PIECE*width));
        }
        UNPACK((get_local_cb_interface(cb_rows).fifo_rd_ptr -= NN_MINE*width));
        cb_pop_front(cb_rows, NN_MINE);
    }
}
