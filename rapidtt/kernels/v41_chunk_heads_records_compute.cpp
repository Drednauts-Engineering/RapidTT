#include "v41_chunk_compute_fence.hpp"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"

// The jobs of v41_chunk_heads_records_io.cpp: 32 records are 16 tiles.
void kernel_main() {
    compute_kernel_hw_startup(7, 16);
    cb_wait_front(9, 1);
    const uint32_t jobs = read_tile_value(9, 0, 0);
    cb_pop_front(9, 1);
    if (!jobs) return;
    tilize_init(7, 16, 16);
    for (uint32_t job = 0; job < jobs; ++job) {
        cb_wait_front(7, 16);
        cb_reserve_back(16, 16);
        tilize_block(7, 16, 16);
        cb_push_back(16, 16);
        cb_pop_front(7, 16);
    }
    tilize_uninit(7, 16);
}
