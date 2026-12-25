#include "nn_delta_chunk_finish.hpp"

// The finisher of a head whose S several cores keep: their outputs stand here one beside the other.
using namespace delta;

void kernel_main() {
    UNPACK((stamps(2)));
    PACK((stamps(4)));
    compute_kernel_hw_startup(cb_outputs, cb_gates, cb_result);
    rsqrt_tile_init();
#if !NN_NORM_FIRST
    cb_wait_front(cb_norm, 1);
#endif
    cb_wait_front(cb_count, 1);
    const uint32_t n = read_tile_value(cb_count, 0, 0);
    cb_pop_front(cb_count, 1);
    for (uint32_t i = 0; i < blocks_of(n); ++i) {
        cb_wait_front(cb_gates, value), cb_wait_front(cb_outputs, value);
        UNPACK((stamp(1)));
        tile_regs_acquire();
        copy_tiles(cb_outputs, 0, 0, value);
        finish_block(cb_gates, 0, i%blocks);
        cb_pop_front(cb_gates, value), cb_pop_front(cb_outputs, value);
    }
}
