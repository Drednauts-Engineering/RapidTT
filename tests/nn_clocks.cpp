#include "nn_io.hpp"

// Core 0 reads the clocks of all cores, for tests/test_nn_moe_time.py: word i of the table is how far that of core i is ahead of its own. A NoC goes
// one way, so there and back take different times. The other NoC is wrong by as much the other way.
void kernel_main() {
    const uint32_t table = get_common_arg_val<uint32_t>(0), there = RISCV_DEBUG_REG_WALL_CLOCK_L, here = get_write_ptr(noc_index)+(there & 63);
    for (uint32_t i = 0; i < NN_ALL; ++i) {
        uint32_t shortest = ~0u, ahead = 0;
        for (uint32_t k = 0; k < 16; ++k) {
            const uint32_t start = nn::clock();
            noc_async_read(nn::at(i, there), here, 4);
            noc_async_read_barrier();
            const uint32_t took = nn::clock()-start;
            invalidate_l1_cache();
            if (took < shortest) shortest = took, ahead = *nn::words(here)-start-took/2;
        }
        nn::words(table)[noc_index*NN_ALL+i] = ahead;
    }
}
