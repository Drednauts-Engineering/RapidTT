#include "nn_ring.hpp"

// On a core that has a ring, but nothing to do in a program that reads from the memory itself: it tells the memory to go on (nn_ring.hpp) when the others
// have what they read, NN_ONCE clocks and NN_READING more for each run of the step. Common arguments: the table of the rows, and those of resume().
void kernel_main() {
    const uint32_t start = nn::clock();
    invalidate_l1_cache();
    const uint32_t reading = NN_ONCE+NN_READING*nn::words(get_common_arg_val<uint32_t>(0))[1];
    while (nn::clock()-start < reading) {}
    nn::ring::resume(nn::me(), NN_TOLD, 1);
    noc_async_atomic_barrier();
}
