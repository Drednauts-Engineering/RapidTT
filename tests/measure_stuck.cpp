// For tests/test_measure.py: the processor that moves data waits for a flag that nobody raises, and the math of its core for the tile behind it.
#ifdef COMPILE_FOR_TRISC
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"

void kernel_main() {
    compute_kernel_hw_startup(0, 0);
    cb_wait_front(0, 1);
    cb_pop_front(0, 1);
}
#else
#include "nn_io.hpp"

void kernel_main() {
    cb_reserve_back(0, 1);
    nn::until(nn::words(get_semaphore(0)), 2);
    cb_push_back(0, 1);
}
#endif
