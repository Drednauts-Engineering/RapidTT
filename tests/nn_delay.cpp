// One card is late: for tests/test_nn_sum.py.
#include "nn_io.hpp"

void kernel_main() {
    if (nn::words(get_common_arg_val<uint32_t>(0))[0] != NN_LATE) return;       // the number of the card
    for (const uint32_t start = nn::clock(); nn::clock()-start < NN_CLOCKS;) {}
}
