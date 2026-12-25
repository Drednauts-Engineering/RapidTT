// A program of a known length for tests/test_measure.py: its cores wait for NN_CLOCKS clocks.
#include "nn_io.hpp"

void kernel_main() {
    const uint32_t start = nn::clock();
    while (nn::clock()-start < NN_CLOCKS) {}
}
