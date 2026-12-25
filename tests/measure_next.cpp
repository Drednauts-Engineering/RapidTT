// For tests/test_measure.py: the kernel behind measure_left.cpp. It reads, and waits for that.
#include "nn_io.hpp"

void kernel_main() {
    const uint32_t room = get_write_ptr(0);
    noc_async_read(nn::at(nn::me()^1, room), room, 64);
    noc_async_read_barrier();
}
