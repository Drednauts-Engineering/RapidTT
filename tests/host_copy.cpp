// Copies NN_BYTES from the RAM of the host to L1, for tests/test_weight_dma.py. Every card has a table with its own address there.
#include "nn_io.hpp"
#include "host_read.hpp"

void kernel_main() {
    const auto table = nn::words(get_common_arg_val<uint32_t>(0));
    const uint32_t row[4] = {table[0], table[1], NOC_XY_ENCODING(PCIE_NOC_X, PCIE_NOC_Y), NN_BYTES};
    weight_read(row, 0, get_common_arg_val<uint32_t>(1), NN_BYTES);
    noc_async_read_barrier();
}
