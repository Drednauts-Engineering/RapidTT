// Reads the RAM of the host for tests/test_measure.py and tests/test_speed_host_card.py, in pieces that the cores take in turn. A core has a few of them on
// their way, each always to the same room. The pieces belong to matrices, which are read one behind the other or some of them in turn. With every
// piece comes the dictionary of its matrix, which is behind the last piece, unless it has no bytes.
#include "nn_io.hpp"
#include "host_read.hpp"

void kernel_main() {
    const auto arg = [](uint32_t i) { return get_common_arg_val<uint32_t>(i); };
    const uint32_t row[4] = {arg(0), arg(1), NOC_XY_ENCODING(PCIE_NOC_X, PCIE_NOC_Y), arg(2)};         // where the RAM begins, and its bytes
    const uint32_t pieces = arg(3), burst = arg(4), together = arg(5), cores = arg(6);                 // burst: the bytes of a piece
    const uint32_t each = arg(7), step = arg(8), matrix = arg(9);           // pieces of a matrix, bytes from one to the next and to the next matrix
    const uint32_t turn = arg(10), dictionary = arg(11), room = get_write_ptr(0), there = arg(2)/matrix;
    uint32_t k = 0;
    for (uint32_t n = get_arg_val<uint32_t>(0); n < pieces; n += cores) {
        const uint32_t i = n%(turn*each), base = (n/(turn*each)*turn+i%turn)%there*matrix;
        weight_read(row, base+uint32_t(uint64_t(i/turn)*step%matrix), room+k*(burst+dictionary), burst);
        if (dictionary) weight_read(row, base+each*step, room+k*(burst+dictionary)+burst, dictionary);
        if (++k == together) noc_async_read_barrier(), k = 0;
    }
    noc_async_read_barrier();
}
