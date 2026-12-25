#pragma once
// Tiles of a line that stand on many cores, to one core: what the root of a product (nn_dense_input.hpp) does first, and for so long everybody waits.
#include "nn_io.hpp"

namespace nn {
// Asks for `bytes` at this address of core `first` and of each of the count-1 cores behind it, and puts them behind each other at `to`. With the transaction ID that reads have now.
// From one read to the next only two of the NoC's registers change: which core it is, and where the bytes go. nn::at() and noc_async_read_one_packet() find both anew every time, and
// write all six: that takes 30 clocks for each core.
inline void gather(uint32_t first, uint32_t address, uint32_t bytes, uint32_t count, uint32_t to) {
    constexpr uint32_t set = read_cmd_buf;
    uint32_t x = first%NN_WIDE, y = first/NN_WIDE;
    const auto row = [&] { return static_cast<uint32_t>(worker_logical_row_to_virtual_row[y]) << NOC_ADDR_NODE_ID_BITS; };
    uint32_t line = row();
    while (!noc_cmd_buf_ready(noc_index, set)) {}
    NOC_CMD_BUF_WRITE_REG(noc_index, set, NOC_TARG_ADDR_LO, address);
    NOC_CMD_BUF_WRITE_REG(noc_index, set, NOC_AT_LEN_BE, bytes);
    for (uint32_t i = 0; i < count; ++i, to += bytes) {
        while (!noc_cmd_buf_ready(noc_index, set)) {}
        NOC_CMD_BUF_WRITE_REG(noc_index, set, NOC_TARG_ADDR_COORDINATE, line | worker_logical_col_to_virtual_col[x]);
        NOC_CMD_BUF_WRITE_REG(noc_index, set, NOC_RET_ADDR_LO, to);
        NOC_CMD_BUF_WRITE_REG(noc_index, set, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
        if (++x == NN_WIDE) x = 0, ++y, line = row();
    }
    noc_reads_num_issued[noc_index] += count;
}
}  // namespace nn
