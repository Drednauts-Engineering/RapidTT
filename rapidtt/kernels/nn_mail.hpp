#pragma once
#include "nn_io.hpp"

// The memory of the host that its cards read and write by themselves (nn/mail.py). For kernels on NoC 0.
//
// Its address is another one on every card, and stands in the area that all cores have (nn/exchange.py). It has 64 bits, so there is no room for the
// place of the PCIe tile beside it, as in the other addresses of the NoC: it has a register of its own. The upper half stays in another one until
// somebody clears it, and what comes next would go to the host as well.
//
// All reads of the GDDR stand in line on channel 1 of the NoC. These requests take another one, or they would wait behind them.
namespace nn::mail {
constexpr uint32_t door = NOC_XY_ENCODING(PCIE_NOC_X, PCIE_NOC_Y), channel = 3, ADDRESS = 5;       // ADDRESS: two words of the area
constexpr uint32_t line = 64;                       // bytes: all addresses and sizes are multiples of it

inline uint64_t at(uint32_t area, uint32_t offset) {
    const auto w = words(area)+ADDRESS;
    return (uint64_t(w[1]) << 32 | w[0])+offset;
}

// It is there behind noc_async_read_barrier().
inline void read(uint64_t from, uint32_t to, uint32_t bytes) {
    static_assert(noc_index == 0);
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {}
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CTRL,
                          NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(channel));
    for (uint32_t size; bytes; from += size, to += size, bytes -= size) {
        size = bytes < NOC_MAX_BURST_SIZE ? bytes : NOC_MAX_BURST_SIZE;
        noc_read_with_state<noc_mode, read_cmd_buf, CQ_NOC_SNDL, CQ_NOC_SEND, CQ_NOC_WAIT>(noc_index, door, from, to, size);
    }
    noc_async_read_clear_pcie_state(noc_index, read_cmd_buf);
}

// It has arrived behind noc_async_write_barrier(). What is written later arrives later.
inline void write(uint32_t from, uint64_t to, uint32_t bytes) {
    while (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) {}
    noc_write_init_state<write_cmd_buf>(noc_index, channel);
    for (uint32_t size; bytes; from += size, to += size, bytes -= size) {
        size = bytes < NOC_MAX_BURST_SIZE ? bytes : NOC_MAX_BURST_SIZE;
        noc_wwrite_with_state<noc_mode, write_cmd_buf, CQ_NOC_SNDL, CQ_NOC_SEND, CQ_NOC_WAIT>(noc_index, from, door, to, size);
    }
    noc_async_write_clear_pcie_state(noc_index, write_cmd_buf);
}
}  // namespace nn::mail
