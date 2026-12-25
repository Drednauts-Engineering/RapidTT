#pragma once
#include "api/dataflow/dataflow_api.h"

// NoC 0. The caller checks the segment index and loads that 64-byte WeightPages
// row into L1. On success, barrier before using dst_l1. The row is not consumed;
// subsequent ordinary DRAM reads can be issued immediately on this command buffer.
//
// Channel: sets another channel of the NoC than that of all other reads for the requests (begin), and back (end). nn_carry_copy.hpp has a reason.
struct UsualChannel {
    static void begin() {}
    static void end() {}
};
template <class Channel = UsualChannel>
inline bool weight_read(const volatile uint32_t* row, uint32_t offset_bytes,
                        uint32_t dst_l1, uint32_t bytes) {
    const uint32_t length = row[3];
    if (noc_index != 0 || !bytes || ((offset_bytes | dst_l1 | bytes) & 63) ||
        offset_bytes > length || bytes > length - offset_bytes) return false;

    // Keep the PCIe coordinate separate: packing it into a NoC address would
    // overwrite high DMA bits. Add the slice offset only after joining halves.
    const uint32_t xy = row[2];
    uint64_t src = ((uint64_t(row[1]) << 32) | row[0]) + offset_bytes;
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {}
    noc_read_init_state<read_cmd_buf>(noc_index);
    Channel::begin();
    while (bytes) {
        uint32_t burst = bytes < NOC_MAX_BURST_SIZE ? bytes : NOC_MAX_BURST_SIZE;
        const uint32_t until_carry = 0u - uint32_t(src);
        if (until_carry && until_carry < burst) burst = until_carry;
        noc_read_with_state<noc_mode, read_cmd_buf, CQ_NOC_SNDL, CQ_NOC_SEND, CQ_NOC_WAIT>(
            noc_index, xy, src, dst_l1, burst);
        src += burst;
        dst_l1 += burst;
        bytes -= burst;
    }
    noc_async_read_clear_pcie_state(noc_index, read_cmd_buf);
    Channel::end();
    return true;
}
