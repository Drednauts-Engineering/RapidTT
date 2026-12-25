#pragma once
// Reads in many small pieces that have one number of a transaction. For kernels that wait with noc_async_read_barrier_with_trid() and the like.
#include "api/dataflow/dataflow_api.h"
namespace nn {
// The NoC counts what is under way with a number in 8 bits. With 256 of them it says none, and whoever waits for them goes on with what was in L1 before
// (tests/test_qwen4_cards.py: test_twice). A kernel that never has so many says so with this. All others call room_for().
constexpr bool counted(uint32_t requests) { return requests < 256; }

// Before `more` requests with this number, 128 at most: wait until all of them can be counted.
inline void room_for(uint32_t id, uint32_t more) {
    while (NOC_STATUS_READ_REG(noc_index, NIU_MST_REQS_OUTSTANDING_ID(id))+more > 254) {}       // one can still be in the command buffer
}
}  // namespace nn
