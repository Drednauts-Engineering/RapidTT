#pragma once
// Pages in the L1 of all cores: page i is in bank i % NUM_L1_BANKS (nn/moe.py). For what is read and written in small pieces, which the GDDR
// takes long for.
#include "nn_io.hpp"
namespace near {
inline uint64_t page(uint32_t buffer, uint32_t size, uint32_t i, uint32_t offset = 0) {
    return get_noc_addr_from_bank_id<false>(i % NUM_L1_BANKS, buffer+i/NUM_L1_BANKS*size+offset);
}
}  // namespace near
