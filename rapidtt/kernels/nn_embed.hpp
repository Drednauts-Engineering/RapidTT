#pragma once
#include "nn_io.hpp"
#if defined(NN_SHIFT) && NOC_INDEX == 0
#include "nn_mail.hpp"
#endif

// The rows of the table of embeddings that this card has, NN_MINE times 32 numbers in BF16 each: nn/embed.py. NoC 0 alone reads the RAM of the host.
namespace embed {
constexpr uint32_t row = 64*NN_MINE;                    // bytes

// Some bytes of the row of a token, behind noc_async_read_barrier(). The table is in the GDDR, and a page is a row. Or it is in the RAM of the host, and `table` is an
// address in L1: there stands where this card finds every 2^NN_SHIFT-th row, in 64 bits. No read may go on behind the end of 4 GB.
inline void fetch(uint32_t table, uint32_t token, uint32_t offset, uint32_t to, uint32_t bytes) {
#if defined(NN_SHIFT) && NOC_INDEX == 0
    const auto x = nn::words(table)+2*(token >> NN_SHIFT);
    const uint64_t from = (uint64_t(x[1]) << 32 | x[0])+(token & ((1u << NN_SHIFT)-1))*row+offset;
    const uint32_t end = 0u-static_cast<uint32_t>(from), first = end && end < bytes ? end : bytes;
    nn::mail::read(from, to, first);
    if (first < bytes) nn::mail::read(from+first, to+first, bytes-first);
#else
    noc_async_read(nn::page(table, row, token, offset), to, bytes);
#endif
}
}  // namespace embed
