#pragma once
// The experts of a chunk in the order in which they are computed, and copied from RAM: those with the most pages of 32 rows first, and of as many in
// the order of their numbers.
#include <cstdint>
namespace chunks {
// longest: from so many pages on they count as equal
constexpr uint32_t pages_of(uint32_t rows, uint32_t longest) { return rows >= 32*longest ? longest : (rows+31)/32; }

// rows_of(e): how many rows take expert e. order: [count]
template <uint32_t count, uint32_t longest, typename RowsOf, typename Order>
inline void in_order(RowsOf rows_of, Order* order) {
    uint16_t begin[longest+2] = {};                     // for each number of pages, how many experts have more
    for (uint32_t e = 0; e < count; ++e) ++begin[longest-pages_of(rows_of(e), longest)+1];
    for (uint32_t k = 1; k < longest+2; ++k) begin[k] += begin[k-1];
    for (uint32_t e = 0; e < count; ++e) order[begin[longest-pages_of(rows_of(e), longest)]++] = e;
}
}  // namespace chunks
