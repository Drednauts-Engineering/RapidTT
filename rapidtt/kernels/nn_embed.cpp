#include "nn_rows.hpp"
#include "nn_embed.hpp"

// The rows of a step from a table [tokens, hidden] in BF16: nn/embed.py. A core has some columns, and makes its part of a line. The tokens are in the table of
// the rows.
//
// If the table is divided over the cards, this one has NN_MINE of the NN_COLUMNS times 32 columns. The line has zeros in the places of the others.
using namespace rows;

void kernel_main() {
    invalidate_l1_cache();
    const auto words = nn::words(get_common_arg_val<uint32_t>(2)), tokens = words+NN_FIELD;
    const uint32_t table = get_common_arg_val<uint32_t>(0), room = get_write_ptr(0), out = get_write_ptr(16);
    constexpr int32_t each = NN_EACH, mine = NN_MINE, all = each*whole;
    const int32_t before = mine == NN_COLUMNS ? 0 : *nn::words(get_common_arg_val<uint32_t>(1))*mine;        // columns of the cards before
    const int32_t first = nn::me()*each-before, left = mine-first, lo = first < 0 ? -first : 0, hi = left < each ? left : each;  // this card has its columns lo to hi-1
    const uint32_t n = words[0];                                        // rows that are there: the others get nothing
    if (lo < hi) for (uint32_t r = 0; r < n; ++r) embed::fetch(table, tokens[r], whole*(first+lo), room+r*all+lo*whole, whole*(hi-lo));
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (int32_t e = 0; e < each; ++e)
        for (uint32_t r = 0; r < n; ++r) {
            const uint32_t tile = out+e*NN_HEIGHT*whole;
            if (e >= lo && e < hi) put(tile, NN_HEIGHT, r, room+r*all+e*whole);
            else clear(tile, NN_HEIGHT, r);
        }
}
