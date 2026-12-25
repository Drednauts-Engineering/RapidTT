#include "nn_io.hpp"
#include "nn_conv.hpp"

// On NoC 0. Common arguments: the table of the rows (nn/rows.py), the line x, the line with the changes. NN_AT: the column of the changes where
// those of this convolution begin, for the row itself. Those for the row before it follow.
using namespace conv;

namespace {
constexpr uint32_t tile_bytes = rows*64, row_bytes = 32;    // of a tile in BF16, of a row of one of its faces
constexpr uint32_t half = rows < 16 ? rows : 16;            // rows of it that stand together in L1
}  // namespace

void kernel_main() {
    nn::mark(0);
    const auto table = nn::words(get_common_arg_val<uint32_t>(0));
    const uint32_t x = get_common_arg_val<uint32_t>(1), changes = get_common_arg_val<uint32_t>(2);
    const uint32_t before = get_write_ptr(cb_before), change = get_write_ptr(cb_change);
    invalidate_l1_cache();

    // Of the changes for both kernels the half tiles in which this core has its groups. They become the left halves of two tiles.
    for (uint32_t tap = 0; tap < 2; ++tap) {
        const uint32_t column = NN_AT+tap*NN_GROUPS+nn::me()*each*2, tile = column/32, from = changes+tile%NN_EACH_IN*tile_bytes;
        for (uint32_t r = 0; r < rows; r += half)
            noc_async_read(nn::at(tile/NN_EACH_IN, from+row_bytes*line::place(r, column%32/16)),
                           change+tap*tile_bytes+row_bytes*line::place(r, 0), half*row_bytes);
    }
    // x again, one row further down
    for (uint32_t e = 0; e < each; ++e)
        for (uint32_t right = 0; right < 2; ++right)
            for (uint32_t r = 0; r < rows; r += half) {
                const uint64_t from = nn::at(nn::me(), x+e*tile_bytes);
                const uint32_t to = before+e*tile_bytes+row_bytes*line::place(r, right);
                if (r) noc_async_read(from+row_bytes*line::place(r-1, right), to, row_bytes);
                noc_async_read(from+row_bytes*line::place(r, right), to+row_bytes, (half-1)*row_bytes);
            }
    cb_push_back(cb_x, each);
    nn::mark(1);
    noc_async_read_barrier();
    nn::mark(2);
    cb_push_back(cb_change, 2);

    // The first row of a run has none before it.
    const uint32_t first = 4+3*NN_MOST;                     // a field of the table: the first row of the run that a row belongs to
    const nn::word* last = nullptr;
    for (uint32_t r = 0; r < table[0]; ++r)
        if (table[first+r] == r)
            for (uint32_t e = 0; e < each; ++e)
                for (uint32_t right = 0; right < 2; ++right) {
                    const auto a = nn::words(before+e*tile_bytes+row_bytes*line::place(r, right));
#pragma GCC unroll 8
                    for (uint32_t w = 0; w < row_bytes/4; ++w) a[w] = 0;
                    last = a+row_bytes/4-1;
                }
    if (last) nn::settle(last);
    cb_push_back(cb_before, each);
    nn::mark(3);
}
