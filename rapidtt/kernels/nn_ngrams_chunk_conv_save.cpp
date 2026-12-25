#include "nn_fence.hpp"
#include "nn_ngrams_chunk.hpp"

// On NoC 1, all that a core writes: the streams, and from the first line what the next step needs of the last rows, as nn_ngrams_io.cpp has it.
using namespace ngrams_chunk;

namespace {
// Where 16 columns of a row are in a tile in BF16
inline uint32_t within(uint32_t row, uint32_t half) { return 512*(row/16*2+half)+32*(row%16); }
// Whatever a core writes, its place c is in bank (first+c) % banks: in every row, stream and buffer. So the last stream of its last row is behind all others.
static_assert(parts%nn::banks == 0);
}  // namespace

void kernel_main() {
    const uint32_t line = get_arg_val<uint32_t>(0), column = get_arg_val<uint32_t>(1);
    const uint32_t first = first_place(column), places = first_place(column+1)-first, tiles_of_row = streams*places;
    const auto buffer = [](uint32_t i) { return get_common_arg_val<uint32_t>(3+i); };
    const auto table = nn::words(buffer(0));
    invalidate_l1_cache();
    const uint32_t used = table[0], card = *nn::words(buffer(1)), rows = rows_of(used, card);
    const uint32_t start = first_row(line), end = first_row(line+1) < rows ? first_row(line+1) : rows;
    const uint32_t slot = table[2], begin = table[3], h = buffer(2), seams = buffer(7), plane = buffer(8), scratch = get_write_ptr(cb_scratch);
    if (line == 0) {                                        // the last two seams, for the slot
        const uint32_t pages = scratch+4096*tiles_of_row, top = (used-1)/32*32, all = before+used-top;
        for (uint32_t i = 0; i < 2*tiles_of_row; ++i)
            noc_async_read(nn::page(seams, 2048, (i%streams*seam_rows+cards+i/tiles_of_row)*parts+first+i%tiles_of_row/streams), scratch+2048*i, 2048);
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t c = 0; c < places; ++c) {
            const uint32_t page = pages+c*NN_PAGE;
            for (uint32_t j = 0; j < all; ++j)
                for (uint32_t s = 0; s < streams; ++s)
                    for (uint32_t half = 0; half < 2; ++half) {
                        const uint32_t tile = scratch+2048*(streams*c+s+(j < before ? 0 : tiles_of_row));
                        const auto from = nn::words(tile+within(j < before ? 32-before+j : j-before, half));
                        const auto to = nn::words(page+head+j*row_bytes+64*s+32*half);
#pragma GCC unroll 8
                        for (uint32_t w = 0; w < 8; ++w) to[w] = from[w];
                        nn::settle(to+7);
                    }
            *nn::words(page) = begin+top;
            nn::settle(nn::words(page));
            noc_async_write(page, nn::page(plane, NN_PAGE, slot*parts+first+c), head+all*row_bytes);
        }
    }
    for (uint32_t r = start; r < end; ++r) {
        cb_wait_front(cb_out, tiles_of_row);
        for (uint32_t i = 0; i < tiles_of_row; ++i) {
            const uint32_t from = get_read_ptr(cb_out)+2048*i;
            const uint64_t to = nn::page(h, 2048, (i%streams*tall+r)*parts+first+i/streams);
            if (r+1 == end && i%streams+1 == streams) nn::fence(from, to, 2048);
            else nn::post(from, to, 2048);
        }
        nn::gone();
        cb_pop_front(cb_out, tiles_of_row);
    }
    noc_async_write_barrier();
}
