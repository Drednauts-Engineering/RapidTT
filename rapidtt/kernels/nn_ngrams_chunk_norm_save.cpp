#include "nn_fence.hpp"
#include "nn_ngrams_chunk.hpp"

// On NoC 1, all that a core writes: the normed values, and what this card has of the seams (nn_ngrams_chunk.hpp).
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
    const uint32_t slot = table[2], begin = table[3], normed = buffer(6), seams = buffer(7), plane = buffer(8), scratch = get_write_ptr(cb_scratch);
    const auto seam = [&](uint32_t k, uint32_t i, uint32_t offset = 0) {        // tile i of this core in the row k of the seams
        return nn::page(seams, 2048, (i%streams*seam_rows+k)*parts+first+i/streams, offset);
    };
    const uint32_t end_row = (used-1)/32, top = tall*card;      // the last row of tiles that is used, and the first one of this card

    if (line == 0) {                                        // all that no row of this card is for
        const uint32_t page_at = scratch+4096;
        for (uint32_t w = 0; w < 512; ++w) nn::words(scratch)[w] = 0;
        nn::settle(nn::words(scratch)+511);
        uint32_t last = seam_rows;
        const auto zeros = [&](uint32_t k) {
            for (uint32_t i = 0; i < tiles_of_row; ++i) nn::post(scratch, seam(k, i), 2048);
            last = k;
        };
        for (uint32_t k = 0; k < cards; ++k)
            if (k != card+1 || rows < tall) zeros(k);
        for (uint32_t w = 0; w < 2; ++w)
            if (end_row+w == 0 || (end_row+w-1)/tall != card) zeros(cards+w);
        if (last < seam_rows)
            for (uint32_t c = 0; c < places; ++c) nn::fence(scratch, seam(last, streams*c), 2048);
        noc_async_write_barrier();
        if (card == 0 && begin) {                               // what the slot has kept of the rows before the chunk
            for (uint32_t c = 0; c < places; ++c) noc_async_read(nn::page(plane, NN_PAGE, slot*parts+first+c), page_at+c*NN_PAGE, NN_PAGE);
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t i = 0; i < tiles_of_row; ++i) {
                const uint32_t page = page_at+i/streams*NN_PAGE, from = page+head+(begin-*nn::words(page))*row_bytes+64*(i%streams);
                for (uint32_t j = 0; j < before; ++j)
                    for (uint32_t half = 0; half < 2; ++half) {
                        const uint32_t at = from+j*row_bytes+32*half, to = within(32-before+j, half);
                        if (end_row == 0) nn::post(at, seam(cards, i, to), 32);
                        if (i%streams+1 == streams && j+1 == before && half) nn::fence(at, seam(0, i, to), 32);
                        else nn::post(at, seam(0, i, to), 32);
                    }
            }
        }
    }
    for (uint32_t r = start; r < end; ++r) {
        cb_wait_front(cb_normed, tiles_of_row);
        const uint32_t from = get_read_ptr(cb_normed);
        for (uint32_t i = 0; i < tiles_of_row; ++i) {
            if (r+1 == tall && card+1 < cards) nn::post(from+2048*i, seam(card+1, i), 2048);
            if (top+r+1 == end_row) nn::post(from+2048*i, seam(cards, i), 2048);
            if (top+r == end_row) nn::post(from+2048*i, seam(cards+1, i), 2048);
            const uint64_t to = nn::page(normed, 2048, (i%streams*tall+r)*parts+first+i/streams);
            if (r+1 == end && i%streams+1 == streams) nn::fence(from+2048*i, to, 2048);
            else nn::post(from+2048*i, to, 2048);
        }
        nn::gone();
        cb_pop_front(cb_normed, tiles_of_row);
    }
    noc_async_write_barrier();
}
