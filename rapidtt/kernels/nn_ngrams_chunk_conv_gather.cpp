#include "nn_io.hpp"
#include "nn_ngrams_chunk.hpp"

// On NoC 0, all that a core reads. The normed values come with the row of tiles before the first one, which can be a seam.
using namespace ngrams_chunk;

void kernel_main() {
    const uint32_t line = get_arg_val<uint32_t>(0), column = get_arg_val<uint32_t>(1);
    const uint32_t first = first_place(column), places = first_place(column+1)-first, tiles_of_row = streams*places;
    const auto buffer = [](uint32_t i) { return get_common_arg_val<uint32_t>(3+i); };
    const auto table = nn::words(buffer(0));
    invalidate_l1_cache();
    const uint32_t used = table[0], card = *nn::words(buffer(1)), rows = rows_of(used, card);
    const uint32_t start = first_row(line), end = first_row(line+1) < rows ? first_row(line+1) : rows;
    const uint32_t h = buffer(2), products = buffer(3), weights = buffer(4), gates = buffer(5), normed = buffer(6), seams = buffer(7);
    cb_reserve_back(cb_rows, 1);
    const auto count = nn::words(get_write_ptr(cb_rows));
    *count = start < end ? end-start : 0;
    nn::settle(count);
    cb_push_back(cb_rows, 1);
    if (start >= end) return;
    const auto before_row = [&](uint32_t r) {
        cb_reserve_back(cb_before, tiles_of_row);
        for (uint32_t i = 0; i < tiles_of_row; ++i) {
            const uint32_t s = i%streams, c = first+i/streams;
            noc_async_read(r ? nn::page(normed, 2048, (s*tall+r-1)*parts+c) : nn::page(seams, 2048, (s*seam_rows+card)*parts+c), get_write_ptr(cb_before)+2048*i, 2048);
        }
    };
    before_row(start);
    cb_reserve_back(cb_taps, streams*places);
    for (uint32_t i = 0; i < tiles_of_row; ++i)
        noc_async_read(nn::page(weights, 7*2048, first+i/streams, 2048*(3+i%streams)), get_write_ptr(cb_taps)+4096*i, 2048);
    noc_async_read_barrier();
    cb_push_back(cb_before, tiles_of_row), cb_push_back(cb_taps, streams*places);
    for (uint32_t r = start; r < end; ++r) {
        before_row(r+1);                                        // that is row r
        cb_reserve_back(cb_h, tiles_of_row), cb_reserve_back(cb_value, places), cb_reserve_back(cb_factors, 1);
        for (uint32_t i = 0; i < tiles_of_row; ++i)
            noc_async_read(nn::page(h, 2048, (i%streams*tall+r)*parts+first+i/streams), get_write_ptr(cb_h)+2048*i, 2048);
        for (uint32_t c = 0; c < places; ++c)
            noc_async_read(nn::page(products, 2048, r*NN_EACH+NN_AT_VALUE+first+c), get_write_ptr(cb_value)+2048*c, 2048);
        noc_async_read(nn::page(gates, 4096, r), get_write_ptr(cb_factors), 4096);
        noc_async_read_barrier();
        cb_push_back(cb_before, tiles_of_row), cb_push_back(cb_h, tiles_of_row), cb_push_back(cb_value, places), cb_push_back(cb_factors, 1);
    }
}
