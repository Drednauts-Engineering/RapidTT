#include "nn_io.hpp"
#include "nn_ngrams_chunk.hpp"

// On NoC 0, all that a core reads: its scales, the rows of the streams and of the products, and from the first core of the line the gates, which that
// core also writes to GDDR. A row is asked for while the one before is computed.
using namespace ngrams_chunk;

namespace {
inline void tell(uint32_t core, uint32_t semaphore, uint32_t i) { nn::raise(core, get_semaphore(semaphore+i/4), 1u << 8*(i%4)); }
}  // namespace

void kernel_main() {
    const uint32_t line = get_arg_val<uint32_t>(0), column = get_arg_val<uint32_t>(1);
    const uint32_t first = first_place(column), places = first_place(column+1)-first, tiles_of_row = streams*places;
    const auto buffer = [](uint32_t i) { return get_common_arg_val<uint32_t>(3+i); };
    const auto table = nn::words(buffer(0));
    invalidate_l1_cache();
    const uint32_t used = table[0], card = *nn::words(buffer(1)), rows = rows_of(used, card);
    const uint32_t start = first_row(line), end = first_row(line+1) < rows ? first_row(line+1) : rows;
    const uint32_t neighbours = NN_WIDE*line, h = buffer(2), products = buffer(3), weights = buffer(4), gates = buffer(5);
    cb_reserve_back(cb_rows, 1);
    const auto count = nn::words(get_write_ptr(cb_rows));
    *count = start < end ? end-start : 0;
    nn::settle(count);
    cb_push_back(cb_rows, 1);
    if (start >= end) return;
    const auto ask = [&](uint32_t r) {
        cb_reserve_back(cb_h, tiles_of_row), cb_reserve_back(cb_key, tiles_of_row), cb_reserve_back(cb_value, places);
        for (uint32_t c = 0; c < places; ++c) {
            for (uint32_t s = 0; s < streams; ++s) {
                noc_async_read(nn::page(h, 2048, (s*tall+r)*parts+first+c), get_write_ptr(cb_h)+2048*(streams*c+s), 2048);
                noc_async_read(nn::page(products, 2048, r*NN_EACH+NN_AT_KEY+s*parts+first+c), get_write_ptr(cb_key)+2048*(streams*c+s), 2048);
            }
            noc_async_read(nn::page(products, 2048, r*NN_EACH+NN_AT_VALUE+first+c), get_write_ptr(cb_value)+2048*c, 2048);
        }
    };
    ask(start);
    cb_reserve_back(cb_scales, 3*places);
    for (uint32_t c = 0; c < places; ++c)
        for (uint32_t i = 0; i < 3; ++i) noc_async_read(nn::page(weights, 7*2048, first+c, 2048*i), get_write_ptr(cb_scales)+4096*(3*c+i), 2048);
    noc_async_read_barrier();
    cb_push_back(cb_scales, 3*places);

    const uint32_t part_at = get_read_ptr(cb_part), result_at = get_read_ptr(cb_result);    // the same on all cores
    for (uint32_t k = 0; k < end-start; ++k) {
        noc_async_read_barrier();
        cb_push_back(cb_h, tiles_of_row), cb_push_back(cb_key, tiles_of_row), cb_push_back(cb_value, places);
        if (start+k+1 < end) ask(start+k+1);
        // Whoever gives a part of row k is done with the gates of the one before.
        cb_wait_front(cb_part, 1);
        tell(neighbours, sem_parts, column);
        if (column == 0) {
            for (uint32_t i = 0; i < NN_WIDE; ++i)
                while ((*nn::words(get_semaphore(sem_parts+i/4)) >> 8*(i%4) & 0xff) <= k) invalidate_l1_cache();
            if (k) {
                noc_async_write_barrier();                      // the gates of the row before are in GDDR
                cb_pop_front(cb_result, 1);
            }
            cb_reserve_back(cb_shares, NN_WIDE);
            for (uint32_t i = 0; i < NN_WIDE; ++i) noc_async_read(nn::at(neighbours+i, part_at+k%2*4096), get_write_ptr(cb_shares)+4096*i, 4096);
            noc_async_read_barrier();
            cb_push_back(cb_shares, NN_WIDE);
            cb_wait_front(cb_result, 1);
            for (uint32_t i = 0; i < NN_WIDE; ++i) nn::raise(neighbours+i, get_semaphore(sem_factors));
            noc_async_write(get_read_ptr(cb_result), nn::page(gates, 4096, start+k), 4096);
        }
        nn::until(nn::words(get_semaphore(sem_factors)), k+1);
        cb_reserve_back(cb_factors, 1);
        noc_async_read(nn::at(neighbours, result_at+k%2*4096), get_write_ptr(cb_factors), 4096);
        noc_async_read_barrier();
        cb_push_back(cb_factors, 1);
        cb_pop_front(cb_part, 1);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
