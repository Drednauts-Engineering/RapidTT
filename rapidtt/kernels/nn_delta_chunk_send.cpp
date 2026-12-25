#include "nn_delta_chunk_io.hpp"

// What one of several keepers of a head gives, on NoC 0: the outputs of its columns to the finisher, and at the end its part of the state to GDDR.
using namespace delta;

void kernel_main() {
    const uint32_t head = get_arg_val<uint32_t>(0), part = get_arg_val<uint32_t>(1);
    const auto table = nn::words(get_common_arg_val<uint32_t>(2));
    stamps(0);
    invalidate_l1_cache();
    const uint32_t n = table[0], start = table[3], to = reader(head, split), there = get_write_ptr(cb_outputs), open = last_row(n)*blocks;
    const Kept kept(get_common_arg_val<uint32_t>(4), table[2], head, n);
    for (uint32_t i = 0; i < blocks_of(n); ++i) {
        if (i == open) kept.state(start, part, get_write_ptr(cb_some));
        cb_wait_front(cb_sent, wide);
        stamp(1);
        if (i >= waiting) nn::until(nn::words(get_semaphore(sem_free)), i+1-waiting);
        noc_async_write(get_read_ptr(cb_sent), nn::at(to, there+4096*(i%waiting*value+part*wide)), 4096*wide);
        nn::tell(to, get_semaphore(sem_there(part)));
        cb_pop_front(cb_sent, wide);
        if (i >= open) kept.errors(i-open, part);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    stamp(9);
}
