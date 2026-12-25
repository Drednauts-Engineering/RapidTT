#include "nn_rows.hpp"
#include "mcast.hpp"  // one: the root, always to the same rectangle
#include "nn_ngrams.hpp"

// On NoC 0.
using namespace ngrams;

namespace {
constexpr uint32_t tile_bytes = height*64;
}

#if NN_ROLE == 0
void kernel_main() {
    const uint32_t c = nn::me(), table = get_common_arg_val<uint32_t>(0), plane = get_common_arg_val<uint32_t>(1);
    const uint32_t page = get_common_arg_val<uint32_t>(2), room = get_common_arg_val<uint32_t>(3);      // bytes of a page, and for a run
    const auto t = nn::words(table);
    const uint32_t n = t[0];
    const auto position = t+4+most, slot = t+4+2*most, first = t+4+3*most;
    const uint32_t base = get_write_ptr(cb_window);
    cb_push_back(cb_state, streams);
    // What the slots keep comes while the sums are made.
    uint32_t window = base;
    for (uint32_t r = 0; r < n; ++r)
        if (first[r] == r) {
            if (position[r]) noc_async_read(nn::page(plane, page, slot[r]*parts+c), window, page);
            window += room;
        }
    cb_wait_front(cb_part, 1);
    const uint32_t bytes = get_tile_size(cb_part);
    noc_async_write(get_read_ptr(cb_part), nn::at(root, get_write_ptr(cb_parts)+c*bytes), bytes);
    noc_async_write_barrier();                              // the count could come before the last bytes
    nn::raise(root, get_semaphore(sem_parts));
    nn::until(nn::words(get_semaphore(sem_factors)), 1);
    cb_reserve_back(cb_factors, 1);
    cb_push_back(cb_factors, 1);
    noc_async_read_barrier();
    cb_wait_front(cb_normed, streams);
    invalidate_l1_cache();
    const uint32_t normed = get_read_ptr(cb_normed), past = get_write_ptr(cb_past);
    cb_reserve_back(cb_past, streams*(taps-1));
    window = base;
    for (uint32_t r = 0, end; r < n; r = end) {
        // The rows before the run, and behind them its own
        const uint32_t start = position[r];
        const uint32_t kept = window+head+(start ? start-nn::words(window)[0] : 0)*row_bytes;
        if (!start)
            for (uint32_t i = 0; i < before*row_bytes/4; ++i) nn::words(kept)[i] = 0;
        for (end = r; end < n && first[end] == first[r]; ++end) {
            uint32_t to = kept+(before+end-r)*row_bytes;
            for (uint32_t s = 0; s < streams; ++s, to += 64) {
                ::rows::take(normed+s*tile_bytes, height, end, to);
                for (uint32_t i = 0; i < taps-1; ++i)
                    ::rows::put(past+(s*(taps-1)+i)*tile_bytes, height, end, to-(taps-1-i)*step*row_bytes);
            }
        }
        const uint32_t header = kept-head;                  // the rows before have been read
        nn::words(header)[0] = start;
        nn::settle(header);
        noc_async_write(header, nn::page(plane, page, slot[r]*parts+c), head+(before+end-r)*row_bytes);
        window += room;
    }
    cb_push_back(cb_past, streams*(taps-1));
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
#else
void kernel_main() {
    const uint32_t last = get_common_arg_val<uint32_t>(4);
    // The parts are added up as a product with ones on the diagonal.
    cb_reserve_back(cb_one, 1);
    const auto one = nn::words(get_write_ptr(cb_one));
    for (uint32_t i = 0; i < 1024; ++i) one[i] = 0;
    for (uint32_t i = 0; i < 16; ++i) one[17*i] = one[768+17*i] = nn::bits(1.f);
    nn::settle(one+255);
    cb_push_back(cb_one, 1);
    nn::until(nn::words(get_semaphore(sem_parts)), parts);
    cb_reserve_back(cb_parts, parts);
    cb_push_back(cb_parts, parts);
    cb_wait_front(cb_result, 1);
    mcast::write(get_read_ptr(cb_result), nn::over(0, last, get_write_ptr(cb_factors)), get_tile_size(cb_result), nn::count(0, last)-1);
    noc_async_write_barrier();                              // the flag could pass the data
    const uint32_t flag = get_semaphore(sem_factors);
    *nn::words(flag) = 1;
    nn::settle(flag);
    mcast::flag(flag, nn::over(0, last, flag), nn::count(0, last)-1);
    noc_async_write_barrier();
}
#endif
