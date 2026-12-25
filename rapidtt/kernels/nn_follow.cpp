#include "nn_rows.hpp"
#include "mcast.hpp"  // one: core 0

// The table of the rows of a step (nn/rows.py) some positions further on, or back, with other tokens if there are some: nn/next.py.
// Core 0 makes it and tells all others.
void kernel_main() {
    invalidate_l1_cache();
    const auto from = nn::words(get_common_arg_val<uint32_t>(0));
    const uint32_t to = get_common_arg_val<uint32_t>(1), by = get_common_arg_val<uint32_t>(2), tokens = get_common_arg_val<uint32_t>(3);
    const auto table = nn::words(to);
    for (uint32_t i = 0; i < NN_WORDS; ++i) table[i] = from[i];
    const auto moved = [&](uint32_t position) { return position == rows::NONE || static_cast<int32_t>(position+by) < 0 ? rows::NONE : position+by; };
    table[3] = moved(from[3]);
    for (uint32_t r = 0; r < NN_ROWS; ++r) table[NN_POSITION+r] = moved(from[NN_POSITION+r]);
    // The rows of a step are text. The last one of an image in front of them has three other numbers, which the drafts do not get.
    for (uint32_t r = 0; NN_TURN && r < NN_ROWS; ++r) table[NN_TURN+r] = moved(from[NN_TURN+r]);
    if (tokens) {
        const uint32_t room = get_write_ptr(0);
        for (uint32_t r = 0; r < NN_ROWS; ++r) noc_async_read(nn::page(tokens, 64, r), room+64*r, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t r = 0; r < NN_ROWS; ++r) table[NN_TOKEN+r] = nn::words(room+64*r)[0];
    }
    nn::settle(to+4*((tokens ? NN_TOKEN : NN_TURN ? NN_TURN : NN_POSITION)+NN_ROWS-1));
    mcast::write(to, nn::over(0, NN_LAST, to), 4*NN_WORDS, NN_LAST);
    noc_async_write_barrier();
}
