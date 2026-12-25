#include "nn_io.hpp"
#include "nn_gated_chunk.hpp"

// All that a core writes to GDDR: the streams, x, and what the streams take of the next y. A core at the wrong end of a row can wait long until it gets
// its turn. So this kernel does nothing else, and only some pages are under way at a time, as in the other one. It has the NoC on which other cores
// read: their requests are in the first virtual channel, and would wait behind what is written.
using namespace gated;

void kernel_main() {
    const uint32_t line = get_arg_val<uint32_t>(0), column = get_arg_val<uint32_t>(1);
    const uint32_t first = first_place(column), places = first_place(column+1)-first, start = first_row(line), rows = first_row(line+1)-start;
    const uint32_t h = get_common_arg_val<uint32_t>(0), take = get_common_arg_val<uint32_t>(1), x = get_common_arg_val<uint32_t>(2);
    const auto wait = [] { while (noc_nonposted_writes_acked[noc_index]-NOC_STATUS_READ_REG(noc_index, NIU_MST_WR_ACK_RECEIVED) >= NN_WRITES); };
    const auto save = [&](uint32_t from, uint32_t row) {
        for (uint32_t i = 0; i < streams*places; ++i) {
            const uint32_t s = i/places, c = i%places;
            wait();
            noc_async_write(from+2048*(streams*c+s), nn::page(h, 2048, (s*tall+start+row)*parts+first+c), 2048, noc_index, NN_CHANNEL);
        }
    };
    if constexpr (!reads) {
        for (uint32_t t = 0; t < rows; ++t) {
            cb_wait_front(cb_new, streams*places);
            save(get_read_ptr(cb_new), t);
            noc_async_write_barrier();
            cb_pop_front(cb_new, streams*places);
        }
        return;
    }

    // Rows that are on their way or there. What is on its way keeps its place in the buffer.
    const uint32_t streams_at = get_read_ptr(cb_new);
    uint32_t saved = stores ? 0 : rows, taken = takes && column == sums ? 0 : rows, read = 0;
    enum : uint32_t { some_streams = 1, some_x = 2, some_take = 4 };
    uint32_t leaving = 0;
    while (read < rows || saved < rows || taken < rows || leaving) {
        if (leaving && ncrisc_noc_nonposted_writes_flushed(noc_index)) {
            if (leaving & some_streams) {
                cb_reserve_back(cb_saved, 1), cb_push_back(cb_saved, 1);
                note(0, saved-1);
            }
            if (leaving & some_x) cb_pop_front(cb_x, places);
            if (leaving & some_take) cb_pop_front(cb_taken, 1);
            leaving = 0;
        }
        if (!(leaving & some_streams) && saved < rows && cb_pages_available_at_front(cb_fresh, 1)) {
            save(streams_at+saved%late*2048*streams*places, saved);
            cb_pop_front(cb_fresh, 1);
            leaving |= some_streams, ++saved;
        }
        if (!(leaving & some_x) && read < rows && cb_pages_available_at_front(cb_x, places)) {
            const uint32_t size = get_tile_size(cb_x);
            for (uint32_t c = 0; c < places; ++c) {
                wait();
                noc_async_write(get_read_ptr(cb_x)+size*c, nn::page(x, size, (start+read)*parts+first+c), size, noc_index, NN_CHANNEL);
            }
            leaving |= some_x;
            note(8, read++);
        }
        if (!(leaving & some_take) && taken < rows && cb_pages_available_at_front(cb_taken, 1)) {
            noc_async_write(get_read_ptr(cb_taken), nn::page(take, 4096, start+taken), 4096, noc_index, NN_CHANNEL);
            leaving |= some_take, ++taken;
        }
    }
    nn::mark(15);
}
