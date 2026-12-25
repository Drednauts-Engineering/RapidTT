#include "nn_io.hpp"
#include "nn_tell.hpp"
#include "mcast.hpp"  // one: the last core
#include "nn_route_chunk.hpp"

// The matrix of the router, from the GDDR to all cores from row NN_TOP of the grid on: NoC 0 reads, NoC 1 sends.
using namespace route;

void kernel_main() {
    constexpr uint32_t bytes = NN_PAGE, stride = inputs/page | 1;       // of 8 tiles. The columns begin in different banks (moe.py)
    constexpr uint32_t tile = bytes/page;
    const uint32_t matrix = get_common_arg_val<uint32_t>(1), base = get_write_ptr(cb_matrix);
    [[maybe_unused]] constexpr uint32_t corner = NN_WIDE*spread::top, others = NN_ALL-1-corner;
    uint32_t b = 0, got = 0;                            // blocks. As many as there is room for are on their way at a time
    [[maybe_unused]] const auto arrive = [&] {
        if (got < b && noc_cmd_buf_ready(noc_index, read_cmd_buf) && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1+got % depth))
            cb_push_back(cb_matrix, block), ++got;
    };
    for (uint32_t first = 0; first < all; first += wide) {
        for_blocks(first, [&](uint32_t many, uint32_t k, uint32_t deep) {
            if constexpr (noc_index == 0) {
                while (!cb_pages_reservable_at_back(cb_matrix, (b-got+1)*block)) arrive();
                const uint32_t to = base+b % depth*block*tile;
                noc_async_read_set_trid(1+b % depth);
                for (uint32_t c = 0; c < many; ++c)
                    for (uint32_t j = 0; j < deep; j += page) {
                        const uint64_t from = nn::page(matrix, bytes, (first+c)*stride+(k+j)/page);
                        noc_async_read_one_packet_set_state(from, tile);
                        for (uint32_t t = 0; t < page; ++t)
                            noc_async_read_one_packet_with_state(uint32_t(from)+t*tile, to+((j+t)*many+c)*tile);
                    }
            } else {
                cb_wait_front(cb_matrix, block);
                nn::until(nn::words(get_semaphore(ROOM+b % depth)), (b/depth+1)*workers);
                const uint32_t from = get_read_ptr(cb_matrix), sent = get_semaphore(SENT);
                mcast::write(from, nn::over(corner, NN_ALL-1, from), many*deep*bytes/page, others);
                noc_async_write_barrier();                              // a flag can overtake what was sent before it. Also for the flag before
                *nn::words(sent) = b+1;
                nn::settle(sent);
                mcast::flag(sent, nn::over(corner, NN_ALL-1, get_semaphore(THERE)), others);
                cb_pop_front(cb_matrix, block);
            }
            ++b;
        });
    }
    if constexpr (noc_index == 0) {
        while (got < b) arrive();
        noc_async_read_set_trid(0);
    }
    noc_async_write_barrier();
}
