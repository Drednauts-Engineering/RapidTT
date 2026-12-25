// For tests/test_v41_expert_fetch.py: a program that only reads GDDR, as fast as it comes, the way V4.1 reads the experts on the card: packets of a page,
// ten in a burst, two bursts under way on each NoC of every core. It asks without a pause, so the doors of the GDDR have long queues.
#include "nn_io.hpp"

void kernel_main() {
    constexpr uint32_t PAGE = 1920, BURST = 10, AHEAD = 2;
    const uint32_t weights = get_common_arg_val<uint32_t>(0), room = get_write_ptr(0)+noc_index*AHEAD*BURST*PAGE;
    uint32_t page = (2*nn::me()+noc_index)*(NN_PAGES/220);
    for (uint32_t n = 0; n < NN_BURSTS; ++n) {
        const uint32_t half = n%AHEAD;
        noc_async_read_barrier_with_trid(1+half);
        noc_async_read_set_trid(1+half);
        for (uint32_t i = 0; i < BURST; ++i) {
            noc_async_read_one_packet(nn::page(weights, PAGE, page), room+(half*BURST+i)*PAGE, PAGE);
            if ((page += 75) >= NN_PAGES) page -= NN_PAGES;             // another bank, and another row in it
        }
    }
    for (uint32_t t = 1; t <= AHEAD; ++t) noc_async_read_barrier_with_trid(t);
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
}
