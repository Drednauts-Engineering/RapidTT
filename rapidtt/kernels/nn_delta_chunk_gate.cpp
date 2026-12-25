#include "nn_delta_chunk_io.hpp"

// What a finisher needs, on NoC 1: the gate of every block from its maker. And it says when all keepers have sent their outputs of a block. Nothing orders the
// flag of a gate before the outputs of the same block: they come another way, over the keepers. So it is done when it has all of both.
using namespace delta;

void kernel_main() {
    const uint32_t head = get_arg_val<uint32_t>(0), weights = get_common_arg_val<uint32_t>(5), ready = get_common_arg_val<uint32_t>(6);
    const auto table = nn::words(get_common_arg_val<uint32_t>(2));
    stamps(1);
    invalidate_l1_cache();
    const uint32_t n = table[0], all = blocks_of(n);
    cb_reserve_back(cb_count, 1);
    nn::words(get_write_ptr(cb_count))[0] = n;
    nn::settle(nn::words(get_write_ptr(cb_count)));
    cb_push_back(cb_count, 1);
#if !NN_NORM_FIRST
    cb_reserve_back(cb_norm, 1);
    noc_async_read(nn::page(weights, constants, head, scale_at), get_write_ptr(cb_norm), 2048);
    noc_async_read_barrier();
    cb_push_back(cb_norm, 1);
#endif
    Packets packets(head, 0, ready);
    for (uint32_t there = 0; there < all || packets.done < all;) {
        invalidate_l1_cache();
        if (packets.done < all && *packets.flag(packets.done) && cb_pages_reservable_at_back(cb_gates, value)) {
            noc_async_read(packets.at(packets.done, at_gate), get_write_ptr(cb_gates), 4096*value);
            noc_async_read_barrier();
            packets.take();
            cb_push_back(cb_gates, value);
        }
        bool sent = there < all;
        for (uint32_t k = 0; k < split; ++k) sent = sent && *nn::words(get_semaphore(sem_there(k))) > there;
        if (sent) {
            stamp(2);
            cb_reserve_back(cb_outputs, value);                 // the keepers write only where there is room
            cb_push_back(cb_outputs, value);
            ++there;
        }
    }
    noc_async_atomic_barrier();
}
