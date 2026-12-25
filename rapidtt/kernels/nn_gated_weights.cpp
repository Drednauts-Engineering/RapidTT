#include "nn_gated.hpp"

// On NoC 1, for the line cores: the scales of the norms and inject, which come before everything else, a part of down and up, and half of
// what the cores of a team have for each other.
#if NN_PREFIX
#define kernel_main send_sum
#include "nn_sum_send.cpp"
#undef kernel_main
#endif

namespace gated {
inline void bring() {
    nn::mark(0);
    constexpr uint32_t first = 15;                      // the transaction of the small ones
    const uint32_t c = nn::me(), place = c%streams, off = (1-c/streams%2)*(rank/2), number = next(1);
    // The first four rows of the scales, in two faces of 1024 bytes, and the left faces of inject. Nobody looks at the rest of the tiles.
    const uint64_t small = nn::page(get_common_arg_val<uint32_t>(arguments), 1536, c);
    const uint32_t scale = get_write_ptr(cb_scale), inject = get_write_ptr(cb_inject);
    noc_async_read_set_trid(first);
    noc_async_read_one_packet(small, scale, 256), noc_async_read_one_packet(small+256, scale+1024, 256);
    noc_async_read_one_packet(small+512, inject, 512), noc_async_read_one_packet(small+1024, inject+1024, 512);
#if !NN_RING
    Weights weights(number);
#endif
#if NN_PREFIX
    send_sum();
    nn::mark(3);
#endif
    sign(cb_send, 0, place, number), sign(cb_part, off, off+rank/2, number);
    for (bool more = true, waiting = true, sends = place, shares = true; more || waiting || shares;) {
#if NN_RING
        more = false;
#else
        more = weights.look();
#endif
        if (sends && cb_pages_available_at_front(cb_send, streams)) {
            exchange(c, 0, place);
            sends = false;
        }
        if (shares && cb_pages_available_at_front(cb_part, rank)) {
            share(c, off);
            shares = false;
        }
        if (waiting && noc_cmd_buf_ready(noc_index, read_cmd_buf) && ncrisc_noc_read_with_transaction_id_flushed(noc_index, first)) {
            cb_push_back(cb_scale, 1), cb_push_back(cb_inject, 1);
            waiting = false;
            nn::mark(1);
        }
    }
    noc_async_write_barrier();
}
}  // namespace gated

void kernel_main() { gated::bring(); }
