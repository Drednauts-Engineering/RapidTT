#include "nn_column.hpp"
#include "nn_tell.hpp"
#include "mcast.hpp"  // one: on NoC 0 the last core, on NoC 1 the root of the router. The table goes behind both (below).
#if NN_TOLD
#include "nn_ring.hpp"
#endif

// Bring x once, in up to four pieces. While the next piece of this NoC comes in, give this one to both products.
void kernel_main() {
    nn::mark(0);
    constexpr uint32_t side = NN_SIDE, packet = 16384/NN_BYTES, piece = nn::column::piece;
    static_assert(nn::counted(piece) && nn::count(NN_FIRST, NN_LAST) == NN_DESTS+1);
    cb_reserve_back(0, NN_INPUTS);
    const uint32_t line = get_common_arg_val<uint32_t>(0), room = get_write_ptr(0);
    const auto end = [](uint32_t p) { return (p+1)*piece < NN_INPUTS ? (p+1)*piece : NN_INPUTS; };
    for (uint32_t p = side; p*piece < NN_INPUTS; p += 2) {
        noc_async_read_set_trid(1+p/2);
        for (uint32_t k = p*piece, stop; k < end(p); k = stop) {
            stop = k+NN_EACH-k%NN_EACH;
            if (stop > k+packet) stop = k+packet;
            if (stop > end(p)) stop = end(p);
            noc_async_read_one_packet(nn::at(k/NN_EACH, line+k%NN_EACH*NN_BYTES), room+k*NN_BYTES, (stop-k)*NN_BYTES);
        }
    }
    nn::mark(1);
    noc_async_read_set_trid(0);
    for (uint32_t p = side; p*piece < NN_INPUTS; p += 2) {
        noc_async_read_barrier_with_trid(1+p/2);
        for (uint32_t k = p*piece; k < end(p); k += packet) {
            const uint32_t from = room+k*NN_BYTES, count = end(p)-k < packet ? end(p)-k : packet;
            mcast::write(from, nn::over(NN_FIRST, NN_LAST, from), count*NN_BYTES, NN_DESTS);
        }
        nn::tell_all(NN_FIRST, NN_LAST, get_semaphore(1+side), 1+p/2, NN_DESTS);
        if (p == side) nn::mark(2);
    }
    noc_async_write_barrier();
    nn::mark(3);
    // No two senders on NoC 0 at once, even with no live rows. Commit CB0 to nn_route_share_compute only once the
    // first sender has all its replies. The second sender (nn_route_root) needs what the compute kernel makes.
    if constexpr (side == 0) {
        nn::raise(NN_ROOT, get_semaphore(3));
#if NN_TOLD
        nn::ring::resume(nn::me(), NN_TOLD, 1);
#endif
        noc_async_atomic_barrier();
    } else {
        nn::until(nn::words(get_semaphore(3)), 1);
        cb_push_back(0, NN_INPUTS);
    }
}
