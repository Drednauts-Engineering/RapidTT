#include "nn_io.hpp"
#include "nn_route.hpp"
#include "nn_route_pick.hpp"
#if NN_TOLD
#include "nn_ring.hpp"
#endif

// The core of a row: the best of what the cores with experts offer.
using namespace route;

void kernel_main() {
    invalidate_l1_cache();
    if constexpr (NN_LEAST != 0) if (few(get_common_arg_val<uint32_t>(1))) return;
    const uint32_t r = me(nn::me())-last, arrived = get_semaphore(0);
    const bool empty = nn::words(get_common_arg_val<uint32_t>(1))[4+most+r] == none;
    const uint32_t offers = get_write_ptr(cb_offers), to = get_write_ptr(cb_choices)+r*choice*4;
    if (!empty) nn::until(nn::words(arrived), columns);
#if NN_TOLD
    nn::ring::resume(nn::me(), NN_TOLD, NN_COMMONS-3*NN_TOLD);                 // the memory that fills rings with weights stood still until now
    noc_async_atomic_barrier();
#endif
    if (empty) return;
    choose(nn::words(offers), nn::words(to));
    nn::settle(to+(2*chosen-1)*4);
    noc_async_write_one_packet(to, nn::at(place(root), to), choice*4);
    noc_async_write_barrier();
    nn::raise(place(root), arrived);
    noc_async_atomic_barrier();
}
