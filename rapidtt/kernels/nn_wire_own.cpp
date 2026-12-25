#include "nn_wire.hpp"

// On NoC 1 of a receiver: the tiles of the packets that would come to it from its own card.
using namespace wire;

void kernel_main() {
    nn::mark(0);
    constexpr uint32_t batch = 4, pages = kind == PARTS ? together : 1;             // packets, and pages of the buffer for each
    const uint32_t mine = nn::me()-NN_WIDE, source = get_common_arg_val<uint32_t>(SOURCE), me = *area(ME), all = of(mine);
    const Way way(me, me);
    Packet packet(mine);
    for (uint32_t n = 0; n < all; n += batch) {
        const uint32_t many = all-n < batch ? all-n : batch;
        cb_reserve_back(cb_own, batch*pages);
        for (uint32_t k = 0; k < many; ++k, packet.skip(receivers)) {
            const uint32_t to = get_write_ptr(cb_own)+k*(kind == PARTS ? together*bytes : whole), first = packet.row*wide_from;
            packet.each([&](uint32_t r, uint32_t column, uint32_t t, uint32_t n) {
                noc_async_read_one_packet(nn::page(source, bytes, way.from[r]+first+column), to+t*bytes, n*bytes, noc_index, memory);
            });
        }
        noc_async_read_barrier();
        cb_push_back(cb_own, batch*pages);                  // the last ones can be empty: a batch always stands in one piece
    }
    nn::mark(1);
}
