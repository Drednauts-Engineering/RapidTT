// Once, when the cards are open: the ways to the other cards, in the headers that the cores of a line fill in, and the places of the
// senders (nn_sum.hpp). All cores of a card come to the same.
#include "nn_sum.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

using namespace nn::sum;
// What address_packet() takes for granted. The size of the payload and the type are behind the command
static_assert(sizeof(PACKET_HEADER_TYPE) == header && header <= 128 && sizeof(tt::tt_fabric::NocUnicastScatterCommandHeader) == 40);
static_assert(tt::tt_fabric::NOC_UNICAST_WRITE == 0 && tt::tt_fabric::NOC_UNICAST_SCATTER_WRITE == 4);

namespace {
// The column of the NoC where a tile really is, whatever numbers the columns have when some of them are switched off. A register is read to
// an address that ends as its own does.
uint32_t column(uint64_t tile) {
    const uint32_t to = reinterpret_cast<uint32_t>(area(STAMP+1));
    noc_async_read(tile, to, 4);
    noc_async_read_barrier();
    invalidate_l1_cache();
    return *nn::words(to) & 0x3f;
}
}  // namespace

void kernel_main() {
    for (uint32_t i = 0; i < 2*links; ++i) {
        const auto way = area(WAY+16*(i%links));
        const auto to = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(area(HEADERS+32*i));
        if (i < links && way[2]+way[3]+way[4]+way[5])
            fabric_set_mcast_route(to, way[0], way[1], way[2], way[3], way[4], way[5]);
        else
            fabric_set_unicast_route(to, way[0], way[1]);
    }

    // On NoC 1 the packets of the senders go up and then to the left, and a wire has room for two lanes. From the corner of the grid three
    // or four would share the row of the routers. So each sender is in the first row, in the column of its router, or in the next one to
    // the right that is there and free.
    const auto table = reinterpret_cast<tt_l1_ptr tensix_fabric_connections_l1_info_t*>(FABRIC_CONNECTIONS_BASE);
    uint32_t columns[NN_WIDE], taken = 0;
    for (uint32_t x = 0; x < NN_WIDE; ++x) columns[x] = column(nn::at(x, NOC_NODE_ID));
    for (uint32_t i = 0; i < links*lanes; ++i) {
        const auto& router = table->read_only[*area(WAY+16*(i/lanes)+7+i%lanes)];
        const uint32_t there = column(get_noc_addr(router.edm_noc_x, router.edm_noc_y, NOC_NODE_ID));
        uint32_t best = 0, nearest = noc_size_x;
        for (uint32_t x = 0; x < NN_WIDE; ++x) {
            const uint32_t away = (columns[x]+noc_size_x-there)%noc_size_x;
            if (!(taken >> x & 1) && away < nearest) best = x, nearest = away;
        }
        taken |= 1u << best;
        *area(SENDERS+i) = best;
    }
}
