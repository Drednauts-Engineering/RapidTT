#include "nn_wire.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

// On NoC 1 of a sender: the packets to the router. A lane takes one in 140 clocks, so there is little time for each.
using namespace wire;
using namespace tt::tt_fabric;
using Header = PACKET_HEADER_TYPE;

namespace {
// The words of a header: the address where the packet goes, and further behind how large it is, with its kind above
static_assert(sizeof(Header) == header && sizeof(NocUnicastScatterCommandHeader) == 40 && NOC_UNICAST_WRITE == 0);
constexpr uint32_t SIZE = 10, SEEN = 28;                    // of 32 words of HEADERS: header, what this card says, and at SEEN what another one has said
static_assert(header+16 <= 4*SEEN);
inline uint32_t address(nn::word* there) { return reinterpret_cast<uint32_t>(there); }
inline volatile tt_l1_ptr Header* front_of(nn::word* at) { return reinterpret_cast<volatile tt_l1_ptr Header*>(at); }
inline uint32_t left() { return NOC_STATUS_READ_REG(noc_index, NIU_MST_NONPOSTED_WR_REQ_SENT); }        // writes that have left this core

class Router {
    WorkerToFabricEdmSender router;
    uint32_t slots = 0;                                     // that it had free when this core has looked

public:
    explicit Router(uint32_t channel) {
        const auto table = reinterpret_cast<tt_l1_ptr tensix_fabric_connections_l1_info_t*>(FABRIC_CONNECTIONS_BASE);
        const auto& to = table->read_only[channel];
        router.init(true, to.edm_noc_x, to.edm_noc_y, to.edm_buffer_base_addr, to.num_buffers_per_channel, to.edm_connection_handshake_addr,
                    to.edm_worker_location_info_addr, to.buffer_size_bytes, to.buffer_index_semaphore_id,
                    reinterpret_cast<volatile uint32_t*>(&table->read_write[channel].worker_flow_control_semaphore),
                    reinterpret_cast<volatile uint32_t*>(area(CLOSED)), address(area(CURSOR)), to.worker_free_slots_stream_id, StreamId{0xffffffff});
        router.open();
        router.setup_stateful_send_cmd_bufs();
    }
    void send(nn::word* packet, uint32_t size) {            // the last word that this processor has written there is SIZE, or in front of it
        nn::settle(packet+SIZE);
        while (!slots) slots = router.get_num_free_write_slots();
        --slots;
        router.send_current_slot_stateful_non_blocking_from_address(address(packet), header+size);
    }
    void close() { router.close(); }
};
}  // namespace

void kernel_main() {
    nn::mark(0);
    const Lane mine;
    if (!mine.here()) return;
    const uint32_t transfer = ++*area(TURN), me = *area(ME), many = mine.count(), own = mine.share()*many, all = own+mine.passed();
    const uint32_t begin = get_write_ptr(cb_room), headers = begin+sizes+front-header;
    const auto filled = nn::words(get_semaphore(FILLED)), gone = nn::words(get_semaphore(GONE)), size = nn::words(begin), table = area(CORES);
    Router router(mine.channel());
    nn::mark(1);                                            // connected

    // This card has come to this transfer. Nobody here knows which core sends at the other end: that differs between the cards. So it looks for the
    // word on a core whose number is that of the lane.
    for (uint32_t j = 0; j < many; ++j) {
        const auto h = area(HEADERS+32*j), to = mine.to(j), words = h+head;
        if (!words[0]) {                                    // the first transfer: the rest of it stays
            fabric_set_unicast_route(front_of(h), to[1], to[2]);
            front_of(h)->to_noc_unicast_write(NocUnicastCommandHeader{nn::at(mine.number, address(area(READY+4*me)))}, 16);
            words[1] = *area(BASE);
        }
        words[0] = transfer;
        nn::settle(words);
        router.send(h, 16);
    }
    nn::mark(2);
    if (!table[receivers-1])
        for (uint32_t i = 0; i < receivers; ++i) table[i] = nn::at(NN_WIDE+i, 0) >> 32;
    uint32_t base[2], next[2];                              // of the cards at the other end: the number in their stamps, and where our next packet goes
    for (uint32_t j = 0; all && j < many; ++j) {
        const uint32_t to = *mine.to(j);
        const auto seen = area(HEADERS+32*j+SEEN);
        do {
            noc_async_read_one_packet(nn::at(mine.number, address(area(READY+4*to))), address(seen), 16);
            noc_async_read_barrier();
            invalidate_l1_cache();
        } while (static_cast<int32_t>(seen[0]-transfer) < 0);
        base[j] = seen[1], next[j] = begin+place(0, me, to);
        *area(KNOWN+j) = base[j];
    }

    nn::mark(3);                                            // the other cards have come here, too
    uint32_t cores[receivers], issued[seats];               // where a receiver is; writes so far with the packet on each seat
    uint32_t there = 0, free = 0;                           // packets that have come from GDDR, and those that have left
    const uint32_t above = area(HEADERS)[SIZE] & 0xffff0000;
    auto h = nn::words(headers);
    for (uint32_t n = 0, j = 0, at = 0, core = mine.lane, met = 0, step = lanes; n < all; ++n) {
        if (passing && n == own)                            // from here on it is what this card passes on
            core = mine.first(), step = fourth, met = 0, next[0] = begin+place(0, mine.origin(), *mine.to(0));
        if (met < many*receivers) ++met, cores[core] = table[core];         // a lane goes round several times until it has met all of them
        while (there == n) {
            invalidate_l1_cache();
            there = *filled;
        }
        const uint32_t now = size[at];
        if (now != whole) put_stamp(address(h)+header+now-stamp, transfer, base[j]);
        h[0] = next[j]+whole-now, h[1] = cores[core], h[SIZE] = above+now;
        router.send(h, now);
        if (n == 0) nn::mark(4);                            // the first packet
        if (n+1 == seats) nn::mark(7);                      // the first round
        issued[at] = noc_nonposted_writes_num_issued[noc_index];
        if (at%4 == 3) {
            for (const uint32_t so_far = left(); free <= n && static_cast<int32_t>(so_far-issued[free%seats]) >= 0;) ++free;
            *gone = free;
        }
        h += seat/4;
        if (++at == seats) at = 0, h = nn::words(headers);
        if (++j < many) continue;
        j = 0;
        if ((core += step) < receivers) continue;
        core -= receivers;
        for (uint32_t k = 0; k < many; ++k) next[k] += others*whole;
    }
    nn::mark(5);                                            // the last one
    router.close();
    noc_async_write_barrier();
    nn::mark(6);
}
