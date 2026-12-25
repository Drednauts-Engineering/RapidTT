#pragma once
// A transfer to another card without a receiver: the sender writes every piece to its place in the GDDR of that card, and behind the last one it
// raises a flag there. Whoever needs the pieces waits for the flag.
//
// Two cores send, one for each link between the cards (lane). Each has every other piece, of up to 2 KiB, and puts two into a packet. The increment of
// the flag travels in the last packet, and the router on the other card does it when it has the answers to all that it wrote before. Each link
// has a router of its own, so each lane needs a flag of its own.
//
// The routers write on NoC 1. So an address in the GDDR has to be that of the bank's door for NoC 1, whatever NoC the sender is on
// (docs/engine.md, 5). The doors are the same on all cards: the sender looks them up in its own table.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"

namespace direct {
constexpr uint32_t lanes = 2, together = 2, packet = together*2048;
constexpr uint32_t packets(uint32_t pieces, uint32_t lane) { return pieces > lane ? (pieces-lane+lanes*together-1)/(lanes*together) : 0; }

// Where the pieces of a transfer, of `piece` bytes each, lie in an interleaved buffer: `each` of them in every page of `page` bytes, from byte `first` of
// page `row` on.
struct Place {
    uint32_t piece, buffer, page, each = 1, first = 0, row = 0;
};

// Goes through the pieces of a lane.
class Pieces {
    const Place at;
    uint32_t row, k;

    void fold() {
        for (; k >= at.each; k -= at.each) ++row;
    }

public:
    Pieces(const Place& at, uint32_t lane) : at(at), row(at.row), k(lane) { fold(); }

    uint64_t next(uint8_t noc) {
        const uint64_t a = get_noc_addr_from_bank_id<true>(row%NUM_DRAM_BANKS, at.buffer+row/NUM_DRAM_BANKS*at.page+at.first+k*at.piece, noc);
        k += lanes;
        fold();
        return a;
    }
};

// The pieces of a lane, into a circular buffer that holds `seats` packets. All of them can be on the way at a time.
template <uint32_t seats>
inline void fetch(uint32_t cb, const Place& from, uint32_t pieces, uint32_t lane) {
    static_assert(seats < 16, "transaction IDs");
    const uint32_t all = packets(pieces, lane), end = get_local_cb_interface(cb).fifo_limit;
    uint32_t room = get_write_ptr(cb), i = lane;
    Pieces source(from, lane);
    for (uint32_t there = 0, asked = 0; there < all; ++there) {
        for (; asked < all && asked < there+seats; ++asked) {
            cb_reserve_back(cb, together*(asked-there+1));
            noc_async_read_set_trid(asked%seats+1);
            for (uint32_t k = 0; k < together && i < pieces; ++k, i += lanes)
                noc_async_read_one_packet(source.next(noc_index), room+k*from.piece, from.piece);
            room += packet;
            if (room == end) room -= seats*packet;
        }
        noc_async_read_barrier_with_trid(there%seats+1);
        cb_push_back(cb, together);
    }
    noc_async_read_set_trid(0);
}

// The reads of this processor go on a channel of their own, and then on the usual one again. The requests of many cores that read the GDDR wait at its doors,
// and whatever comes behind them on the same channel waits as well: nn_carry_copy.hpp has the numbers. Until then all reads are over.
inline void channel(uint32_t vc) {
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {}
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CTRL, NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(vc));
}
inline void apart() { channel(3); }
inline void usual() { channel(1); }

// Only the flag, without pieces.
template <class Router>
inline void raise(Router& router, volatile tt_l1_ptr PACKET_HEADER_TYPE* header, uint64_t flag, uint32_t by = 1) {
    header->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader(flag, by, true));
    router.wait_for_empty_write_slot();
    router.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(header), sizeof(PACKET_HEADER_TYPE));
}

// A packet with one or two pieces of `piece` bytes, which lie one behind the other from `from` on, for the places a and b in the GDDR of the other card. b: 0
// if there is one. flag: raised behind them, or 0. When it returns the pieces have left.
template <class Router>
inline void post(Router& router, volatile tt_l1_ptr PACKET_HEADER_TYPE* header, uint32_t from, uint16_t piece, uint64_t a, uint64_t b, uint64_t flag) {
    using namespace tt::tt_fabric;
    if (b && flag)
        header->to_noc_fused_unicast_scatter_write_atomic_inc(NocUnicastScatterAtomicIncFusedCommandHeader({a, b}, flag, {piece}, 1, true), 2*piece);
    else if (b)
        header->to_noc_unicast_scatter_write(NocUnicastScatterCommandHeader({a, b}, {piece}), 2*piece);
    else if (flag)
        header->to_noc_fused_unicast_write_atomic_inc(NocUnicastAtomicIncFusedCommandHeader(a, flag, 1, true), piece);
    else
        header->to_noc_unicast_write(NocUnicastCommandHeader{a}, piece);
    router.wait_for_empty_write_slot();
    router.send_current_slot_non_blocking(from, b ? 2*piece : piece, reinterpret_cast<uint32_t>(header));
    noc_async_writes_flushed();
}

// The pieces that fetch() brings, to their place on the other card. header: of L1, with the route. flag: its address on the other card. A lane
// without a piece raises its flag all the same.
template <class Router>
inline void send(Router& router, volatile tt_l1_ptr PACKET_HEADER_TYPE* header, uint32_t cb, const Place& to, uint32_t pieces, uint32_t lane,
                 uint64_t flag) {
    using tt::tt_fabric::edm_to_local_chip_noc;
    if (pieces <= lane) return raise(router, header, flag);
    Pieces target(to, lane);
    for (uint32_t i = lane; i < pieces; i += lanes*together) {
        const uint64_t a = target.next(edm_to_local_chip_noc), b = i+lanes < pieces ? target.next(edm_to_local_chip_noc) : 0;
        cb_wait_front(cb, together);
        post(router, header, get_read_ptr(cb), to.piece, a, b, i+lanes*together < pieces ? 0 : flag);
        cb_pop_front(cb, together);
    }
}
}  // namespace direct
