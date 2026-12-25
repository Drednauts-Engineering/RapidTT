#pragma once
// What the transfers of v41_direct_wire.hpp keep in L1, from one program to the next: a board, at the same address on all cores of all cards
// (direct_wire.py makes it). Every kind of transfer that comes to a card has a number there, in the order in which a step makes them. The kinds that
// can come from the other host are the first ones, those from the card beside follow.
//
// The core that waits, (0, 0), has two counts for each kind and lane. THERE: the router of the lane adds one behind the pieces. USED: the program
// that waits adds one. So there is at most one transfer more in the first than in the second. Two more would mean that the sender has written over
// pieces that nobody has used yet.
//
// The cores that send to the other host have the places of the pieces on each of its cards. They change when that host builds a step anew, which this
// one does not notice. So every card sends its list ahead of every step (v41_direct_table.cpp).
//
// If a transfer does not come, the card does not wait for ever. It writes down what is missing and goes on without waiting, and all that it sends
// from then on says MARK. So every card behind it goes on, too, until the host reads the IDs, and with them this record.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "internal/tt-1xx/cache.h"

namespace board {
using word = volatile tt_l1_ptr uint32_t;
constexpr uint32_t KINDS = RAPIDTT_WIRE_KINDS, LANES = 2, CARDS = 2;
constexpr uint32_t LISTED = (1+KINDS+CARDS+15)/16*16;                       // words of a list: direct_wire.py
enum : uint32_t {
    RECORD = 0,                                                             // 16 words of a fault. The first one is not 0
    BEGUN = 16,                                                             // steps
    COME = 17, EXPECTED = COME+CARDS,                                       // [card of the other host] its lists that have come, the sum of the right one
    READY = 21, TAKEN = 22,                                                 // of a core that sends: what the program beside it has made for it, and what of that has left
    LIST = 32,                                                              // [card of the other host][LISTED] its sum, then an address for every kind
    THERE = 32, USED = THERE+2*KINDS*LANES                                  // [kind][lane]
};
static_assert(EXPECTED+CARDS <= READY && TAKEN < LIST);
enum : uint32_t { LATE = 1, TWICE = 2, TOLD = 3, NO_LIST = 4, OTHER_LIST = 5 };           // direct_wire.py has the words
constexpr uint32_t MARK = 0x10001;                                          // is added to a flag by a card with a fault

inline word* words(uint32_t address) { return reinterpret_cast<word*>(address); }
inline uint32_t clock() { return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

// Waits until test() comes true, but not for longer than `limit`. Returns how long it has waited. Both in 2^20 clocks.
template <class Test>
inline uint32_t until(const Test& test, uint32_t limit) {
    invalidate_l1_cache();
    if (test()) return 0;
    uint32_t last = clock();
    uint64_t waited = 0;
    while (waited >> 20 < limit) {
        invalidate_l1_cache();
        if (test()) break;
        const uint32_t now = clock();
        waited += now-last;
        last = now;
    }
    return waited >> 20;
}

// The record of this core, also in the GDDR, where the host finds it. who: 0 the core that waits, 1 and 2 those that send to the other host. card: of
// that host, to which they send.
inline void fault(uint32_t at, uint32_t records, uint32_t who, uint32_t what, uint32_t kind, uint32_t lane, uint32_t there, uint32_t used,
                  uint32_t waited, uint32_t card = 0) {
    word* const w = words(at)+RECORD;
    w[1] = kind, w[2] = lane, w[3] = there, w[4] = used, w[5] = waited, w[6] = card;
    for (uint32_t i = 7; i < 16; ++i) w[i] = 0;
    w[0] = what;
    const uint32_t settled = w[0];
    asm volatile("and x0, x0, %0" : : "r"(settled) : "memory");
    noc_async_write(at+4*RECORD, get_noc_addr_from_bank_id<true>(0, records+64*who), 64);
    noc_async_write_barrier();
}

// The core that waits: until the pieces of a transfer are in the GDDR of this card, the flags of both lanes having come. false: it has a fault.
inline bool arrived(uint32_t at, uint32_t records, uint32_t limit, uint32_t kind) {
    word* const w = words(at);
    invalidate_l1_cache();
    for (uint32_t lane = 0; lane < LANES && !w[RECORD]; ++lane) {
        word& there = w[THERE+kind*LANES+lane];
        word& used = w[USED+kind*LANES+lane];
        const uint32_t waited = until([&] { return there != used; }, limit), n = there-used;
        if (n == 1)
            used = used+1;
        else
            fault(at, records, 0, !n ? LATE : n >> 16 ? TOLD : TWICE, kind, lane, there, used, waited);
    }
    return !w[RECORD];
}
}  // namespace board
