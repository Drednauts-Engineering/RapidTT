#pragma once
// The way of a sum (nn_sum.hpp), for the lists and, if several cards choose one list, for the counts on the way to it. Every core of every
// card counts the same exchanges, on both movers and for the unpacker too. All stamps and their two places belong to the sums as usual.
#include "nn_sum.hpp"
#include "mcast.hpp"  // one: the first core, when all lists have been written
#if NN_SIDE
#include "nn_router.hpp"
#endif

namespace lookup::across {
namespace wire = nn::sum;
constexpr uint32_t ready = 7, go = 1 << 16;                 // all lists of this card have arrived on their cores
constexpr uint32_t small = 64+wire::stamp;                  // 16 counts, or the numbers above and between the two marks, for a shared row

inline uint32_t sender(uint32_t link) { return *wire::area(wire::SENDERS+link*wire::lanes); }

#if NN_QUARTERS
// Each of the four rows occupies a contiguous stripe of the score tile. The sender of a lane has a seat per worker, behind the tiles.
constexpr uint32_t stripe = batch*32*4, seat = wire::header+8*stripe+wire::stamp, seats = (cores+wire::lanes-1)/wire::lanes;
static_assert(wire::links == 2 && wire::lanes == 2 && wire::packet >= 8*stripe+wire::stamp);
static_assert(16*4096+seats*seat <= room*4096 && wire::READY+seats <= wire::HEAD);
inline uint32_t packet(uint32_t i) { return get_read_ptr(cb_scores)+16*4096+i*seat; }
#endif

#if NN_SIDE
#if NN_QUARTERS
// The fastest workers can come well before the slowest. Hand over their packets without waiting for the others.
inline void scores(const Division&, uint32_t me) {
    for (uint32_t lane = 0; lane < wire::links*wire::lanes; ++lane) {
        if (me != *wire::area(wire::SENDERS+lane)) continue;
        wire::Router router(lane);
        uint32_t left = (cores+wire::lanes-1-lane%wire::lanes)/wire::lanes;
        uint8_t pending[seats];
        for (uint32_t i = 0; i < left; ++i) pending[i] = i;
        router.setup_stateful_send_cmd_bufs();
        for (uint32_t i = 0; left;) {
            if (i == left) i = 0, invalidate_l1_cache();
            const uint32_t n = pending[i];
            const auto flag = wire::area(wire::READY+n);
            if (!*flag) { ++i; continue; }
            *flag = 0;
            pending[i] = pending[--left];
            router.wait_for_empty_write_slot();
            router.send_current_slot_stateful_non_blocking_from_address(packet(n), wire::header+nn::words(packet(n))[10]);
        }
        noc_async_writes_flushed();
        router.close();
        nn::raise(0, get_semaphore(ready));                // Only then may lists reuse READY.
    }
}
#endif

// Only for a row shared among cards. One lane of each link sends a small packet in each round. There is no second pass to wait for, so
// sem_free can tell the sender that a packet is there: one more each time, and `go` too for the last one. The other mover counts these sums.
inline void send_counts(uint32_t me) {
    for (uint32_t l = 0; l < wire::links; ++l) {
        if (me != sender(l)) continue;
        wire::Router router(l*wire::lanes);
        for (uint32_t round = 1;; ++round) {
            auto flag = nn::words(get_semaphore(sem_free));
            nn::until(flag, round);
            const bool last = *flag >= go;
            router.wait_for_empty_write_slot();
            router.setup_stateful_send_cmd_bufs();           // raising ready uses the command buffer for router credits too
            router.send_current_slot_stateful_non_blocking_from_address(get_write_ptr(wire::cb_out), wire::header+small);
            noc_async_writes_flushed();
            if (last) router.close();
            nn::raise(0, get_semaphore(ready));
            if (last) break;
        }
    }
}
#else
// All workers advance together: core 0 waits for their counts, they wait for the marks from core 0. No new counts can come until the last
// ones have been seen. A small packet to core 0 of every other card, over the same links and with the same stamp as a line.
inline uint32_t next() {
    wire::next(1);
    wire::next(2);
    return wire::next(0);
}
#if NN_QUARTERS
// The neighbour needs just its row. Across the second link both cards receive both rows, in card order. Each worker gets the scores
// back at the same core number and puts its row where count() expects it before offering the first marks.
inline void scores(const Division& d, uint32_t me) {
    const Quarter mine(me, d.card, d.quarters);
    const uint32_t sum = next(), slot = me/wire::lanes, base = get_read_ptr(cb_scores);
    const auto stamp = wire::area(wire::STAMP);
    stamp[0] = stamp[4] = stamp[8] = stamp[12] = sum;
    nn::settle(stamp);
    cb_wait_front(cb_scores, mine.tiles);
    for (uint32_t l = 0; l < wire::links; ++l) {
        const uint32_t row = l ? (d.card^2u)&2u : d.card^1u, bytes = stripe*(l+1), size = bytes*(mine.end-mine.first);
        const auto head = wire::area(wire::HEADERS+32*l);
        const uint64_t landing = nn::at(me, wire::landing(sum, *wire::area(wire::WAY+16*l+6), size+wire::stamp));
        head[0] = landing, head[1] = landing >> 32, head[10] = size+wire::stamp;
        nn::settle(head+10);
        const uint32_t sender = *wire::area(wire::SENDERS+l*wire::lanes+me%wire::lanes);
        const uint64_t out = nn::at(sender, packet(slot));
        noc_async_write_one_packet(reinterpret_cast<uint32_t>(head), out, wire::header);
        for (uint32_t t = mine.first; t < mine.end; ++t)
            noc_async_write_one_packet(base+4096*t+row*stripe, out+wire::header+(t-mine.first)*bytes, bytes);
        noc_async_write_one_packet(reinterpret_cast<uint32_t>(stamp), out+wire::header+size, wire::stamp);
    }
    noc_async_write_barrier();
    for (uint32_t l = 0; l < wire::links; ++l)
        nn::raise(*wire::area(wire::SENDERS+l*wire::lanes+me%wire::lanes), reinterpret_cast<uint32_t>(wire::area(wire::READY+slot)));
    for (uint32_t c = 0; c < wire::cards; ++c) {
        if (c == d.card) continue;
        const Quarter q(me, c, d.quarters);
        const uint32_t other = (c^d.card)/2, bytes = stripe*(1+other), place = *wire::area(wire::PLACE+c);
        const uint32_t in = wire::landing(sum, place, (q.end-q.first)*bytes+wire::stamp)+other*(d.card%2)*stripe;
        do invalidate_l1_cache();
        while (!wire::here(sum, place));
        for (uint32_t t = q.first; t < q.end; ++t)
            noc_async_write_one_packet(in+(t-q.first)*bytes, nn::at(me, base+4096*t+d.card*stripe), stripe);
    }
    noc_async_write_barrier();
}
#endif
inline void counts(uint32_t sum, uint32_t from, uint32_t round, bool last) {
    const auto stamp = wire::area(wire::STAMP);
    stamp[0] = stamp[4] = stamp[8] = stamp[12] = sum;
    nn::settle(stamp);
    for (uint32_t l = 0; l < wire::links; ++l) {
        const auto head = wire::area(wire::HEADERS+32*l);
        const uint64_t landing = nn::at(0, wire::landing(sum, *wire::area(wire::WAY+16*l+6), small));
        head[0] = landing, head[1] = landing >> 32, head[10] = small;
        nn::settle(head+10);
        const uint64_t out = nn::at(sender(l), get_write_ptr(wire::cb_out));
        noc_async_write_one_packet(reinterpret_cast<uint32_t>(head), out, wire::header);
        noc_async_write_one_packet(from, out+wire::header, 64);
        noc_async_write_one_packet(reinterpret_cast<uint32_t>(stamp), out+wire::header+64, wire::stamp);
    }
    noc_async_write_barrier();
    for (uint32_t l = 0; l < wire::links; ++l) nn::raise(sender(l), get_semaphore(sem_free), last ? go+1 : 1);
    nn::until(nn::words(get_semaphore(ready)), round*wire::links);
    for (uint32_t p = 0; p < wire::places; ++p)
        do invalidate_l1_cache();
        while (!wire::here(sum, p));
}
inline nn::word* of(uint32_t sum, uint32_t card) { return nn::words(wire::landing(sum, *wire::area(wire::PLACE+card), small)); }

// The list of a shared row: each card has counted its scores above the marks, and those in between. Give ties to the earlier cards first.
// Tell the workers the boundaries too, so that the receiving cores know which range of the list to take from each card.
inline void ranges(uint32_t sum, uint32_t card, uint32_t from, uint32_t next, uint32_t& start, uint32_t& left) {
    const auto spans = nn::words(next+places_of(1)), local = nn::words(from);
    uint32_t above[NN_CARDS], between[NN_CARDS];
    for (uint32_t i = 0; i < NN_CARDS; ++i) {
        const auto sizes = i == card ? local : of(sum, i);
        above[i] = sizes[0], between[i] = sizes[1];
    }
    uint32_t ties = best, before = 0;
    for (auto n : above) ties -= n;
    for (uint32_t i = 0; i < NN_CARDS; ++i) {
        spans[i] = before;
        const uint32_t some = least(ties, between[i]);
        if (card == i) start = before, left = some;
        ties -= some, before += above[i]+some;
    }
    spans[NN_CARDS] = before;
    nn::settle(spans+NN_CARDS);
}

// Each piece of each list has its own core on all cards. One packet per piece. No core can bring a list to the senders while somebody
// else is still writing it. And on a shared row the last small packets have left the senders before any of these flags can go up.
inline void lists(const Rows& r, const Division& d, uint32_t me, uint32_t rounds) {
    nn::tell(0, get_semaphore(ready));
    if (!me) {
        nn::until(nn::words(get_semaphore(ready)), cores+(rounds+(d.quarters ? wire::lanes : 0))*wire::links);
        nn::tell_all(0, cores-1, get_semaphore(ready), go, cores-1);
    } else nn::until(nn::words(get_semaphore(ready)), go);
    constexpr uint32_t bytes = 512*wire::each;
    const uint32_t list = me/NN_PIECES, offset = me%NN_PIECES*bytes, end = least(offset+bytes, 4*(1+best));
    const uint32_t choice = wire::argument(wire::SUM), row = d.begin+list;
    if (offset < end && row < d.end && chosen(r.position(row))) {
        noc_async_read(nn::at(row, choice+offset), wire::parts(), end-offset);
        noc_async_read_barrier();
    }
    wire::next(2);
    wire::move();
    if (me >= wire::cores) return;
    const uint32_t sum = *wire::area(wire::COUNT);
    for (uint32_t i = 0; i < NN_CARDS; ++i) {
        if (i == d.card) continue;
        const uint32_t place = *wire::area(wire::PLACE+i);
        do invalidate_l1_cache();
        while (!wire::here(sum, place));
        if (offset >= end || (d.pages && list)) continue;
        const uint32_t piece = wire::landing(sum, place, bytes+wire::stamp);
        if (d.pages) {
            const auto spans = nn::words(get_write_ptr(cb_places)+places_of(1));
            const uint32_t a = greatest<uint32_t>(offset, 4*(1+spans[i])), b = least<uint32_t>(end, 4*(1+spans[i+1]));
            if (a < b) noc_async_write_one_packet(piece+a-offset, nn::at(0, choice+a), b-a);
        } else {
            const uint32_t other = d.first(r.n, i)+list;
            const uint32_t skip = offset ? 0 : 4;          // every card has written the length already
            if (other < d.first(r.n, i+1) && chosen(r.position(other)))
                noc_async_write_one_packet(piece+skip, nn::at(other, choice+offset+skip), end-offset-skip);
        }
    }
}
#endif
}  // namespace lookup::across
