#include "nn_wire.hpp"

// On NoC 0 of a receiver: what has come from the other cards to GDDR, with what stays on this one. Of a sum it tells the compute kernel what is
// there, and brings the sums away. Of what goes to every card it tells the senders what they can pass on.
using namespace wire;

namespace {
void put(const Packet& packet, const Way& way, uint32_t from) {
    const uint32_t target = get_common_arg_val<uint32_t>(TARGET), first = packet.row*wide_to;
    packet.each([&](uint32_t r, uint32_t column, uint32_t t, uint32_t n) {
        noc_async_write_one_packet(from+t*bytes, nn::page(target, bytes, way.to[r]+first+column), n*bytes, noc_index, memory);
    });
}

// Packet n has come from card a. If that is at the end of a link, and it is one of those that go on, the lane of the other link is told (Lane)
inline void pass_on(uint32_t a, uint32_t n) {
    const uint32_t link = n/lanes%2;
    if (a == *area(WAYS+16*link+4))
        nn::raise(nn::words(get_common_arg_val<uint32_t>(SENDERS))[(1-link)*lanes+n%lanes], get_semaphore(ARRIVED+n/fourth/window));
}
}  // namespace

void kernel_main() {
    nn::mark(0);
    const uint32_t transfer = ++*area(TURN+1), base = *area(BASE), me = *area(ME), mine = nn::me()-NN_WIDE, all = of(mine);
    const uint32_t room = get_write_ptr(cb_room);
    const auto here = [=](uint32_t turn, uint32_t a) { return has_stamp(room+place(turn, a, me)+whole-stamp, transfer, base); };
    if constexpr (kind == PARTS) {
        const Way way(me, me);
        Packet packet(mine);
        for (uint32_t there = 0, a = 0, done = 0; done < all;) {
            invalidate_l1_cache();
            if (there < all && (a == me || here(there, a)) && ++a == cards) a = 0, ++there, cb_push_back(cb_there, 1);
            if (!cb_pages_available_at_front(cb_sum, together)) continue;
            put(packet, way, get_read_ptr(cb_sum));
            noc_async_writes_flushed();
            cb_pop_front(cb_sum, together);
            packet.skip(receivers), ++done;
        }
    } else {
        Way ways[cards];
        Packet next[cards];
        uint32_t turn[cards] = {};
        for (uint32_t a = 0; a < cards; ++a) ways[a] = Way(a, me), next[a] = Packet(mine);
        bool first = true;
        for (uint32_t left = cards*all; left;) {
            invalidate_l1_cache();
            for (uint32_t a = 0; a < cards; ++a) {
                if (turn[a] == all) continue;
                if (a == me) {
                    if (!cb_pages_available_at_front(cb_own, 1)) continue;
                    put(next[a], ways[a], get_read_ptr(cb_own));
                    noc_async_writes_flushed();
                    cb_pop_front(cb_own, 1);
                } else {
                    if (!here(turn[a], a)) continue;
                    nn::mark(first ? 1 : 2);                // from another card: the first packet, and the last one
                    first = false;
                    if constexpr (passing) pass_on(a, mine+turn[a]*receivers);
                    put(next[a], ways[a], room+place(turn[a], a, me)+(together-next[a].tiles())*bytes);
                }
                next[a].skip(receivers), ++turn[a], --left;
            }
        }
    }
    nn::mark(3);
    noc_async_write_barrier();
    if constexpr (passing) noc_async_atomic_barrier();
    nn::mark(4);
}
