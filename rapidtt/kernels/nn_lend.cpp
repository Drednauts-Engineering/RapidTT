#include "nn_io.hpp"
#include "mcast.hpp"  // one: the first core
#include "nn_carry.hpp"

// The KV gets more pages, or has given some back. Experts live in those that it has not (nn_carry_state.hpp). The first core tells the cores that carry, and waits until
// they are done: then nobody is in the pages of the KV any more, and nothing is on its way there. All cores together make zeros of its new pages, for among the bits of an
// expert there can be some that are no number as KV. It is a program between two others, so whoever writes the KV comes behind it. The memory answers only for the last
// piece that a core has for a bank: nn_carry_copy.hpp.
//
// Arguments: the box of the cores that carry, how many pages the KV has now, the first of them that is new, and how many are; and for each part of the KV its
// address and the bytes of a page of the KV in each bank.
namespace {
constexpr uint32_t BURST = 16384, parts = (NN_COMMONS-4)/2;
inline uint32_t arg(uint32_t i) { return get_common_arg_val<uint32_t>(i); }
}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    const uint32_t me = nn::me(), buffer = get_write_ptr(0), go = get_semaphore(0), first = arg(2), count = arg(3);
    if (!me) {
        const uint32_t box = arg(0);
        const auto said = nn::words(buffer);
        const auto ask = [&] {
            noc_async_read_one_packet(nn::aside(0, box+carry::posted), buffer, 16);
            noc_async_read_barrier();
            invalidate_l1_cache();
        };
        ask();
        const uint32_t n = said[0];
        said[4] = carry::LEND, said[5] = arg(1);
        nn::settle(buffer+20);
        for (uint32_t k = 0; k < carry::USED; ++k) noc_async_write_one_packet(buffer+16, nn::aside(k, box+n%carry::SLOTS*carry::post_bytes), 16);
        noc_async_write_barrier();
        for (uint32_t k = 0; k < carry::USED; ++k) noc_semaphore_inc(nn::aside(k, box+carry::posted), 1);
        noc_async_atomic_barrier();
        do ask(); while (said[3] != n+1);
        *nn::words(go) = 1;
        nn::settle(go);
        mcast::flag(go, nn::over(0, NN_ALL-1, go), NN_ALL-1);
        noc_async_write_barrier();
    } else {
        nn::until(nn::words(go), 1);
    }
    if (!count) return;
    for (uint32_t at = 0; at < BURST; at += 4) nn::words(buffer)[at/4] = 0;
    nn::settle(buffer+BURST-4);
    uint32_t turn = me;                                 // the pieces go to the cores one after the other
    uint64_t last[nn::banks] = {};
    for (uint32_t k = 0; k < parts; ++k) {
        const uint32_t page = arg(5+2*k), begin = arg(4+2*k)+first*page, bytes = count*page, pieces = nn::banks*((bytes+BURST-1)/BURST);
        for (; turn < pieces; turn += NN_ALL) {
            const uint32_t offset = turn/nn::banks*BURST, left = bytes-offset;
            const uint64_t to = last[turn%nn::banks] = nn::bank(turn%nn::banks, begin+offset);
            noc_async_write_one_packet</*enable_noc_tracing=*/true, /*posted=*/true>(buffer, to, left < BURST ? left : BURST);
        }
        turn -= pieces;
    }
    for (const uint64_t to : last) if (to) noc_async_write_one_packet(buffer, to, 64);
    noc_async_write_barrier();
}
